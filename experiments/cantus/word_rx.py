#!/usr/bin/env python3
"""Known-word-window benchmark, an upper bound for a continuous recognizer.

TTS synthetic data only. Word boundaries are known for these isolated clips;
this does not measure unsegmented callsign copy or actual air-link BER/PER.
No callsign list or other language prior.
"""
import argparse, base64, json, math, random, subprocess, sys, time
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import torch
from torch import nn
from scipy import signal
from phonetic_rx import (ALPHABET,MODES_RX,FEATURE_DIM,VERSION,ROOT,TRAIN_VOICES,TEST_VOICES,HOLD_VOICES,
     CONDITIONS,TRAIN_COND,FS,HOP,extract,modulate,band,rx_audio,features_rx,TokenRx)

def isolated_sources(voice,rate):
    # eSpeak is process-global. Repeated initialization in one interpreter
    # can hang on some libespeak-ng versions; isolate each configuration.
    worker = """
import base64,json,sys
from phonelink.espeak import Espeak
from qso_cases import spell
e=Espeak(sys.argv[1],int(sys.argv[2]))
print(json.dumps([e.sample_rate,{c:base64.b64encode(e.render(spell(c),is_phonemes=False)).decode() for c in sys.argv[3]}]))
"""
    import os
    env=dict(os.environ)
    env["PYTHONPATH"]=str(Path(__file__).parent)+os.pathsep+env.get("PYTHONPATH","")
    result=subprocess.run([sys.executable,"-c",worker,voice,str(rate),ALPHABET],env=env,
                          capture_output=True,text=True,timeout=30,check=True)
    sr,encoded=json.loads(result.stdout)
    g=math.gcd(sr,FS)
    return {c:np.pad(signal.resample_poly(np.frombuffer(base64.b64decode(v),dtype="<i2").astype(np.float64)/32768,
                                          FS//g,sr//g),(HOP,HOP)) for c,v in encoded.items()}

def examples(voices,rates,seed,split,all_conditions=False):
    rng=random.Random(seed)
    out=[]
    n=0
    for voice in voices:
        for rate in rates:
            sources=isolated_sources(voice,rate)
            for char in ALPHABET:
                x=sources[char];f=extract(x)
                for mode in MODES_RX:
                    tx=band(modulate(x,f,mode)[0])
                    conds=CONDITIONS if all_conditions else (CONDITIONS[0],rng.choice(TRAIN_COND[3:]))
                    for cond in conds:
                        s=rng.randrange(2**30);y=rx_audio(tx,cond,s)
                        out.append((features_rx(y,mode),dict(symbol=char,voice=voice,rate=rate,mode=mode,channel=cond[0],snr=cond[1],power=cond[2],seed=s)))
                n+=1
        print(f"{split}: {voice}, {n} words, {len(out)} channel examples",flush=True)
    return out

def batch(items,size,rng=None):
    ids=list(range(len(items)))
    if rng:rng.shuffle(ids)
    for start in range(0,len(ids),size):
        subset=[items[i] for i in ids[start:start+size]]
        lengths=torch.tensor([len(x) for x,m in subset])
        X=torch.zeros(len(subset),int(lengths.max()),FEATURE_DIM)
        for i,(x,m) in enumerate(subset):X[i,:len(x)]=torch.from_numpy(x)
        target=torch.tensor([ALPHABET.index(m["symbol"])+1 for x,m in subset])
        yield X,lengths,target,[m for x,m in subset]

def predict(model,X,lengths):
    # Last three causal feature frames, no transcript or class-dependent
    # segmentation. The word clip end itself is supplied by the fixture.
    lp=model(X)
    steps=(lengths[:,None]-torch.arange(1,4)[None,:]).clamp(min=0)
    v=lp[torch.arange(len(X))[:,None],steps]
    return torch.logsumexp(v,dim=1)-np.log(3.)

def evaluate(model,items):
    rows=[];model.eval()
    with torch.inference_mode():
        for X,l,y,meta in batch(items,64):
            p=predict(model,X,l)[:,1:]
            top=p.topk(3,dim=1).indices.cpu().numpy()
            for m,ids in zip(meta,top):
                guesses=[ALPHABET[i] for i in ids]
                rows.append(dict(**m,hyp=guesses[0],top3=guesses,correct=guesses[0]==m["symbol"],top3_correct=m["symbol"] in guesses))
    return rows

def summarize(rows):
    groups=defaultdict(list)
    for r in rows:groups[r["mode"],r["channel"],r["snr"],r["power"]].append(r)
    return [dict(mode=k[0],channel=k[1],snr=k[2],power=k[3],n=len(rs),correct=sum(r["correct"] for r in rs),top3=sum(r["top3_correct"] for r in rs),
                 confusions=[dict(expected=a,received=b,n=n) for (a,b),n in Counter((r["symbol"],r["hyp"]) for r in rs if not r["correct"]).most_common(8)])
             for k,rs in sorted(groups.items(),key=lambda kv:str(kv[0]))]

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path,default=ROOT/"demo/cantus/word-v1")
    ap.add_argument("--epochs",type=int,default=12);ap.add_argument("--seed",type=int,default=3317);a=ap.parse_args()
    if a.out.exists():raise SystemExit("Output exists")
    a.out.mkdir(parents=True);torch.set_num_threads(3);torch.manual_seed(a.seed);rng=random.Random(a.seed)
    train=examples(TRAIN_VOICES,(145,168,190),a.seed+1,"train")
    val=examples(TEST_VOICES,(158,),a.seed+2,"validation")
    test=examples(TEST_VOICES,(180,),a.seed+3,"test",True)
    held=examples(HOLD_VOICES,(155,),a.seed+4,"heldout_voice",True)
    model=TokenRx();opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001)
    history=[];best=0.
    for ep in range(1,a.epochs+1):
        model.train();st=time.perf_counter();lossum=0;n=0
        for X,l,y,meta in batch(train,64,rng):
            v=predict(model,X,l)
            loss=nn.functional.nll_loss(v,y)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
            lossum+=float(loss.detach())*len(y);n+=len(y)
        vr=evaluate(model,val);acc=sum(r["correct"] for r in vr)/len(vr)
        history.append(dict(epoch=ep,loss=lossum/n,val_accuracy=acc,seconds=time.perf_counter()-st))
        print(f"Epoch {ep}: loss {lossum/n:.3f}, validation accuracy {acc:.3f}",flush=True)
        if acc>best:
            best=acc;torch.save(dict(version=VERSION,model=model.state_dict(),modes=MODES_RX,alphabet=ALPHABET,seed=a.seed,task="isolated-word"),a.out/"word_rx.pt")
        (a.out/"training.json").write_text(json.dumps(history,indent=2))
    model.load_state_dict(torch.load(a.out/"word_rx.pt",map_location="cpu",weights_only=True)["model"])
    for name,items in (("test",test),("heldout_voice",held)):
        rs=evaluate(model,items)
        (a.out/(name+"_results.json")).write_text(json.dumps(rs,indent=2))
        sm=summarize(rs);(a.out/(name+"_summary.json")).write_text(json.dumps(sm,indent=2))
        print(name,flush=True)
        for r in sm:print(r["mode"],r["channel"],r["snr"],r["power"],r["correct"],"/",r["n"],"top3",r["top3"],flush=True)
if __name__=="__main__":main()
