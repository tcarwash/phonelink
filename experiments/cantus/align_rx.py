#!/usr/bin/env python3
"""CTC acoustic training assisted by eSpeak word event timing.

Word boundaries are TRAINING labels only. No reference text, time labels or
call database is supplied to test inference. Synthetic voices only.
"""
import argparse,base64,collections,json,math,os,random,subprocess,sys,time
from pathlib import Path
import numpy as np
from scipy import signal
import torch
from torch import nn
from phonetic_rx import (ALPHABET,MODES_RX,FS,HOP,HOP_RX,FEATURE_DIM,TRAIN_VOICES,
 TEST_VOICES,HOLD_VOICES,TRAIN_COND,ROOT,TokenRx,extract,modulate,band,rx_audio,
 features_rx,make_examples,evaluate,summarize)
from qso_cases import spell

# Use one eSpeak instance per configuration, in a bounded child process.
# Native event callback reads the standard espeak_EVENT 64-bit ABI. Validate
# word offsets and timestamps rather than trusting malformed timing labels.
WORKER = r"""
import ctypes as C,json,base64,sys,bisect
from phonelink.espeak import Espeak
from qso_cases import spell
class EventId(C.Union):
    _fields_=[('number',C.c_int),('name',C.c_void_p),('string',C.c_char*8)]
class Event(C.Structure):
    _fields_=[('type',C.c_int),('unique_identifier',C.c_uint),('text_position',C.c_int),
              ('length',C.c_int),('audio_position',C.c_int),('sample',C.c_int),
              ('user_data',C.c_void_p),('id',EventId)]
e=Espeak(sys.argv[1],int(sys.argv[2]))
evs=[]
@e._cbtype
def cb(wav,samples,ev):
    if samples>0 and bool(wav):e._chunks.append(C.string_at(wav,samples*2))
    if ev:
        p=C.cast(ev,C.POINTER(Event))
        for i in range(256):
            v=p[i]
            if not v.type: break
            if v.type in (1,5):evs.append((v.type,v.text_position,v.audio_position))
    return 0
e._callback=cb;e.lib.espeak_SetSynthCallback(cb)
result=[]
for call in json.load(sys.stdin):
    words=[spell(c) for c in call]
    starts=[];pos=1
    for w in words:starts.append(pos);pos+=len(w)+1
    evs.clear()
    pcm=e.render(' '.join(words),is_phonemes=False)
    ts=[None]*len(words)
    for ty,p,ms in evs:
        if ty!=1:continue
        ix=bisect.bisect_right(starts,p)-1
        if 0<=ix<len(words) and ts[ix] is None:ts[ix]=ms
    dur=len(pcm)*500/e.sample_rate
    if any(t is None for t in ts) or not all(0<=a<b<=dur for a,b in zip(ts,ts[1:]+[dur])):
        result.append(None);continue
    result.append([base64.b64encode(pcm).decode(),ts])
print(json.dumps([e.sample_rate,result]))
"""

def aligned_sources(calls,voices,rates,seed):
    rng=random.Random(seed);plan=collections.defaultdict(list)
    for c in calls:plan[rng.choice(voices),rng.choice(rates)].append(c)
    for (voice,rate),items in sorted(plan.items()):
        env=dict(os.environ)
        env["PYTHONPATH"]=str(Path(__file__).parent)+os.pathsep+env.get("PYTHONPATH","")
        p=subprocess.run([sys.executable,"-c",WORKER,voice,str(rate)],input=json.dumps(items),
                         env=env,capture_output=True,text=True,timeout=60,check=True)
        sr,enc=json.loads(p.stdout)
        g=math.gcd(sr,FS)
        for call,obj in zip(items,enc):
            if obj is None:
                print("Invalid timing; skipped",call,flush=True);continue
            pcm,ts=obj
            x=np.frombuffer(base64.b64decode(pcm),dtype="<i2").astype(np.float64)/32768
            x=np.pad(signal.resample_poly(x,FS//g,sr//g),(HOP,HOP))
            # Final utterance may contain silence; use last active speech
            # block in source only to avoid teaching a too-late final label.
            block=HOP_RX
            amp=np.sqrt(np.mean(np.pad(x,(0,(-len(x))%block)).reshape(-1,block)**2,axis=1))
            active=np.flatnonzero(amp>max(.003,amp.max()*.025))
            final=(active[-1]+1)*block/FS if len(active) else len(x)/FS-HOP/FS
            starts=[t/1000+HOP/FS for t in ts]
            ends=starts[1:]+[max(starts[-1]+.1,final)]
            yield call,voice,rate,x,starts,ends

def aligned_examples(calls,seed):
    rng=random.Random(seed);items=[]
    for i,(call,v,r,x,starts,ends) in enumerate(aligned_sources(calls,TRAIN_VOICES,(145,168,190),seed)):
        f=extract(x)
        for mode in MODES_RX:
            tx=band(modulate(x,f,mode)[0])
            cond=rng.choice(TRAIN_COND); y=rx_audio(tx,cond,rng.randrange(2**30))
            feat=features_rx(y,mode)
            t=np.arange(1,len(feat)+1)*HOP_RX/FS
            labels=np.zeros(len(feat),dtype=np.int64)
            for symbol,start,end in zip(call,starts,ends):
                # 60-ms emission interval near the word end. Training
                # labels only; leave blank gap between consecutive words.
                at=max(start+.07,end-.035)
                idx=int(np.argmin(abs(t-at)))
                lo=max(0,idx-1);hi=min(len(t),idx+2)
                labels[lo:hi]=ALPHABET.index(symbol)+1
            items.append((feat,call,labels))
        if (i+1)%64==0:print("aligned train",i+1,len(items),flush=True)
    print("aligned train complete",len(items),flush=True)
    return items

def batches(items,bs,rng):
    ids=list(range(len(items)));rng.shuffle(ids)
    for off in range(0,len(ids),bs):
        batch=[items[i] for i in ids[off:off+bs]]
        lengths=torch.tensor([len(f) for f,_,_ in batch]);T=int(lengths.max())
        X=torch.zeros(len(batch),T,FEATURE_DIM)
        z=torch.full((len(batch),T),-100,dtype=torch.long)
        ys=[];yl=[]
        for i,(f,c,l) in enumerate(batch):
            X[i,:len(f)]=torch.from_numpy(f);z[i,:len(f)]=torch.from_numpy(l)
            y=[ALPHABET.index(a)+1 for a in c];ys.extend(y);yl.append(len(y))
        yield X,z,lengths,torch.tensor(ys),torch.tensor(yl)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--manifest",type=Path,required=True)
    ap.add_argument("--init",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--epochs",type=int,default=14)
    a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=False)
    manifest=json.loads(a.manifest.read_text());seed=manifest["seed"]
    rng=random.Random(seed);torch.manual_seed(seed);torch.set_num_threads(3)
    (a.out/"manifest.json").write_text(json.dumps(dict(manifest,alignment="word-end teacher labels only",init=str(a.init)),indent=2))
    train=aligned_examples(manifest["train"],seed+1)
    val,_=make_examples(manifest["validation"],TEST_VOICES,(156,180),seed+2,"validation")
    test,_=make_examples(manifest["test"],TEST_VOICES,(168,),seed+3,"test",True)
    held,_=make_examples(manifest["heldout_voice"],HOLD_VOICES,(155,180),seed+4,"heldout_voice",True)
    model=TokenRx();ck=torch.load(a.init,map_location="cpu",weights_only=True)
    model.load_state_dict(ck["model"])
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.0001)
    ctc=nn.CTCLoss(blank=0,zero_infinity=True)
    hist=[];best=10.
    for ep in range(1,a.epochs+1):
        model.train();st=time.perf_counter();total=0;n=0
        for X,z,l,y,yl in batches(train,32,rng):
            lp=model(X)
            pos=z>0;neg=z==0
            loss_pos=nn.functional.nll_loss(lp[pos],z[pos])
            loss_neg=nn.functional.nll_loss(lp[neg],z[neg])
            frame=.60*loss_pos+.40*loss_neg
            # Establish acoustic events first, then let sequence likelihood
            # resolve timing errors; retain supervised nonblank anchors.
            weight=.0 if ep<=3 else .5
            loss=frame+weight*ctc(lp.transpose(0,1),y,l,yl)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
            total+=float(loss.detach())*len(X);n+=len(X)
        vr=evaluate(model,val);cer=sum(v["char_errors"] for v in vr)/sum(v["ref_chars"] for v in vr)
        exact=sum(v["correct"] for v in vr)
        hist.append(dict(epoch=ep,loss=total/n,validation_cer=cer,validation_exact=exact,validation_n=len(vr),seconds=time.perf_counter()-st))
        print(f"epoch {ep}: loss {total/n:.3f} CER {cer:.3f} exact {exact}/{len(vr)}",flush=True)
        if cer<best:
            best=cer;torch.save(dict(model=model.state_dict(),alphabet=ALPHABET,modes=MODES_RX,version=2,task="aligned-ctc",seed=seed),a.out/"token_rx.pt")
        (a.out/"training.json").write_text(json.dumps(hist,indent=2))
    model.load_state_dict(torch.load(a.out/"token_rx.pt",map_location="cpu",weights_only=True)["model"])
    for name,items in (("test",test),("heldout_voice",held)):
        rs=evaluate(model,items)
        (a.out/(name+"_results.json")).write_text(json.dumps(rs,indent=2))
        (a.out/(name+"_summary.json")).write_text(json.dumps(summarize(rs),indent=2))
        print(name,"exact",sum(x["correct"] for x in rs),"/",len(rs),"CER",sum(x["char_errors"] for x in rs)/sum(x["ref_chars"] for x in rs),flush=True)
if __name__=="__main__":main()
