#!/usr/bin/env python3
"""Direct 36-symbol phonetic RX research, synthetic speech only.

No callsign list, grammar, transcript-conditioned decoder or oracle segment
boundaries. Causal spectral frontend and unidirectional sequence classifier.
Offline TX and RFSim; not a real-radio or general ASR benchmark.
"""
import argparse, base64, json, math, os, random, subprocess, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import signal, ndimage
import torch
from torch import nn
from torch.nn import functional as F
from ab import ROOT, FS, BW, HOP, MODES, band, rms, extract, build, interp, metrics, save_wav
from qso_cases import spell
from phonelink.espeak import Espeak
from rfsim import apply_iq

ALPHABET="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
MODES_RX=("ssb","f12_eq","f12_80","f12_mux","f12_cue")
NFFT=512
HOP_RX=320
BINS=slice(9,89)
FEATURE_DIM=BINS.stop-BINS.start+len(MODES_RX)
VERSION=1
TRAIN_VOICES=("en-us","en-gb-x-rp","en-us+f3","en-gb-x-rp+f2")
TEST_VOICES=("en-us","en-gb-x-rp")
HOLD_VOICES=("en-us+m3","en-gb-x-rp+f4")
CONDITIONS=(("clean",None,"peak"),("awgn",5,"mean"),("awgn",0,"mean"),("awgn",-5,"mean"),
            ("awgn",5,"peak"),("awgn",0,"peak"),("awgn",-5,"peak"),("mpp",0,"mean"))
TRAIN_COND=(CONDITIONS[0],CONDITIONS[0],CONDITIONS[0],*CONDITIONS[1:])

from cue import cue_waveform

def modulate(x,features,mode):
    if mode=="f12_cue": return cue_waveform(x,features)
    return build(x,mode,features)[0],0.

def encode_source(engine,text):
    pcm=engine.render(spell(text),is_phonemes=False)
    x=np.frombuffer(pcm,dtype="<i2").astype(np.float64)/32768
    g=math.gcd(engine.sample_rate,FS)
    return np.pad(signal.resample_poly(x,FS//g,engine.sample_rate//g),(HOP,HOP))

def rx_audio(tx,cond,seed):
    ch,snr,power=cond
    z=tx/max(1e-12,float(np.max(np.abs(tx))) if power=="peak" else rms(tx))
    rx=z if ch=="clean" else apply_iq(z,FS,ch,snr_db=snr,noise_bw_hz=BW,signal_power=1.,seed=seed)
    return band(rx).real

def features_rx(x,mode):
    # Trailing 32-ms window, emitted every 20 ms. Causal gain based only on
    # current and previous 20-ms blocks. No whole-utterance norm or timing.
    n=math.ceil(len(x)/HOP_RX)
    y=np.pad(x,(0,n*HOP_RX-len(x))).reshape(n,HOP_RX)
    p=np.mean(y*y,axis=1)
    p=signal.lfilter([.04],[1,-.96],p,zi=[.96*.16**2])[0]
    y=(y*np.minimum(5.,.16/np.sqrt(p+1e-12))[:,None]).reshape(-1)
    padded=np.pad(y,(NFFT-HOP_RX,0))
    frames=np.lib.stride_tricks.sliding_window_view(padded,NFFT)[::HOP_RX]
    win=signal.windows.hann(NFFT,sym=False)
    spec=np.abs(np.fft.rfft(frames*win,axis=1))[:,BINS]/win.sum()
    feat=np.log1p(1800*spec).astype(np.float32)
    tag=np.zeros((len(feat),len(MODES_RX)),np.float32)
    tag[:,MODES_RX.index(mode)]=1
    return np.concatenate((feat,tag),axis=1)

class TokenRx(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Conv1d(FEATURE_DIM,96,5)
        self.norm=nn.LayerNorm(96)
        self.conv2=nn.Conv1d(96,96,3)
        self.gru=nn.GRU(96,96,batch_first=True)
        self.out=nn.Linear(96,len(ALPHABET)+1)
    def forward(self,x):
        x=F.gelu(self.conv(F.pad(x.transpose(1,2),(4,0))).transpose(1,2))
        x=self.norm(x)
        x=F.gelu(self.conv2(F.pad(x.transpose(1,2),(2,0))).transpose(1,2))
        x,_=self.gru(x)
        return self.out(x).log_softmax(-1)

def greedy(logits,threshold=0.):
    ids=logits.argmax(-1).cpu().numpy().tolist()
    prev=0; result=[]
    for v in ids:
        if v and v!=prev: result.append(ALPHABET[v-1])
        prev=v
    return "".join(result)

def beam(logits,width=12):
    # Prefix beam CTC decoder; strictly acoustic scores, no length/prefix/
    # callsign grammar, no dictionary. Special blank/repeat handling.
    lp=logits.detach().cpu().numpy()
    beams={"":(0.,-np.inf)}
    for t,row in enumerate(lp):
        nxt={}
        for pref,(pb,pnb) in beams.items():
            both=np.logaddexp(pb,pnb)
            b0,b1=nxt.get(pref,(-np.inf,-np.inf))
            nxt[pref]=(np.logaddexp(b0,both+row[0]),b1)
            for ix in np.argpartition(row,-min(8,len(row)))[-min(8,len(row)):]:
                if not ix:continue
                char=ALPHABET[ix-1]
                if pref and pref[-1]==char:
                    b0,b1=nxt.get(pref,(-np.inf,-np.inf))
                    nxt[pref]=(b0,np.logaddexp(b1,pnb+row[ix]))
                    val=pb+row[ix]
                else:val=both+row[ix]
                new=pref+char
                b0,b1=nxt.get(new,(-np.inf,-np.inf))
                nxt[new]=(b0,np.logaddexp(b1,val))
        beams=dict(sorted(nxt.items(),key=lambda x:np.logaddexp(*x[1]),reverse=True)[:width])
    return max(beams,key=lambda k:np.logaddexp(*beams[k]))

def edit(a,b):
    row=list(range(len(b)+1))
    for i,ch in enumerate(a,1):
        r=[i]
        for j,c in enumerate(b,1):r.append(min(row[j]+1,r[-1]+1,row[j-1]+(ch!=c)))
        row=r
    return row[-1]

def random_calls(rng,n,used,plausible=False):
    out=[]
    prefixes=("K","N","W","AA","AG","KB","KD","KI","VE","VA","G","M","DL","F","VK","ZL","JA","PA","SM")
    while len(out)<n:
        if plausible:
            call=rng.choice(prefixes)+rng.choice("0123456789")+"".join(rng.choices(ALPHABET[:26],k=rng.choice((2,3))))
        else:
            # Balanced random symbol sequences, not a callsign-grammar prior.
            call="".join(rng.choices(ALPHABET,k=rng.randint(2,7)))
        if call in used: continue
        used.add(call);out.append(call)
    return out

def grouped_sources(calls,voices,rates,seed):
    rng=random.Random(seed)
    plan=defaultdict(list)
    for c in calls:plan[rng.choice(voices),rng.choice(rates)].append(c)
    for (voice,rate),items in sorted(plan.items()):
        # eSpeak initialization is process-global and repeated init can
        # deadlock. One process per configuration; bound each invocation.
        worker = """
import base64,json,sys
from phonelink.espeak import Espeak
from qso_cases import spell
e=Espeak(sys.argv[1],int(sys.argv[2]))
calls=json.load(sys.stdin)
print(json.dumps([e.sample_rate,[base64.b64encode(e.render(spell(c),is_phonemes=False)).decode() for c in calls]]))
"""
        env=dict(os.environ)
        env["PYTHONPATH"]=str(Path(__file__).parent)+os.pathsep+env.get("PYTHONPATH","")
        r=subprocess.run([sys.executable,"-c",worker,voice,str(rate)],
                         input=json.dumps(items),env=env,capture_output=True,
                         text=True,timeout=60,check=True)
        sr,encoded=json.loads(r.stdout)
        g=math.gcd(sr,FS)
        for call,pcm in zip(items,encoded):
            x=np.frombuffer(base64.b64decode(pcm),dtype="<i2").astype(np.float64)/32768
            yield call,voice,rate,np.pad(signal.resample_poly(x,FS//g,sr//g),(HOP,HOP))

def make_examples(calls,voices,rates,seed,split,all_conditions=False,out=None):
    rng=random.Random(seed)
    items=[];phys=[]
    for i,(call,voice,rate,x) in enumerate(grouped_sources(calls,voices,rates,seed)):
        f=extract(x)
        for mode in MODES_RX:
            pre,cued=modulate(x,f,mode);tx=band(pre)
            m=metrics(tx)
            m.update(split=split,call=call,voice=voice,rate=rate,mode=mode,cue_fraction=cued,airtime_s=len(x)/FS)
            phys.append(m)
            conditions=CONDITIONS if all_conditions else (rng.choice(TRAIN_COND),)
            for c in conditions:
                noise_seed=rng.randrange(2**30)
                y=rx_audio(tx,c,noise_seed)
                meta=dict(call=call,voice=voice,rate=rate,mode=mode,channel=c[0],snr=c[1],power=c[2],seed=noise_seed,airtime_s=len(x)/FS)
                items.append((features_rx(y,mode),meta))
                if out and i<2 and c in (CONDITIONS[0],CONDITIONS[2]):
                    save_wav(out/"wav"/f"{split}__{i}__{mode}__{c[0]}__{c[1]}__{c[2]}.wav",y)
        if (i+1)%64==0 or i+1==len(calls):print(f"{split}: {i+1}/{len(calls)} utterances, {len(items)} waveform/channel examples",flush=True)
    return items,phys

def batches(items,batch,rng=None):
    ids=list(range(len(items)))
    if rng:rng.shuffle(ids)
    for j in range(0,len(ids),batch):
        subset=[items[i] for i in ids[j:j+batch]]
        lengths=torch.tensor([len(f) for f,m in subset],dtype=torch.long)
        X=torch.zeros(len(subset),int(lengths.max()),FEATURE_DIM)
        ys=[];yl=[]
        for i,(f,m) in enumerate(subset):
            X[i,:len(f)]=torch.from_numpy(f)
            y=[ALPHABET.index(c)+1 for c in m["call"]];ys.extend(y);yl.append(len(y))
        yield X,lengths,torch.tensor(ys,dtype=torch.long),torch.tensor(yl,dtype=torch.long),[m for f,m in subset]

def evaluate(model,items,beam_width=0):
    out=[];model.eval()
    with torch.inference_mode():
        for X,lens,ys,yl,meta in batches(items,32):
            lp=model(X)
            for i,m in enumerate(meta):
                z=lp[i,:lens[i]]
                hyp=greedy(z)
                if beam_width: hyp=beam(z,beam_width)
                out.append(dict(**m,hyp=hyp,correct=hyp==m["call"],char_errors=edit(m["call"],hyp),ref_chars=len(m["call"])))
    return out

def summarize(rows):
    groups=defaultdict(list)
    for r in rows:groups[(r["mode"],r["channel"],r["snr"],r["power"])].append(r)
    return [dict(mode=k[0],channel=k[1],snr=k[2],power=k[3],n=len(rs),exact=sum(r["correct"] for r in rs),cer=sum(r["char_errors"] for r in rs)/sum(r["ref_chars"] for r in rs))
            for k,rs in sorted(groups.items(),key=lambda item:str(item[0]))]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,default=ROOT/"demo/cantus/phonetic-v1")
    ap.add_argument("--train",type=int,default=480);ap.add_argument("--eval",type=int,default=24)
    ap.add_argument("--init",type=Path,help="optional isolated-word checkpoint for acoustic warm start")
    ap.add_argument("--epochs",type=int,default=20);ap.add_argument("--seed",type=int,default=9201)
    a=ap.parse_args();out=a.out
    if out.exists():raise SystemExit("Output exists; use a new directory")
    (out/"wav").mkdir(parents=True)
    torch.manual_seed(a.seed);torch.set_num_threads(4)
    rng=random.Random(a.seed);used=set()
    # Exclude existing listening-test calls entirely: held-out results must
    # not be recycled as training labels.
    for p in (ROOT/"demo/cantus/copy-history").glob("*.json"):
        try:used.update(r["call"] for r in json.loads(p.read_text())["results"])
        except (OSError,ValueError,KeyError):pass
    tr=random_calls(rng,a.train,used)
    vd=random_calls(rng,32,used,True)
    te=random_calls(rng,a.eval,used,True)
    ho=random_calls(rng,a.eval,used,True)
    params=dict(version=VERSION,seed=a.seed,modes=MODES_RX,train=tr,validation=vd,test=te,heldout_voice=ho,
                train_voices=TRAIN_VOICES,test_voices=TEST_VOICES,heldout_voices=HOLD_VOICES,conditions=CONDITIONS,
                init=str(a.init) if a.init else None)
    (out/"manifest.json").write_text(json.dumps(params,indent=2))
    train,phys=make_examples(tr,TRAIN_VOICES,(145,168,190),a.seed+1,"train")
    val,_=make_examples(vd,TEST_VOICES,(156,180),a.seed+2,"validation")
    test,tp=make_examples(te,TEST_VOICES,(168,),a.seed+3,"test",True,out)
    hold,hp=make_examples(ho,HOLD_VOICES,(155,180),a.seed+4,"heldout_voice",True,out)
    (out/"rf_metrics.json").write_text(json.dumps(tp+hp,indent=2))
    model=TokenRx()
    if a.init:
        ck=torch.load(a.init,map_location="cpu",weights_only=True)
        if ck["alphabet"]!=ALPHABET or tuple(ck["modes"])!=MODES_RX:
            raise ValueError("Incompatible acoustic checkpoint")
        model.load_state_dict(ck["model"])
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.0001)
    lossfn=nn.CTCLoss(blank=0,zero_infinity=True)
    log=[];best=1e9
    for ep in range(1,a.epochs+1):
        st=time.perf_counter();model.train();total=0.;n=0
        for X,l,ys,yl,meta in batches(train,32,rng):
            loss=lossfn(model(X).transpose(0,1),ys,l,yl)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
            total+=float(loss.detach())*len(meta);n+=len(meta)
        vr=evaluate(model,val)
        cer=sum(v["char_errors"] for v in vr)/sum(v["ref_chars"] for v in vr)
        exact=sum(v["correct"] for v in vr)
        log.append(dict(epoch=ep,loss=total/n,validation_cer=cer,validation_exact=exact,validation_n=len(vr),seconds=time.perf_counter()-st))
        print(f"epoch {ep}: loss {total/n:.3f} validation CER {cer:.3f} exact {exact}/{len(vr)}",flush=True)
        if cer<best:
            best=cer
            torch.save(dict(version=VERSION,model=model.state_dict(),modes=MODES_RX,alphabet=ALPHABET,seed=a.seed),out/"token_rx.pt")
        (out/"training.json").write_text(json.dumps(log,indent=2))
    model.load_state_dict(torch.load(out/"token_rx.pt",map_location="cpu",weights_only=True)["model"])
    rows=evaluate(model,test);holdrows=evaluate(model,hold)
    # Acoustic beam can recover more than the greedy argmax, but benchmark
    # greedy first for runtime simplicity. Test sets never drive selection.
    for name,rs in (("test",rows),("heldout_voice",holdrows)):
        (out/(name+"_results.json")).write_text(json.dumps(rs,indent=2))
        summary=summarize(rs);(out/(name+"_summary.json")).write_text(json.dumps(summary,indent=2))
        print(name,flush=True)
        for r in summary:print(r,flush=True)
    print("complete",out,flush=True)
if __name__=="__main__":main()
