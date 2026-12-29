#!/usr/bin/env python3
"""Experimental receive-only neural magnitude model, no text, no test data training.

Train on local LibriSpeech train-clean-100 speakers; evaluate VCTK holdout.
The learned stage predicts full-band log magnitude from context of received
audio, then Griffin-Lim supplies phase. Offline/noncausal, not a vocoder
claim, and not optimized for deployment.
"""
import argparse
import json
from pathlib import Path
import random
import numpy as np
from scipy import signal
from scipy.io import wavfile
from ab import ROOT, FS, BW, MODES, read_wav, rms, extract, build, band, save_wav, build_html
from rfsim import apply_iq
import torch
from torch import nn
import soundfile as sf

NFFT=512
HOP=160
RADIUS=4
BINS=slice(9,89)
VARIANTS=[m for m in MODES if m not in ("ssb","sing")]
SCALE=1800.
VERSION=1

def norm_audio(x):
    return x*min(.16/rms(x),.95/(max(abs(x))+1e-10))

def stft(x):
    return signal.stft(x,FS,nperseg=NFFT,noverlap=NFFT-HOP,nfft=NFFT,boundary="zeros",padded=True)[2]

def context(z,mode):
    m=np.log1p(SCALE*abs(z[BINS])).T.astype(np.float32)
    p=np.pad(m,((RADIUS,RADIUS),(0,0)),mode="edge")
    a=np.concatenate([p[i:i+len(m)] for i in range(2*RADIUS+1)],axis=1)
    h=np.zeros((len(a),len(VARIANTS)),np.float32)
    h[:,VARIANTS.index(mode)]=1
    return np.concatenate([a,h],axis=1)

def target(x):
    return np.log1p(SCALE*abs(stft(norm_audio(x)))).T.astype(np.float32)

def read_flac(p):
    x,sr=sf.read(p,dtype="float64")
    assert sr==FS and x.ndim==1
    return np.pad(x[:FS*7],(320,320))

def corpus(n,seed):
    root=ROOT/"demo/open_speech/librispeech/LibriSpeech/train-clean-100"
    speakers=sorted(root.iterdir())
    rng=random.Random(seed)
    rng.shuffle(speakers)
    out=[]
    for spk in speakers:
        files=sorted(spk.glob("*/*.flac"))
        if files:
            out.append(rng.choice(files))
        if len(out)==n: break
    return out

def make_model():
    return nn.Sequential(nn.Linear((2*RADIUS+1)*(BINS.stop-BINS.start)+len(VARIANTS),256),nn.LayerNorm(256),nn.GELU(),
                         nn.Linear(256,256),nn.GELU(),nn.Linear(256,NFFT//2+1),nn.Softplus())

def synth(mag,n,seed=22,iters=24):
    rng=np.random.default_rng(seed)
    z=mag*np.exp(2j*np.pi*rng.random(mag.shape))
    for _ in range(iters):
        _,x=signal.istft(z,FS,nperseg=NFFT,noverlap=NFFT-HOP,nfft=NFFT,boundary=True)
        r=stft(x)[:,:mag.shape[1]]
        if r.shape!=mag.shape:
            r=np.pad(r,((0,0),(0,mag.shape[1]-r.shape[1])))
        z=mag*r/(abs(r)+1e-10)
    _,x=signal.istft(z,FS,nperseg=NFFT,noverlap=NFFT-HOP,nfft=NFFT,boundary=True)
    return np.pad(x,(0,max(0,n-len(x))))[:n]

def train(out, n, epochs, seed):
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    paths=corpus(n,seed)
    xx=[]; yy=[]
    for i,p in enumerate(paths):
        x=read_flac(p)
        feats=extract(x)
        y=target(x)
        for mode in VARIANTS:
            z,_=build(x,mode,feats)
            tx=band(z)
            tx/=rms(tx)
            ch=rng.choice(["clean","clean","awgn","mpp"])
            snr=float(rng.choice([-5,0,5]))
            rx=tx if ch=="clean" else apply_iq(tx,FS,str(ch),snr_db=snr,noise_bw_hz=BW,signal_power=1.,seed=int(rng.integers(2**30)))
            audio=norm_audio(band(rx).real)
            a=context(stft(audio),mode)
            assert len(a)==len(y)
            # Select each second frame to bound memory.
            xx.append(a[::2]); yy.append(y[::2])
        if (i+1)%8==0: print("training utterances prepared",i+1,len(paths),flush=True)
    X=torch.from_numpy(np.concatenate(xx)); Y=torch.from_numpy(np.concatenate(yy))
    del xx,yy
    print("training examples",len(X),flush=True)
    model=make_model()
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    # Give intelligibility-band bins higher weight; predict full magnitude.
    weight=torch.full((NFFT//2+1,),.4)
    weight[4:145]=1.
    for epoch in range(epochs):
        total=0.
        for ids in torch.randperm(len(X)).split(512):
            pred=model(X[ids])
            loss=((pred-Y[ids])**2*weight).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            total+=float(loss.detach())*len(ids)
        print(f"epoch {epoch+1}/{epochs} weighted MSE {total/len(X):.5f}",flush=True)
    out.mkdir(parents=True,exist_ok=True)
    torch.save({"state":model.state_dict(),"version":VERSION,"variants":VARIANTS,"seed":seed},out/"decoder.pt")
    (out/"training.json").write_text(json.dumps(dict(version=VERSION,speakers=len(paths),files=[str(p.relative_to(ROOT)) for p in paths],epochs=epochs,seed=seed,examples=len(X),training_subset="LibriSpeech train-clean-100",eval_subset="VCTK"),indent=2))
    return model

def evaluate(model,raw,out):
    model.eval()
    out.mkdir(parents=True,exist_ok=True); (out/"wav").mkdir(exist_ok=True)
    rows=[]
    for r in json.loads((raw/"items.json").read_text()):
        mode=r["mode"]
        if mode not in VARIANTS: continue
        sr,x=wavfile.read(r["wav"])
        assert sr==FS
        x=x.astype(float)/32768.
        a=context(stft(x),mode)
        with torch.inference_mode():
            pred=model(torch.from_numpy(a)).numpy()
        mag=np.expm1(np.clip(pred,0,9)).T/SCALE
        recovered=synth(mag,len(x))
        name=r["id"]+"__neural.wav"
        p=out/"wav"/name
        gain=save_wav(p,recovered)
        rows.append(dict(r,id=r["id"]+"__neural",wav=str(p.resolve()),decoder="mlp_stft_griffinlim",playback_gain=gain))
        if len(rows)%12==0: print("reconstructed",len(rows),flush=True)
    (out/"items.json").write_text(json.dumps(rows,indent=2))
    build_html(out,rows)
    print("wrote",len(rows),"recovered clips",flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--raw",type=Path,default=ROOT/"demo/cantus/v0")
    p.add_argument("--out",type=Path,default=ROOT/"demo/cantus/v0-neural")
    p.add_argument("--train",type=int,default=48)
    p.add_argument("--epochs",type=int,default=9)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--reuse",action="store_true")
    args=p.parse_args()
    if args.reuse:
        torch.set_num_threads(4)
        model=make_model()
        ck=torch.load(args.out/"decoder.pt",map_location="cpu",weights_only=True)
        assert ck["version"]==VERSION and ck["variants"]==VARIANTS
        model.load_state_dict(ck["state"])
    else:
        model=train(args.out,args.train,args.epochs,args.seed)
    evaluate(model,args.raw,args.out)
if __name__=="__main__":
    main()
