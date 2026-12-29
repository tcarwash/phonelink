"""Small supervised, causal-context acoustic information probe.

Not a deployment decoder. It predicts clean speech log magnitudes from
raw receiver spectra with past-only context (centered STFT adds 16 ms
lookahead). Offline Griffin-Lim renders listening/ASR fixtures. A future
streaming pitch-aware vocoder is needed for clean real-time audio.
"""
import argparse,json,time,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from ab import FS,BW,read_wav,extract,band,build,save_wav,rms,metrics
from recover import corpus,read_flac,stft,target,synth,SCALE,BINS,NFFT,HOP
from tx_design import TX_MODES,render
from cue import cue_waveform
from copy_channel import apply_iq

MODES=("ssb","ssb_level","f12_eq","f12_80","f12_cue","f12_level","f12_pitch","f12_hybrid")
HISTORY=8
CONDS=("clean","awgn","qrm1","qrm3")
def tx_wave(x,mode,f):
    z=render(x,mode,f)[0] if mode in TX_MODES else cue_waveform(x,f)[0] if mode=="f12_cue" else build(x,mode,f)[0]
    tx=band(z);return tx/(max(abs(tx))+1e-12)
def received(tx,ch,seed):
    y=tx if ch=="clean" else apply_iq(tx,FS,ch,snr_db=0,noise_bw_hz=BW,signal_power=1.,seed=seed)
    return band(y).real
def features(y,mode):
    # Fixed input scale, not normalized using the clean reference or future
    # utterance statistics. All variants use identical input representation.
    a=np.log1p(SCALE*abs(stft(y*.16)[BINS])).T.astype(np.float32)
    p=np.pad(a,((HISTORY,0),(0,0)),mode="edge")
    x=np.concatenate([p[i:i+len(a)] for i in range(HISTORY+1)],axis=1)
    tag=np.zeros((len(a),len(MODES)),np.float32);tag[:,MODES.index(mode)]=1
    return np.concatenate((x,tag),axis=1)
def model():
    return nn.Sequential(nn.Linear((HISTORY+1)*(BINS.stop-BINS.start)+len(MODES),192),nn.LayerNorm(192),nn.GELU(),nn.Linear(192,192),nn.GELU(),nn.Linear(192,NFFT//2+1),nn.Softplus())
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--manifest",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);ap.add_argument("--train",type=int,default=24);ap.add_argument("--epochs",type=int,default=7);a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);(a.out/"wav").mkdir()
    rng=random.Random(66991);torch.manual_seed(66991);torch.set_num_threads(3)
    xp=[];yp=[];files=corpus(a.train,66991)
    # Three conditions for each speaker and waveform; no text, no TTS
    # heldout source, no QRM parameters as inputs.
    for i,p in enumerate(files):
      x=read_flac(p)[:FS*5];f=extract(x);t=target(x)
      seeds={ch:rng.randrange(2**30) for ch in CONDS}
      for m in MODES:
        tx=tx_wave(x,m,f)
        for ch in ("clean","awgn",("qrm1","qrm3")[i%2]):
          y=received(tx,ch,seeds[ch])
          xp.append(features(y,m)[::3]);yp.append(t[::3])
      if (i+1)%6==0:print("prepare",i+1,len(files),flush=True)
    X=torch.from_numpy(np.concatenate(xp));Y=torch.from_numpy(np.concatenate(yp));del xp,yp
    m=model();opt=torch.optim.AdamW(m.parameters(),lr=.001)
    w=torch.full((NFFT//2+1,),.35);w[4:145]=1.
    mean=Y.mean(0).numpy()
    for e in range(a.epochs):
      total=0.
      for ids in torch.randperm(len(X)).split(768):
        pred=m(X[ids]);loss=((pred-Y[ids])**2*w).mean()
        opt.zero_grad();loss.backward();opt.step();total+=float(loss.detach())*len(ids)
      print("epoch",e+1,"mse",round(total/len(X),4),flush=True)
    torch.save(dict(state=m.state_dict(),modes=MODES,history=HISTORY,seed=66991),a.out/"model.pt")
    (a.out/"training.json").write_text(json.dumps(dict(train=[str(p) for p in files],epochs=a.epochs,examples=len(X),conditions=CONDS,modes=MODES,history=HISTORY),indent=2))
    del X,Y
    src=json.loads(a.manifest.read_text())["source_plan"];calls=sorted(set(v["call"] for v in src));chosen=random.Random(48973).sample(calls,2)
    src=[v for v in src if v["call"] in chosen];m.eval();results=[];items=[]
    for i,p in enumerate(src):
      x=read_wav(p["path"]);f=extract(x);t=target(x);seeds={ch:rng.randrange(2**30) for ch in CONDS}
      for mode in MODES:
        tx=tx_wave(x,mode,f)
        for ch in CONDS:
          y=received(tx,ch,seeds[ch]);inp=features(y,mode)
          start=time.perf_counter()
          with torch.inference_mode():pred=m(torch.from_numpy(inp)).numpy()
          seconds=time.perf_counter()-start
          loss=float(np.mean((pred[:,4:145]-t[:,4:145])**2))
          base=float(np.mean((mean[4:145]-t[:,4:145])**2))
          results.append(dict(call=p["call"],voice=p["voice"],mode=mode,condition=ch,mse=loss,constant_mse=base,recovery=1-loss/base,inference_rtf=seconds/(len(x)/FS)))
          # Evaluation audio, not real-time playback. No oracle phase.
          if ch in ("clean","awgn"):
            wav=(a.out/"wav"/f"{i:02}-{mode}-{ch}.wav").resolve()
            recovered=synth(np.expm1(np.clip(pred.T,0,9))/SCALE,len(x),iters=16)
            save_wav(wav,recovered)
            tm=metrics(tx)
            items.append(dict(id=wav.stem,wav=str(wav),ref=p["text"],call=p["call"],voice=p["voice"],mode=mode,condition=ch,snr_db=None if ch=="clean" else 0,tx=tm,prefilter=tm,fraction_power_retained=1.,chirps=None,airtime_s=len(x)/FS))
      print("holdout source",i+1,len(src),flush=True)
    (a.out/"results.json").write_text(json.dumps(results,indent=2));(a.out/"items.json").write_text(json.dumps(items,indent=2))
    for mode in MODES:
      print(mode,[(ch,round(float(np.mean([r["recovery"] for r in results if r["mode"]==mode and r["condition"]==ch])),3)) for ch in CONDS],flush=True)
if __name__=="__main__":main()
