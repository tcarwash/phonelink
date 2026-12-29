"""Cue-conditioned spectral reconstruction ablation, no oracle cue input.
Same received audio, same weights; compare real extracted cues, erased
cues and class-scrambled cues. Not a production vocoder/ASR benchmark.
"""
import argparse,json,random,time,statistics
from pathlib import Path
import numpy as np
import torch
from torch import nn
from ab import FS,BW,read_wav,extract,band
from recover import corpus,read_flac,target,NFFT,HOP
from dual_probe import features as spectral_features
from coded_event import EVENT_MODE,components,batch_evidence,neural_cue_frames
from coded_texture import candidates,detect_from_candidates
from copy_channel import apply_iq

CONDS=(("clean",None),("awgn",10),("awgn",5),("awgn",0),("qrm1",0))
DELAY=round(.100*FS)
def tx(x):
    a,b,c,_=components(x,EVENT_MODE,extract(x));z=band(a+b+c);return z/(max(abs(z))+1e-12)
def input_features(z,ch,snr,seed,threshold):
    y=z if ch=="clean" else apply_iq(z,FS,ch,snr_db=snr,noise_bw_hz=BW,signal_power=1.,seed=seed)
    audio=band(y).real
    d=detect_from_candidates(candidates(batch_evidence(audio)),threshold)
    spec=spectral_features(audio,"f12_eq")
    side=neural_cue_frames(d,len(spec)*HOP,hop=HOP,delay=DELAY)[:len(spec)]
    assert len(spec)==len(side)
    return np.concatenate([spec,side],axis=1)
def main():
    p=argparse.ArgumentParser();p.add_argument("--manifest",type=Path,required=True);p.add_argument("--calibration",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--train",type=int,default=24);p.add_argument("--epochs",type=int,default=6);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);cal=json.loads(a.calibration.read_text());th=cal["chosen"]["threshold"]
    rng=random.Random(68922);torch.manual_seed(68922);torch.set_num_threads(3)
    fxs=[];fys=[];files=corpus(a.train,68922)
    for i,path in enumerate(files):
        x=read_flac(path)[:FS*5];z=tx(x);y=target(x)
        for ch,snr in CONDS:
            q=input_features(z,ch,snr,rng.randrange(2**30),th)
            fxs.append(q[::2]);fys.append(y[::2])
        if (i+1)%6==0:print("prepare",i+1,len(files),flush=True)
    X=torch.from_numpy(np.concatenate(fxs));Y=torch.from_numpy(np.concatenate(fys));del fxs,fys
    print("examples",len(X),"cue-supported",float(X[:,-1].mean()),flush=True)
    dim=X.shape[1];m=nn.Sequential(nn.Linear(dim,192),nn.LayerNorm(192),nn.GELU(),nn.Linear(192,192),nn.GELU(),nn.Linear(192,NFFT//2+1),nn.Softplus())
    opt=torch.optim.AdamW(m.parameters(),lr=.001);w=torch.full((NFFT//2+1,),.35);w[4:145]=1.
    mean=Y.mean(0).numpy()
    for e in range(a.epochs):
        loss_sum=0.
        for ids in torch.randperm(len(X)).split(768):
            q=X[ids].clone()
            # Expose the same model to both available and erased cues;
            # prevent the ablation from being an out-of-training-domain input.
            erase=torch.rand(len(ids))<.5;q[erase,-5:]=0.
            pred=m(q);loss=((pred-Y[ids])**2*w).mean()
            opt.zero_grad();loss.backward();opt.step();loss_sum+=float(loss.detach())*len(ids)
        print("epoch",e+1,"mse",round(loss_sum/len(X),4),flush=True)
    torch.save(dict(state=m.state_dict(),threshold=th,delay=DELAY,input_dim=dim,files=[str(p) for p in files],epochs=a.epochs,seed=68922),a.out/"model.pt")
    src=[v for v in json.loads(a.manifest.read_text())["source_plan"] if v["call"] in set(cal["test_calls"])]
    rows=[];nrng=np.random.default_rng(69510);m.eval()
    for i,v in enumerate(src):
        x=read_wav(v["path"]);z=tx(x);y=target(x)[:,4:145]
        for ch,snr in CONDS:
            q=input_features(z,ch,snr,rng.randrange(2**30),th);sel=q[:,-1]>.5
            no=q.copy();no[:,-5:]=0.
            perm=q.copy()
            # Preserve timing and acceptance confidence, but scramble four
            # acoustic label evidence channels per sample with a fixed
            # permutation. Avoid leaking oracle cue class/position.
            perm[sel,-5:-1]=perm[sel,-5:-1][:,[2,3,0,1]]
            with torch.inference_mode():
                pred=[m(torch.from_numpy(r)).numpy()[:,4:145] for r in (q,no,perm)]
            errors=[np.mean((r-y)**2,axis=1) for r in pred]
            vals=dict(call=v["call"],voice=v["voice"],channel=ch,snr=snr,n=len(q),cue_frames=int(sel.sum()),cue_mse=float(errors[0].mean()),none_mse=float(errors[1].mean()),scramble_mse=float(errors[2].mean()),constant_mse=float(np.mean((mean[4:145]-y)**2)))
            if sel.any():
                vals.update(cue_supported_mse=float(errors[0][sel].mean()),none_supported_mse=float(errors[1][sel].mean()),scramble_supported_mse=float(errors[2][sel].mean()))
            rows.append(vals)
        print("heldout",i+1,len(src),flush=True)
    (a.out/"results.json").write_text(json.dumps(rows,indent=2))
    report=[]
    for ch,snr in CONDS:
        r=[v for v in rows if v["channel"]==ch and v["snr"]==snr]
        t=sum(x["n"] for x in r);k=sum(x["cue_frames"] for x in r)
        meanv=lambda key:sum(x["n"]*x[key] for x in r)/t
        means=lambda key:sum(x["cue_frames"]*x[key] for x in r if x["cue_frames"])/max(1,k)
        o=dict(channel=ch,snr=snr,n=t,cue_frames=k,cue_fraction=k/t,overall_cue=meanv("cue_mse"),overall_none=meanv("none_mse"),overall_scramble=meanv("scramble_mse"),constant=meanv("constant_mse"),supported_cue=means("cue_supported_mse"),supported_none=means("none_supported_mse"),supported_scramble=means("scramble_supported_mse"));report.append(o);print(o,flush=True)
    (a.out/"summary.json").write_text(json.dumps(report,indent=2))
if __name__=="__main__":main()
