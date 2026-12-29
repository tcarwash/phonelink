"""Causal GRU acoustic model + offline local Vocos speech synthesis pilot.

Train on real speech, no transcripts or ASR supervision. Mode-specific event
coded TX, actual received side evidence; cue dropout, identical model ablation.
Centered spectral input + delayed cue frames as in coded_neural_probe.
Vocos copy-synthesis control checks its native feature path. Vocos is
noncausal in this pilot; no claim of streaming end-to-end latency.
"""
import argparse,json,random,time,statistics
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy import signal
from vocos import Vocos
from ab import FS,read_wav,band,metrics,save_wav
from recover import corpus,read_flac,norm_audio,HOP
from coded_neural_probe import tx,input_features
from copy_channel import apply_iq
from ab import BW

VFS=24000;VHOP=256
TRAIN_CONDS=(("clean",None),("awgn",10),("awgn",5),("awgn",0),("qrm1",0))
TEST_CONDS=(("clean",None),("awgn",5),("awgn",0),("qrm1",0))
class MelModel(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.proj=nn.Sequential(nn.Linear(dim,128),nn.LayerNorm(128),nn.GELU())
        self.temporal=nn.GRU(128,112,num_layers=2,batch_first=True)
        self.out=nn.Sequential(nn.LayerNorm(112),nn.Linear(112,100))
    def forward(self,x):
        q,_=self.temporal(self.proj(x));return self.out(q)
def align(y,n,from_hop,to_hop):
    s=np.arange(len(y))*from_hop;t=np.arange(n)*to_hop
    return np.stack([np.interp(t,s,y[:,k]) for k in range(y.shape[1])],axis=-1).astype(np.float32)
def vocoder():
    root=Path.home()/".cache/huggingface/hub/models--charactr--vocos-mel-24khz/snapshots"
    config=sorted(root.glob("*/config.yaml"))[0]
    v=Vocos.from_hparams(str(config));v.load_state_dict(torch.load(config.parent/"pytorch_model.bin",map_location="cpu",weights_only=True));v.eval()
    return v,config.parent
def native_mel(v,x):
    y=signal.resample_poly(norm_audio(x),3,2)
    with torch.inference_mode(): m=v.feature_extractor(torch.from_numpy(y.astype(np.float32))[None,:])[0].T.numpy()
    return m
def output(v,mel,n):
    st=time.perf_counter()
    with torch.inference_mode():y=v.decode(torch.from_numpy(mel.T.copy())[None,:]).squeeze().numpy()
    y=signal.resample_poly(y,2,3);y=np.pad(y,(0,max(0,n-len(y))))[:n]
    return y,(time.perf_counter()-st)/(n/FS)
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--manifest",type=Path,required=True);ap.add_argument("--calibration",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);ap.add_argument("--train",type=int,default=32);ap.add_argument("--epochs",type=int,default=8);a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);(a.out/"wav").mkdir()
    torch.set_num_threads(4);torch.manual_seed(84371);rng=random.Random(84371)
    cal=json.loads(a.calibration.read_text());th=cal["chosen"]["threshold"];v,vpath=vocoder()
    files=corpus(a.train,84371);pairs=[]
    for i,p in enumerate(files):
        x=read_flac(p)[:FS*5];z=tx(x);mel=native_mel(v,x)
        for ch,snr in TRAIN_CONDS:
            q=input_features(z,ch,snr,rng.randrange(2**30),th)
            target=align(mel,len(q),VHOP/VFS,HOP/FS)
            pairs.append((q,target))
        if (i+1)%8==0:print("prepare",i+1,len(files),flush=True)
    mean=np.concatenate([y for _,y in pairs]).mean(axis=0);std=np.maximum(.65,np.concatenate([y for _,y in pairs]).std(axis=0))
    m=MelModel(pairs[0][0].shape[1]);opt=torch.optim.AdamW(m.parameters(),lr=.001)
    for ep in range(a.epochs):
        order=list(range(len(pairs)));rng.shuffle(order);total=0.;count=0
        for j in range(0,len(order),8):
            b=[pairs[i] for i in order[j:j+8]];L=max(len(x) for x,_ in b)
            X=np.zeros((len(b),L,b[0][0].shape[1]),np.float32);Y=np.zeros((len(b),L,100),np.float32);mask=np.zeros((len(b),L),bool)
            for k,(x,y) in enumerate(b):
                X[k,:len(x)]=x;Y[k,:len(y)]=(y-mean)/std;mask[k,:len(x)]=True
                if rng.random()<.5:X[k,:len(x),-5:]=0.
            X=torch.from_numpy(X);Y=torch.from_numpy(Y);mask=torch.from_numpy(mask)
            pred=m(X);loss=nn.functional.smooth_l1_loss(pred[mask],Y[mask])
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),2.);opt.step()
            total+=float(loss.detach())*int(mask.sum());count+=int(mask.sum())
        print("epoch",ep+1,"smooth L1",round(total/count,4),flush=True)
    torch.save(dict(state=m.state_dict(),mean=mean.tolist(),std=std.tolist(),input_dim=pairs[0][0].shape[1],threshold=th,vocoder=str(vpath),train=[str(p) for p in files],epochs=a.epochs),a.out/"model.pt")
    del pairs;m.eval()
    # Same six heldout call texts, two TTS voices. All 12 for acoustics,
    # 6 source clips for rendered audio/ASR, same group across arms.
    src=[r for r in json.loads(a.manifest.read_text())["source_plan"] if r["call"] in set(cal["test_calls"])]
    render_calls=set(sorted(cal["test_calls"])[:3])
    rows=[];items=[]
    for i,r in enumerate(src):
        x=read_wav(r["path"]);z=tx(x);tm=metrics(z);mel=native_mel(v,x)
        def save(mode,ch,snr,y,rtf):
            wav=(a.out/"wav"/f"{i:02}-{mode}-{ch}-{snr}.wav").resolve()
            save_wav(wav,y)
            items.append(dict(id=wav.stem,wav=str(wav),ref=r["text"],call=r["call"],voice=r["voice"],mode=mode,condition=ch,snr_db=snr,tx=tm,prefilter=tm,fraction_power_retained=1.,chirps=None,airtime_s=len(x)/FS,render_rtf=rtf))
        if r["call"] in render_calls:
            y,rtf=output(v,mel,len(x));save("oracle_vocos","clean",None,y,rtf)
        for ch,snr in TEST_CONDS:
            seed=rng.randrange(2**30);q=input_features(z,ch,snr,seed,th)
            no=q.copy();no[:,-5:]=0.;target=align(mel,len(q),VHOP/VFS,HOP/FS)
            st=time.perf_counter()
            with torch.inference_mode():
                pred=m(torch.from_numpy(np.stack((q,no)))).numpy()*std+mean
            inference=(time.perf_counter()-st)/(len(x)/FS)
            sel=q[:,-1]>.5;e=np.mean((pred-target)**2,axis=-1)
            rows.append(dict(call=r["call"],voice=r["voice"],channel=ch,snr=snr,frames=len(q),cue_frames=int(sel.sum()),mel_mse_with=float(e[0].mean()),mel_mse_without=float(e[1].mean()),supported_with=float(e[0,sel].mean()) if sel.any() else None,supported_without=float(e[1,sel].mean()) if sel.any() else None,acoustic_inference_rtf=inference))
            if r["call"] in render_calls:
                rx=z if ch=="clean" else apply_iq(z,FS,ch,snr_db=snr,noise_bw_hz=BW,signal_power=1.,seed=seed)
                save("raw_event",ch,snr,band(rx).real,0.)
                for j,mode in enumerate(("vocos_cues","vocos_erased")):
                    pm=align(pred[j],len(mel),HOP/FS,VHOP/VFS)
                    pm=np.clip(pm,-12.,7.).astype(np.float32)
                    y,rtf=output(v,pm,len(x));save(mode,ch,snr,y,rtf)
        print("heldout",i+1,len(src),flush=True)
    (a.out/"results.json").write_text(json.dumps(rows,indent=2));(a.out/"items.json").write_text(json.dumps(items,indent=2))
    for ch,snr in TEST_CONDS:
        rs=[r for r in rows if r["channel"]==ch and r["snr"]==snr]
        n=sum(r["frames"] for r in rs);k=sum(r["cue_frames"] for r in rs)
        avg=lambda key:sum(r["frames"]*r[key] for r in rs)/n
        ac=lambda key:sum(r["cue_frames"]*r[key] for r in rs if r["cue_frames"])/max(1,k)
        print(ch,snr,"cue/erased overall",round(avg("mel_mse_with"),4),round(avg("mel_mse_without"),4),"supported",round(ac("supported_with"),4),round(ac("supported_without"),4),"cue coverage",round(k/n,3),flush=True)
    print("rendered",len(items),"vocoder RTF median",statistics.median(r["render_rtf"] for r in items if r["mode"]!="raw_event"),flush=True)
if __name__=="__main__":main()
