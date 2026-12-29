"""Causal Kitten-domain token RX pilot; raw equal F1/F2 vs chirp75.
No grammar/callsign list. TX offline; causal past-only spectral/cue features;
greedy CTC sequence recognition, not speech synthesis.
"""
import argparse,json,random,time,math
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy import signal
import torch
from torch import nn
import torch.nn.functional as F
from ab import FS,BW,band,build,extract,read_wav
from chirp_event import components,batch_evidence,N
from copy_channel import apply_iq
ALPHABET='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
MODES=('f12_eq','chirp75')
CONDS=(('clean',None),('awgn',5),('awgn',0),('qrm1',0))
HOP=320
DIM=80+80+2+4
def waveform(x,f,mode):
    if mode=='chirp75':
        c,k,_=components(x,f,.75);z=band(c)+band(k)
    else:z=band(build(x,'f12_eq',f)[0])
    return z/max(float(np.max(abs(z))),1e-12)
def features(audio,mode):
    # 20-ms hop. Causal STFT and scale; 32/64 ms trailing windows.
    n=math.ceil(len(audio)/HOP)
    a=np.pad(audio,(0,n*HOP-len(audio))).reshape(n,HOP)
    p=np.mean(a*a,axis=1);p=signal.lfilter([.04],[1,-.96],p,zi=[.96*.16**2])[0]
    y=(a*np.minimum(5.,.16/np.sqrt(p+1e-12))[:,None]).reshape(-1)
    spec=[]
    for bins in (512,1024):
        frames=np.lib.stride_tricks.sliding_window_view(np.pad(y,(bins-HOP,0)),bins)[::HOP]
        win=signal.windows.hann(bins,sym=False)
        mag=np.abs(np.fft.rfft(frames*win,axis=1))/win.sum()
        if bins==512:s=mag[:,9:89]
        else:s=mag[:,18:178].reshape(n,80,2).mean(axis=2)
        spec.append(np.log1p(1800*s).astype(np.float32))
    modes=np.zeros((n,2),np.float32);modes[:,MODES.index(mode)]=1
    cue=np.zeros((n,4),np.float32)
    if mode=='chirp75':
        # batch_evidence returns start-indexed normalized correlations, but
        # only expose evidence AFTER the matching N samples have arrived.
        # Every feature timestamp is its 20 ms block's end; no future cue.
        sc,_=batch_evidence(audio)
        for i in range(n):
            end=min((i+1)*HOP,len(audio))
            lo=max(0,i*HOP-N+1);hi=min(len(sc),end-N+1)
            if hi>lo:cue[i]=sc[lo:hi].max(axis=0)
    return np.concatenate((*spec,modes,cue),axis=1)
def prepare(rows,split,out,seed):
    rng=random.Random(seed);items=[]
    for j,r in enumerate(rows):
        x=read_wav(r['path']);f=extract(x);label=r.get('label',r.get('call'))
        if split=='train':
            choices=[rng.choice([CONDS[0],CONDS[0],CONDS[1],CONDS[2],CONDS[3]])]
            # Isolated pretraining gets a clear clean anchor in addition to
            # random channel conditions; connected set uses one draw per clip.
            if r['kind']=='isolated' and choices[0]!=CONDS[0]:choices.append(CONDS[0])
        else:
            choices=[CONDS[0],CONDS[2],CONDS[3]] if r.get('kind')!='isolated' else [CONDS[0]]
        seeds={q:rng.randrange(2**30) for q in choices}
        for mode in MODES:
            tx=waveform(x,f,mode)
            for ch,snr in choices:
                z=tx if ch=='clean' else apply_iq(tx,FS,ch,snr_db=snr,noise_bw_hz=BW,signal_power=1.,seed=seeds[ch,snr])
                a=band(z).real;v=features(a,mode)
                meta=dict(label=label,voice=r['voice'],kind=r.get('kind','connected'),mode=mode,channel=ch,snr=snr)
                items.append((v,meta))
        if (j+1)%50==0 or j+1==len(rows):print(split,j+1,'/',len(rows),'features',len(items),flush=True)
    return items
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv=nn.Conv1d(DIM,96,5);self.norm=nn.LayerNorm(96)
        self.conv2=nn.Conv1d(96,96,3);self.gru=nn.GRU(96,96,batch_first=True)
        self.out=nn.Linear(96,37);self.aux=nn.Linear(96,36)
    def forward(self,x):
        x=F.gelu(self.norm(self.conv(F.pad(x.transpose(1,2),(4,0))).transpose(1,2)))
        x=F.gelu(self.conv2(F.pad(x.transpose(1,2),(2,0))).transpose(1,2))
        h,_=self.gru(x)
        return self.out(h).log_softmax(-1),h
def batches(items,batch,rng=None,device='cpu'):
    ids=list(range(len(items)))
    if rng:rng.shuffle(ids)
    for j in range(0,len(ids),batch):
        ss=[items[i] for i in ids[j:j+batch]]
        lens=torch.tensor([len(x) for x,m in ss],dtype=torch.long)
        X=torch.zeros(len(ss),int(lens.max()),DIM);ys=[];yl=[];meta=[]
        for i,(f,m) in enumerate(ss):
            X[i,:len(f)]=torch.from_numpy(f);y=[ALPHABET.index(c)+1 for c in m['label']]
            ys.extend(y);yl.append(len(y));meta.append(m)
        yield X.to(device),lens,torch.tensor(ys,dtype=torch.long),torch.tensor(yl,dtype=torch.long),meta
def greedy(z):
    ids=z.argmax(-1).detach().cpu().tolist();last=0;out=''
    for i in ids:
        if i and i!=last:out+=ALPHABET[i-1]
        last=i
    return out
def edit(a,b):
    r=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        q=[i]
        for j,y in enumerate(b,1):q.append(min(q[-1]+1,r[j]+1,r[j-1]+(x!=y)))
        r=q
    return r[-1]
def evaluate(model,items,device,erase=False):
    out=[];model.eval()
    with torch.inference_mode():
        for X,l,ys,yl,m in batches(items,32,device=device):
            if erase:X[:,:,-4:]=0
            lp,_=model(X)
            for i,q in enumerate(m):
                h=greedy(lp[i,:l[i]])
                out.append(dict(**q,hyp=h,correct=h==q['label'],err=edit(q['label'],h),ref=len(q['label']),erased=erase))
    return out
def summary(rows):
    g=defaultdict(list)
    for r in rows:g[(r['mode'],r['channel'],r['snr'],r['erased'])].append(r)
    return [dict(mode=k[0],channel=k[1],snr=k[2],erased=k[3],n=len(v),
         exact=sum(r['correct'] for r in v),cer=sum(r['err'] for r in v)/sum(r['ref'] for r in v)) for k,v in g.items()]
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--epochs',type=int,default=12);p.add_argument('--pretrain',type=int,default=5)
    p.add_argument('--device',default='cpu');a=p.parse_args()
    torch.manual_seed(44301);torch.set_num_threads(3)
    rng=random.Random(44301);d=json.loads(a.manifest.read_text())
    if not d['complete']:raise RuntimeError('incomplete source corpus')
    a.out.mkdir(parents=True,exist_ok=False)
    # Store actual split summaries and training parameters, no source leakage.
    train=prepare([x for x in d['source_plan'] if x['split']=='train'],'train',a.out,44302)
    val=prepare([x for x in d['source_plan'] if x['split']=='validation' and x['kind']=='connected'],'val',a.out,44303)
    test=prepare(d['heldout_test'],'test',a.out,44304)
    model=Model().to(a.device);opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.0001)
    ctc=nn.CTCLoss(blank=0,zero_infinity=True)
    isolated=[v for v in train if v[1]['kind']=='isolated']
    log=[];best=1e9
    for ep in range(1,a.pretrain+a.epochs+1):
        st=time.perf_counter();model.train();total=0.;n=0
        pre=ep<=a.pretrain
        for X,l,y,yl,m in batches(isolated if pre else train,32,rng,a.device):
            # Erase cue features for a random 25% of utterances, to train
            # missing-cue fallback; no ground truth cue features enter RX.
            keep=(torch.rand(X.shape[0],1,1,device=X.device)>.25)
            X[:,:,-4:]*=keep
            lp,h=model(X)
            loss=ctc(lp.transpose(0,1),y.to(a.device),l,yl)
            if pre:
                mask=(torch.arange(h.shape[1],device=h.device)[None,:]<l.to(h.device)[:,None])
                pool=(h*mask[:,:,None]).sum(1)/l.to(h.device)[:,None]
                loss=loss+.65*F.cross_entropy(model.aux(pool),y.to(a.device)-1)
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
            total+=float(loss.detach())*len(m);n+=len(m)
        vr=evaluate(model,val,a.device);cer=sum(v['err'] for v in vr)/sum(v['ref'] for v in vr);exact=sum(v['correct'] for v in vr)
        rec=dict(epoch=ep,stage='isolated' if pre else 'connected',loss=total/n,validation_cer=cer,validation_exact=exact,n=len(vr),seconds=time.perf_counter()-st);log.append(rec)
        print(rec,flush=True)
        if not pre and cer<best:
            best=cer;torch.save(dict(model=model.state_dict(),alphabet=ALPHABET,modes=MODES,dim=DIM,seed=44301),a.out/'token_rx.pt')
        (a.out/'training.json').write_text(json.dumps(log,indent=2))
    model.load_state_dict(torch.load(a.out/'token_rx.pt',map_location=a.device,weights_only=True)['model'])
    # Held-out same waveforms, same weights, cue evidence vs erasure.
    rows=evaluate(model,test,a.device)+evaluate(model,[v for v in test if v[1]['mode']=='chirp75'],a.device,erase=True)
    (a.out/'test_results.json').write_text(json.dumps(rows,indent=2))
    s=summary(rows);(a.out/'test_summary.json').write_text(json.dumps(s,indent=2))
    for q in s:print(q,flush=True)
if __name__=='__main__':main()
