"""Experimental power-switched acoustic chirp cues for actual Cantus.

Uses the existing equal-F1/F2 TX and four label-free acoustic classes. An
event briefly attenuates the core and emits a wide chirp, not an additive
always-on carrier. Offline source analysis and final peak normalization;
not a live encoder. No callsign knowledge or audio cancellation.
"""
import numpy as np
from scipy import signal,ndimage
from ab import FS,band,build
N=round(.064*FS); HOP=FS//100
BUDGETS={'f12_chirp35':.35,'f12_chirp55':.55,'f12_chirp75':.75}
LABELS=('low-transient','low-sustained','high-transient','high-sustained')
T=np.arange(N)/FS; TAPER=signal.windows.tukey(N,.3)
OFFSETS=(-30,-15,0,15,30)
RX_FILTER=signal.butter(4,(300,2700),fs=FS,btype='bandpass',output='sos')
def make_chirp(i):
    f0,f1=((350,1850),(1050,2650))[i//2]
    if i%2:f0,f1=f1,f0
    return TAPER*np.exp(2j*np.pi*np.cumsum(np.linspace(f0,f1,N))/FS)
CODEBOOK=np.array([make_chirp(i) for i in range(4)])
def events(x):
    """Acoustic heuristic, no transcript. Up to ~40ms source lookahead."""
    p=np.pad(x,(320,320));times=np.arange(0,len(x),HOP)
    fs=[]
    hz=np.fft.rfftfreq(640,1/FS);w=np.hanning(640)
    for t in times:
        a=p[t:t+640];energy=np.sqrt(np.mean(a*a))
        z=(a-a.mean())*w
        ac=signal.correlate(z,z,mode='full',method='fft')[639:]
        v=float(ac[40:201].max()/(ac[0]+1e-12))
        spec=abs(np.fft.rfft(z))**2
        lo=spec[(hz>=300)&(hz<1500)].sum();hi=spec[(hz>=1500)&(hz<4200)].sum()
        fs.append((energy,v,hi/(lo+hi+1e-12)))
    er,v,high=np.array(fs).T;er/=er.max()+1e-9
    unvoiced=((v<.30)&(er>.045))|((v<.46)&(high>.70)&(er>.035))
    out=[];last=-100
    for i in range(1,len(times)-7):
        if not unvoiced[i] or i-last<9:continue
        sl=slice(i,min(i+4,len(times)))
        h=float(np.average(high[sl],weights=er[sl]+1e-5))
        prev=float(er[max(0,i-2):i].mean());now=float(er[sl].max())
        transient=(now>1.65*(prev+.015)) or unvoiced[sl].sum()<3
        label=2*int(h>.48)+int(not transient)
        t=int(times[i])
        if t+N<=len(x):out.append((t,label));last=i
    return out
def components(x,features,budget=.55,kind='coded'):
    raw,_=build(x,'f12_eq',features)
    c=raw/max(float(np.max(abs(band(raw)))),1e-9)
    k=np.zeros_like(c);ev=events(x)
    speech=band(signal.hilbert(x)) if kind=='speech' else None
    for start,label in ev:
        sl=slice(start,start+N)
        if kind=='coded':
            b=CODEBOOK[label]
        elif kind=='speech':
            b=speech[sl]/max(float(np.max(abs(speech[sl]))),1e-9)*TAPER
        else:raise ValueError(kind)
        c[sl]*=(1-budget*TAPER)
        k[sl]+=budget*b
    return c,k,ev
def render(x,mode,features):
    c,k,_=components(x,features,BUDGETS[mode])
    return c+k,[]
# Match real SSB input using analytic templates. Include causal RX filtering.
BANK=[]
for b in CODEBOOK:
    for off in OFFSETS:
        z=b*np.exp(2j*np.pi*off*T)
        a=np.pad(z,(320,320))
        f=signal.sosfilt(RX_FILTER,band(band(a)))[320:320+N]
        BANK.append(f/np.sqrt(np.sum(abs(f)**2)))
BANK=np.array(BANK)
def evidence(z):
    if len(z)<N:return np.empty((0,4)),np.empty(0)
    p=np.r_[0.,np.cumsum(abs(z)**2)]
    den=np.sqrt(np.maximum(p[N:]-p[:-N],1e-12))
    a=np.stack([abs(signal.fftconvolve(z,b[::-1].conj(),mode='valid')) for b in BANK],axis=-1)
    a=a.reshape(len(a),4,len(OFFSETS)).max(axis=-1)
    return a/den[:,None]*np.sqrt(2.),a.max(axis=1)
def batch_evidence(audio):
    return evidence(signal.sosfilt(RX_FILTER,np.asarray(audio,float)))
def candidates(audio):
    sc,amp=batch_evidence(audio)
    if not len(amp):return []
    # Rank with coherent amplitude instead of normalized score alone,
    # avoiding pseudo-high confidence on almost-silent windows.
    # Batch nonmax suppression here, *not* a streaming latency claim.
    inds=signal.find_peaks(amp,distance=round(.075*FS))[0]
    return [dict(start=int(i),label=int(np.argmax(sc[i])),score=float(sc[i].max()),
                 evidence=sc[i].tolist(),amplitude=float(amp[i])) for i in inds]
def detect(cand,thr):
    return [q for q in cand if q['score']>=thr]
def match(ev,ds,tolerance=round(.014*FS)):
    used=set();ok=0
    for d in sorted(ds,key=lambda v:v['score'],reverse=True):
        near=[(abs(t-d['start']),i) for i,(t,label) in enumerate(ev)
              if i not in used and label==d['label'] and abs(t-d['start'])<=tolerance]
        if near:
            used.add(min(near)[1]);ok+=1
    return dict(sent=len(ev),accepted=len(ds),correct=ok)
