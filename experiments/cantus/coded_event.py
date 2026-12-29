"""Event-selective coded texture and causal SSB-audio matcher.

Code bursts are stronger in high-headroom intervals and sent only on
coarse onset/unvoiced events. Original F1/F2 core is preserved. The
0.5 dB global PEP constraint is still offline; this is not yet a live TX.
Receiver uses real input with finite history, fixed templates and a
small CFO search bank, not adaptive interference cancellation.
"""
import numpy as np
from scipy import signal,ndimage
from ab import FS,band,rms
from layer_tx import components as layer_components
from coded_texture import (N,SLOT,OFFSET,LOOK,DEAD,CODEBOOK,RX_FILTER,
                            acoustic_events,components as continuous_components)
EVENT_MODE="f12_code_event"
CODE_MODES={
    EVENT_MODE:"Equal F1/F2 + event-coded texture (0.5 dB base budget)",
    "f12_code_peak":"Equal F1/F2 + continuous coded texture (0.5 dB budget)",
    "f12_code15":"Equal F1/F2 + 15% continuous coded texture",
}
G=round(.020*FS);CAP=10**(.5/20)
def limit(C,T,cap=CAP):
    a=abs(T)**2;b=np.real(C*np.conj(T));c=abs(C)**2-cap**2;nz=a>1e-20
    if not nz.any():return 1.
    lim=(-b[nz]+np.sqrt(np.maximum(0,b[nz]**2-a[nz]*c[nz])))/a[nz]
    return float(np.clip(np.min(lim),0.,1.))
def components(x,mode,features):
    if mode!=EVENT_MODE:return continuous_components(x,mode,features)
    core,natural=layer_components(x,"f12_layer_peak",features)
    C=band(core);T=band(natural)
    code=np.zeros(len(x),complex);events=[];prevlabel=-1;previous=-2*SLOT
    prior=C+T
    for start,label,amp in acoustic_events(x,features):
        if label==0:continue
        if label==prevlabel and start-previous<=SLOT:continue
        # A burst has its own local amplitude budget. Use the same 0.5 dB
        # RF peak budget for the composite; don't scale the core.
        z=CODEBOOK[label].copy()
        z*=.85/max(abs(z))  # bounded peak across code shapes
        l=max(0,start-G);r=min(len(x),start+N+G)
        raw=np.zeros(r-l,complex);raw[start-l:start-l+N]=z
        k=band(raw)
        gain=limit(prior[l:r],k)
        if gain<.015:continue
        code[start:start+N]+=z*gain;prior[l:r]+=k*gain
        events.append((start,label,float(amp*gain)));previous=start;prevlabel=label
    # Correct small overlap/filter-boundary errors exactly after full mask.
    K=band(code);gain=limit(C+T,K)
    code*=gain
    return core,natural,code,events

def render(x,mode,features):
    c,t,k,e=components(x,mode,features);return c+t+k,[]

# Template bank CFO hypothesis included in the decoder; not a hidden channel
# parameter. Real-input correlation with an analytic template gives complex
# quadrature evidence without noncausal Hilbert-transform preprocessing.
OFFSETS=(-15.,0.,15.)
t=np.arange(N)/FS
bank=np.stack([signal.sosfilt(RX_FILTER,band(band(z*np.exp(2j*np.pi*f*t)))) for z in CODEBOOK for f in OFFSETS])
bank/=np.sqrt(np.sum(abs(bank)**2,axis=1,keepdims=True))

def evidence(z,real=True):
    if len(z)<N:return np.empty((0,len(CODEBOOK)))
    p=np.r_[0.,np.cumsum(abs(z)**2)];den=np.sqrt(np.maximum(p[N:]-p[:-N],1e-12))
    a=np.stack([abs(signal.fftconvolve(z,q[::-1].conj(),mode="valid")) for q in bank],axis=-1)
    a=a.reshape(len(a),len(CODEBOOK),len(OFFSETS)).max(axis=-1)
    return a/den[:,None]*(np.sqrt(2.) if real else 1.)

def batch_evidence(y):
    y=np.asarray(y);return evidence(signal.sosfilt(RX_FILTER,y),np.isrealobj(y))

class CueRx:
    """10 ms blocks or arbitrary chunks, same evidence as batch causal FIR.
    Emits only after full symbol and 6 ms peak-decision lookahead."""
    def __init__(self,threshold):
        self.threshold=threshold
        self.zi=np.zeros((len(RX_FILTER),2))
        self.history=np.zeros(0)
        self.pending=np.empty((0,len(CODEBOOK)))
        self.pending_start=0;self.cursor=LOOK;self.last=-DEAD
    def push(self,x):
        x=np.asarray(x,dtype=float)
        if x.ndim!=1 or not len(x):raise ValueError("real SSB audio chunk required")
        z,self.zi=signal.sosfilt(RX_FILTER,x,zi=self.zi)
        both=np.r_[self.history,z]
        a=evidence(both)
        self.history=both[-(N-1):]
        self.pending=np.concatenate((self.pending,a))
        peak=self.pending.max(axis=1) if len(self.pending) else np.empty(0)
        end=self.pending_start+max(0,len(peak)-LOOK)
        out=[]
        for i in range(self.cursor,end):
            j=i-self.pending_start;v=peak[j]
            if j<LOOK or v<self.threshold or i-self.last<DEAD:continue
            if v<np.max(peak[j-LOOK:j+LOOK+1]):continue
            k=int(np.argmax(self.pending[j]))
            out.append(dict(start=i,available_at=i+N+LOOK,label=k,score=float(v),evidence=self.pending[j].tolist()))
            self.last=i
        self.cursor=max(self.cursor,end)
        trim=max(0,self.cursor-LOOK-self.pending_start)
        self.pending=self.pending[trim:];self.pending_start+=trim
        return out

def neural_cue_frames(events,n,hop=160,delay=round(.080*FS)):
    """Delayed causal decoder side input: 4 soft matched scores, validity flag.
    Missing/late events are all-zero (erasures, not a guessed cue label).
    Associate a candidate with its TX block, never expose it before its actual
    reception time. This does not use oracle event positions.
    """
    frames=np.arange(0,n,hop);out=np.zeros((len(frames),5),np.float32)
    for d in events:
        start=d["start"]-OFFSET
        sel=(frames>=start)&(frames<start+SLOT)&(frames+delay>=d["available_at"])
        if np.any(sel):
            out[sel,:4]=d["evidence"];out[sel,4]=1.
    return out
