"""Causal coherent carrier cancellation, no simulator parameters or transcript.

Each 80 ms block uses the preceding 640 ms only. Intentionally does not
attempt to cancel keyed or abruptly changing tones or distinguish a long
stationary desired carrier from QRM. Do not apply to CW indiscriminately.
"""
import numpy as np
from scipy.signal import find_peaks
from ab import FS,BAND

BLOCK=1280
HISTORY=10240
NFFT=65536

def estimate(history):
    n=len(history)
    win=np.hanning(n);freqs=np.fft.rfftfreq(NFFT,1/FS)
    mag=abs(np.fft.rfft(history*win,n=NFFT))
    df=FS/NFFT;lo=int(np.ceil(BAND[0]/df));hi=int(BAND[1]/df)+1
    peaks,_=find_peaks(mag[lo:hi],distance=int(30/df))
    peaks=sorted((lo+i for i in peaks),key=lambda i:mag[i],reverse=True)[:16]
    t=np.arange(-n,0)/FS
    out=[]
    for i in peaks:
        l=max(lo,i-int(50/df));r=min(hi,i+int(50/df))
        gap=int(5/df)
        floor=np.median(np.r_[mag[l:max(l,i-gap)],mag[min(r,i+gap):r]])
        if mag[i]<12*max(floor,1e-12):continue
        # Log-parabolic frequency interpolation, then coherent phase check
        # on four contiguous subwindows. Exact phase consistency rejects
        # temporary vowel peaks and most noise maxima.
        a,b,c=np.log(np.maximum(mag[i-1:i+2],1e-20))
        d=a-2*b+c
        f=(i+np.clip(.5*(a-c)/d if abs(d)>1e-12 else 0.,-.5,.5))*df
        if any(abs(f-g)<30 for g,_ in out):continue
        rot=np.exp(-2j*np.pi*f*t)
        pieces=np.array([2*np.mean(v) for v in np.array_split(history*rot,4)])
        mean=np.mean(pieces)
        if min(abs(pieces))<.50*abs(mean) or max(abs(pieces))>1.65*abs(mean):continue
        if abs(mean)<.94*np.mean(abs(pieces)) or np.max(abs(pieces-mean))>.55*abs(mean):continue
        amp=2*np.sum(win*history*rot)/win.sum()
        if abs(amp)<.018*np.sqrt(np.mean(history**2)+1e-20):continue
        out.append((f,amp))
        if len(out)>=4:break
    return out

class CarrierCancel:
    def __init__(self):
        self.buffer=np.empty(0);self.last=[]
        self.detected=[]
    def push(self,x):
        x=np.asarray(x,dtype=float);n=len(x)
        if n>BLOCK:raise ValueError("feed blocks <= 80 ms")
        tones=estimate(self.buffer) if len(self.buffer)==HISTORY else []
        t=np.arange(n)/FS
        pred=sum((amp*np.exp(2j*np.pi*f*t)).real for f,amp in tones) if tones else np.zeros(n)
        prev=sum((amp*np.exp(2j*np.pi*f*t)).real for f,amp in self.last) if self.last else np.zeros(n)
        # Crossfade only the estimated cancellation waveform.
        ramp=np.minimum(1.,np.arange(n)/80)
        y=x-((1-ramp)*prev+ramp*pred)
        self.last=[(f,amp*np.exp(2j*np.pi*f*n/FS)) for f,amp in tones]
        self.buffer=np.r_[self.buffer,x][-HISTORY:]
        self.detected.append([f for f,_ in tones])
        return y

def cancel(audio,trace=False):
    x=np.asarray(audio,dtype=float)
    if x.ndim!=1 or not np.isfinite(x).all() or not len(x):raise ValueError("expected finite nonempty mono")
    m=CarrierCancel()
    y=np.concatenate([m.push(x[i:i+BLOCK]) for i in range(0,len(x),BLOCK)])
    return (y,m.detected) if trace else y
