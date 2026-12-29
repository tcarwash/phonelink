"""Experimental transmitter-only intelligibility variants.

No transcript, post-channel processing, learned recognizer, or noise estimate.
All final RF waveforms receive the same bandpass and peak/mean reference.
Current extract and centered envelope windows are offline; streaming needs
bounded lookahead and a causal level reference.
"""
import numpy as np
from scipy import signal, ndimage
from ab import FS,HOP,band,interp,osc,build

TX_MODES={
    "f12_level":"Two carriers: F1/F2 syllable leveling",
    "f12_pitch":"Two carriers: leveled + pitch AM",
    "f12_hybrid":"Two carriers: voiced texture + consonant emphasis",
    "ssb_level":"SSB: speech compression (TX control)",
}

def local_rms(x,ms=20):
    return np.sqrt(np.maximum(ndimage.uniform_filter1d(np.abs(x)**2,max(1,round(FS*ms/1000)),mode="nearest"),0.)+1e-12)

def pitch_track(x,t):
    # Normalized 30 ms autocorrelation in a plausible speaking pitch range.
    # Prefer the first credible lag to avoid octave-down errors.
    half=round(FS*.015)
    xp=np.pad(x,(half,half))
    p=[];g=[]
    for i in t:
        fr=xp[i:i+2*half].copy()
        fr-=np.mean(fr)
        if np.mean(fr**2)<1e-9:
            p.append(150.);g.append(0.);continue
        ac=signal.correlate(fr,fr,mode="full",method="fft")[len(fr)-1:]
        # Correct lag-dependent energy using sums of squares.
        lo,hi=round(FS/350),round(FS/80)
        lag=np.arange(lo,hi+1)
        q=np.r_[0,np.cumsum(fr**2)]
        cor=ac[lag]/np.sqrt((q[len(fr)-lag]+1e-12)*(q[-1]-q[lag]+1e-12))
        peaks,_=signal.find_peaks(cor)
        if not len(peaks):p.append(150.);g.append(0.);continue
        best=cor[peaks].max()
        ix=peaks[np.flatnonzero(cor[peaks]>=max(.45,best*.88))[0]] if best>=.45 else peaks[np.argmax(cor[peaks])]
        p.append(FS/lag[ix]);g.append(float(np.clip((cor[ix]-.47)/.30,0,1)))
    return ndimage.median_filter(np.array(p),size=3,mode="nearest"),np.asarray(g)

def render(x,mode,features):
    t,f,e,active,fric,cls=features;n=len(x)
    if mode=="ssb_level":
        z=band(signal.hilbert(x))
        env=local_rms(z,14)
        ref=max(env.max(),1e-6)
        # 4:1 envelope compression, bounded boost and noise gate. A smooth
        # peak limiter reduces the crest factor; outer bandpass limits splatter.
        gain=np.minimum(12.,(ref/np.maximum(env,ref*.022))**.75)
        z=z*gain
        lim=max(np.max(np.abs(z))*.48,1e-7)
        z=lim*np.tanh(np.abs(z)/lim)*np.exp(1j*np.angle(z))
        return z,[]
    if mode not in TX_MODES:raise ValueError(mode)
    env=interp(t,e**.42,n)  # original e is already compressed; retain silence
    e1=interp(t,f[:,0],n);e2=interp(t,f[:,1],n)
    base=env*(osc(e1)+osc(e2))/np.sqrt(2)
    if mode=="f12_level":return base,[]
    p,g=pitch_track(x,t)
    if mode=="f12_pitch":
        # Periodic amplitude fluctuations carry an explicit glottal-pitch cue,
        # at the cost of sidebands and potentially higher crest factor.
        a=interp(t,g*active,n)*.45
        a=(1+a*osc(interp(t,p,n)).real)/np.sqrt(1+.5*a*a)
        return base*a,[]
    # Modest in-band speech contribution during vowels, increased on
    # unvoiced and rapidly rising events. Residual is real speech, not data.
    # Preserve weak consonant amplitudes by matching local RMS to leveled
    # carrier envelope; bound gain relative to reference to avoid silence boost.
    source=band(signal.hilbert(x))
    srms=local_rms(source,20);floor=max(srms.max()*.025,1e-7)
    residual=source/np.maximum(srms,floor)*env
    attack=np.maximum(0.,np.diff(e,prepend=0))
    cue=np.maximum(fric.astype(float),np.maximum(1-g,np.clip(attack*4,0,1))*.7)*active
    cue=ndimage.maximum_filter1d(cue,size=3,mode="nearest")
    fraction=.15+.55*interp(t,cue,n)
    return np.sqrt(1-fraction)*base+np.sqrt(fraction)*residual,[]

