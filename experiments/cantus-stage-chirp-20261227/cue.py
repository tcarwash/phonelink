"""Optional human-readable consonant-cue encoder; no text or model."""
import numpy as np
from scipy import signal, ndimage
from ab import FS, HOP, band, build, interp, rms

def cue_waveform(x,features):
    """Equal F1/F2 plus gated upper-band residual on unvoiced events.

    Not constant envelope or strictly two carriers during cues. The residual
    is true speech audio, not a hidden transcript or data packet. Common
    spectral mask and peak/mean normalization applied outside this function.
    """
    t,f,e,active,fric,cls=features
    base,_=build(x,"f12_eq",features)
    gate=ndimage.maximum_filter1d(fric.astype(float),size=3,mode="nearest")*active
    g=interp(t,gate,len(x))
    hp=signal.butter(3,1000,fs=FS,btype="highpass",output="sos")
    residual=band(signal.hilbert(signal.sosfilt(hp,x)))
    # Match residual local RMS to the existing compressed envelope. Bound
    # gain to prevent near-silent frames becoming large impulses.
    q=np.array([rms(residual[max(0,i-HOP//2):min(len(x),i+HOP//2)]) for i in t])
    norm=np.minimum(10.,e/np.maximum(.015,q)*.8)
    cue=residual*interp(t,norm,len(x))
    blend=.55*g
    z=np.sqrt(1-blend)*base+np.sqrt(blend)*cue
    return z,float(np.mean(gate[active])) if active.any() else 0.

