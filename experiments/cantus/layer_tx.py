"""Hierarchical raw Cantus: intact equal F1/F2 + lower-power speech texture.

All variants are transmitter-only. Component ratios are nominal RMS power
fractions before mixing; coherent cross terms prevent an exact power sum.
Whole-clip peak/RMS normalization and centered window controls are
offline prototypes; use causal envelope/peak control for future streaming.
"""
import numpy as np
from scipy import signal,ndimage
from ab import FS,band,build,interp,rms
from tx_design import local_rms

LAYER_MODES={
    "f12_layer10":"Equal F1/F2 + 10% speech texture",
    "f12_layer25":"Equal F1/F2 + 25% speech texture",
    "f12_layer_peak":"Equal F1/F2 + headroom-budgeted speech texture",
}

def components(x,mode,features):
    if mode not in LAYER_MODES:raise ValueError(mode)
    t,f,e,active,fric,cls=features
    raw,_=build(x,"f12_eq",features)
    peak=max(np.max(np.abs(band(raw))),1e-12)
    core=raw/peak
    C=band(core)
    # Match texture to the ORIGINAL speech envelope, not the leveled variant.
    # An intact base is important for graceful fallback.
    env=interp(t,e,len(x))
    speech=band(signal.hilbert(x))
    q=local_rms(speech,20)
    texture=speech*env/np.maximum(q,max(q.max()*.025,1e-6))
    if np.max(np.abs(C))<1e-8 or np.max(np.abs(texture))<1e-8:
        return core,np.zeros_like(core)
    texture*=rms(C)/rms(band(texture))
    weight={"f12_layer10":.10,"f12_layer25":.25,"f12_layer_peak":.35}[mode]
    texture*=np.sqrt(weight/(1-weight))
    if mode=="f12_layer_peak":
        # Prefer speech energy where the base has unused RF headroom.
        # Short peak hold avoids pumping texture at the carrier beat rate.
        head=ndimage.maximum_filter1d(np.abs(C),size=round(.008*FS),mode="nearest")
        gate=np.clip((1.06-head)/.65,0.,1.)
        gate=ndimage.uniform_filter1d(gate,size=round(.003*FS),mode="nearest")
        texture*=gate
        # Bound the actual post-mask PEP relative to the base alone. Solve
        # |C + g*T| <= 10^(0.5/20) for every sample, choosing the largest
        # permitted g in [0,1]. Only texture is attenuated, not the core.
        T=band(texture)
        cap=10**(.5/20)
        a=np.abs(T)**2
        b=np.real(C*np.conj(T))
        c=np.abs(C)**2-cap**2
        # Stable positive quadratic root; only meaningful where T nonzero.
        nz=a>1e-20
        if nz.any():
            lim=(-b[nz]+np.sqrt(np.maximum(0,b[nz]**2-a[nz]*c[nz])))/a[nz]
            texture*=np.clip(np.min(lim),0.,1.)
    return core,texture

def render(x,mode,features):
    c,t=components(x,mode,features)
    return c+t,[]
