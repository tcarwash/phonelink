"""Dual-purpose coded speech texture prototype.

A public four-word, spectrally shaped pseudo-noise codebook represents
coarse acoustic cues. A cue is derived from an 80 ms speech block, sent in
its 64 ms center; TX would buffer that block (80 ms) in a live modem.
No phoneme transcript/recognizer or oracle receiver event timing.
The conventional listener hears the original equal-power F1/F2 plus
low-power speech residual and shaped texture bursts. The machine receives
soft correlation scores, not hard decoded words. Encoder peak budgeting
and block classification remain offline prototypes.
"""
import numpy as np
from scipy import signal,ndimage
from ab import FS,band,rms,interp
from layer_tx import components as layer_components
from tx_design import pitch_track

CUE_CLASSES=("voiced/sonorant","transient/onset","unvoiced low","unvoiced high")
SLOT=round(.080*FS)
N=round(.064*FS)
OFFSET=(SLOT-N)//2
LOOK=round(.006*FS)
DEAD=round(.047*FS)
MODES={
    "f12_code_peak":"F1/F2 + coded texture (0.5 dB base budget)",
    "f12_code_2db":"F1/F2 + coded texture (2 dB base budget)",
    "f12_code15":"F1/F2 + 15% coded texture (unbudgeted)",
}
# Code phase is fixed and public. Spectral weighting and attack behavior
# provide acoustic counterparts to the coarse speech attributes.
rng=np.random.default_rng(670401)
freq=np.fft.fftfreq(N,1/FS)
win=signal.windows.tukey(N,.25)
spec_shapes=[(1300,480),(1900,550),(1500,390),(2260,330)]
codes=[]
for j,(center,width) in enumerate(spec_shapes):
    spread=np.exp(-.5*((freq-center)/width)**2)*((freq>=950)&(freq<=2600))
    spectrum=spread*np.exp(2j*np.pi*rng.random(N))
    z=np.fft.ifft(spectrum)*win
    if j==1:z*=np.exp(-1.5*np.arange(N)/N)  # onset-style burst decay
    codes.append(z/rms(z))
CODEBOOK=np.array(codes)
# Machine-only fixed passband. No adaptive cancellation, no simulator tone list.
RX_FILTER=signal.butter(4,(950,2650),fs=FS,btype="bandpass",output="sos")
def rx_filter(z):
    return signal.sosfilt(RX_FILTER,z)
# Matching template includes expected synthesis and receiver band filtering.
TEMPLATES=np.array([rx_filter(band(band(z))) for z in CODEBOOK])
TEMPLATES/=np.sqrt(np.sum(abs(TEMPLATES)**2,axis=1,keepdims=True))

def acoustic_events(x,features):
    t,f,e,active,fric,cls=features
    p,v=pitch_track(x,t)
    # Use the block's acoustic observations, no text, as an explicit coarse
    # side cue. A live encoder must buffer the block before transmitting.
    events=[]
    env=interp(t,e,len(x))
    for start in range(0,len(x)-SLOT+1,SLOT):
        ix=(t>=start)&(t<start+SLOT)
        if not ix.any() or np.mean(active[ix])<.25:continue
        ef=e[ix]
        prev=e[(t>=start-SLOT)&(t<start)]
        onset=float(np.max(ef,initial=0))>max(.22,1.9*float(np.mean(prev) if len(prev) else 0))
        if onset and np.mean(ef)>.10:label=1
        elif np.mean(v[ix])>.42:label=0
        else:
            fr=x[start:start+SLOT]*np.hanning(SLOT)
            ps=abs(np.fft.rfft(fr))**2;hz=np.fft.rfftfreq(SLOT,1/FS)
            centroid=float(np.sum(hz*ps)/(ps.sum()+1e-12))
            label=3 if centroid>=2150 else 2
        amp=float(np.mean(env[start:start+SLOT]))
        if amp>.04:events.append((start+OFFSET,int(label),amp))
    return events

def budget_overlay(C,tex,budget):
    # Preserve the unaltered core at the final peak reference by scaling
    # ONLY the enhancement. Gate slowly on the available base headroom;
    # exact final cap is computed offline across the clip.
    head=ndimage.maximum_filter1d(abs(C),size=round(.008*FS),mode="nearest")
    gate=np.clip((1.06-head)/.65,0.,1.)
    gate=ndimage.uniform_filter1d(gate,size=round(.003*FS),mode="nearest")
    tex=tex*gate
    T=band(tex);cap=10**(budget/20)
    a=abs(T)**2;b=np.real(C*np.conj(T));c=abs(C)**2-cap**2
    nz=a>1e-20
    gain=1.
    if nz.any():
        lim=(-b[nz]+np.sqrt(np.maximum(0,b[nz]**2-a[nz]*c[nz])))/a[nz]
        gain=float(np.clip(np.min(lim),0.,1.))
    return tex*gain,gate*gain

def components(x,mode,features):
    if mode not in MODES:raise ValueError(mode)
    core,natural=layer_components(x,"f12_layer10",features)
    C=band(core)
    events=acoustic_events(x,features)
    code=np.zeros(len(x),complex)
    for start,label,amp in events:code[start:start+N]+=amp*CODEBOOK[label]
    target=rms(C)*np.sqrt(.15/.85)
    # Allocate 60% of the nominal enhancement component power to coded
    # texture, 40% to actual speech texture. Correlation means the exact
    # coherent RF sum need not equal this nominal split.
    if events and rms(band(code))>1e-8: code*=target*np.sqrt(.60)/rms(band(code))
    else:code*=0
    if rms(band(natural))>1e-8:natural*=target*np.sqrt(.40)/rms(band(natural))
    else:natural*=0
    if mode!="f12_code15":
        _,gain=budget_overlay(C,natural+code,.5 if mode=="f12_code_peak" else 2.)
        natural*=gain;code*=gain
    return core,natural,code,events

def render(x,mode,features):
    c,n,k,events=components(x,mode,features)
    return c+n+k,[]

def traces(y):
    """Causal matched-filter evidence: index j = candidate burst start;
    available at j+N, independent of transmission timing or reference.
    Input may be raw demodulated real SSB audio or analytic IQ."""
    z=np.asarray(y)
    if np.isrealobj(z):z=signal.hilbert(z)
    z=rx_filter(z)
    if len(z)<N:return np.empty((0,len(CUE_CLASSES)))
    energy=np.r_[0.,np.cumsum(abs(z)**2)]
    energy=np.sqrt(np.maximum(energy[N:]-energy[:-N],1e-12))
    a=np.stack([abs(signal.oaconvolve(z,q[::-1].conj(),mode="valid")) for q in TEMPLATES],axis=-1)
    return a/energy[:,None]

def candidates(evidence):
    """Bounded-lookahead peak proposals. The label evidence vector is retained
    for a neural receiver. No clock or event locations are passed in."""
    if not len(evidence):return []
    peak=evidence.max(axis=1)
    # 6 ms future output lookahead; equivalent to bounded delay streaming NMS.
    # First and last windows are excluded to avoid incomplete peak decisions.
    ispeak=(peak==ndimage.maximum_filter1d(peak,size=2*LOOK+1,mode="constant"))
    idx=np.flatnonzero(ispeak & (peak>.035))
    return [(int(i),int(np.argmax(evidence[i])),float(peak[i]),evidence[i].tolist())
            for i in idx if LOOK<=i<len(peak)-LOOK]

def detect_from_candidates(rows,threshold):
    out=[];last=-DEAD
    for i,k,score,soft in rows:
        if score>=threshold and i-last>=DEAD:
            out.append(dict(start=i,available_at=i+N+LOOK,label=k,score=score,evidence=soft))
            last=i
    return out

def detect(y,threshold):
    return detect_from_candidates(candidates(traces(y)),threshold)
