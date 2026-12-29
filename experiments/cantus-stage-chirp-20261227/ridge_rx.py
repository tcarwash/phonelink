"""Phase-preserving spectral noise reduction for Cantus raw audio.

No source, transcript, carrier path, channel SNR or oracle timing at RX.
32 ms WOLA analysis + 8 ms hop. This batch implementation uses centered
frames (requires 16 ms future samples); streaming integration remains future.
"""
import numpy as np
from scipy import signal,ndimage
from ab import FS,BAND

NFFT=512
HOP=128

def denoise(audio):
    x=np.asarray(audio,dtype=np.float64)
    if x.ndim!=1 or len(x)==0 or not np.isfinite(x).all():
        raise ValueError("Expected finite nonempty mono audio")
    if len(x)<NFFT:x=np.pad(x,(0,NFFT-len(x)))
    f,t,z=signal.stft(x,fs=FS,window="hann",nperseg=NFFT,noverlap=NFFT-HOP,
                      nfft=NFFT,boundary="zeros",padded=True)
    valid=(f>=BAND[0])&(f<=BAND[1])
    power=abs(z)**2
    # Median floor of the in-band bins assuming few occupied ridges.
    # Do not supply the simulated channel parameters to this receiver.
    noise=np.maximum(np.median(power[valid],axis=0)/np.log(2),1e-12)
    ratio=power/noise[None,:]
    gain=np.clip((ratio-1.25)/3.25,.075,1.)
    # Retain neighboring bins of the speech-driven frequency trajectories.
    gain=ndimage.maximum_filter1d(gain,size=3,axis=0)
    # Fast attack, short causal release; avoid hard on/off clicks.
    for i in range(1,gain.shape[1]):
        gain[:,i]=np.maximum(gain[:,i],.52*gain[:,i-1])
    gain[~valid]=0.
    _,y=signal.istft(z*gain,fs=FS,window="hann",nperseg=NFFT,
                     noverlap=NFFT-HOP,nfft=NFFT,input_onesided=True,boundary=True)
    return y[:len(audio)]
