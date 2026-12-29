"""Copy-test-only interference profiles with a matched total power reference."""
import numpy as np
from rfsim import apply_iq as rfsim_iq

QRM_CHANNELS=("qrm1","qrm3")
TONE_FRACTION=.70

def apply_iq(samples,fs,profile="awgn",*,snr_db=None,noise_bw_hz=None,
             signal_power=None,cfo_hz=0,clock_ppm=0,seed=0):
    if profile not in QRM_CHANNELS:
        return rfsim_iq(samples,fs,profile,snr_db=snr_db,noise_bw_hz=noise_bw_hz,
                        signal_power=signal_power,cfo_hz=cfo_hz,clock_ppm=clock_ppm,seed=seed)
    if snr_db is None:raise ValueError("QRM needs a nominal interference ratio")
    if clock_ppm or cfo_hz:raise ValueError("QRM profile does not model clock or carrier errors")
    x=np.asarray(samples);p=float(np.mean(abs(x)**2) if signal_power is None else signal_power)
    bw=fs if noise_bw_hz is None else noise_bw_hz
    # Match the *in-band total* interference reference of the AWGN control.
    # 30% of the reference power remains broadband; 70% is steady carrier QRM.
    y=rfsim_iq(x,fs,"awgn",snr_db=snr_db-10*np.log10(1-TONE_FRACTION),
                noise_bw_hz=bw,signal_power=p,seed=seed)
    rng=np.random.default_rng(np.random.SeedSequence([int(seed),0x51524d]))
    n=1 if profile=="qrm1" else 3
    freqs=[]
    # Avoid filter edges; randomize frequencies between trials without knowing
    # the desired modulation, call, carrier trajectories or answer.
    for _ in range(1000):
        f=float(rng.uniform(450,2550))
        if all(abs(f-g)>=180 for g in freqs):freqs.append(f)
        if len(freqs)==n:break
    if len(freqs)!=n:raise RuntimeError("Could not place independent QRM carriers")
    t=np.arange(len(x))/fs
    amp=np.sqrt(p*10**(-snr_db/10)*TONE_FRACTION/n)
    for f in freqs:y+=amp*np.exp(1j*(2*np.pi*f*t+rng.uniform(0,2*np.pi)))
    return y
