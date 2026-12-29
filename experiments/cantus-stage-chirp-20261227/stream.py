#!/usr/bin/env python3
"""Bounded-memory real-time feasibility path for Cantus.

20 ms microphone frames, history-only LPC, continuous oscillator phase.
10 ms receiver hops, centered spectral window with fixed 40 ms model
lookahead, one-pass weighted overlap-add synthesis (no Griffin-Lim).
Prototype for latency and load measurements, not an optimized speech model.
"""
import argparse
import json
import time
from collections import deque
from pathlib import Path
import numpy as np
from scipy import signal, linalg
from scipy.io import wavfile
from ab import ROOT, FS, HOP, BAND, WEIGHTS, CHIRP_CENTERS, rms, read_wav, save_wav, metrics

# 31-tap causal anti-aliasing FIR, 15 sample/0.94 ms group delay.
AA=signal.firwin(31,3500,fs=FS)
LP=signal.butter(6,(BAND[1]-BAND[0])/2,fs=FS,output="sos")

class Encoder:
    def __init__(self,mode="f12_80"):
        self.mode=mode
        self.zi=np.zeros(len(AA)-1)
        self.hist=np.zeros(240)
        self.freq=np.array([550.,1500.,2450.])
        self.phase=np.zeros(3)
        self.env=0.
        self.peak=.001
        self.clock=0

    def push(self,x):
        if len(x)!=HOP: raise ValueError("encoder requires 20 ms frames")
        a,self.zi=signal.lfilter(AA,[1.],x,zi=self.zi)
        self.hist=np.r_[self.hist[len(x)//2:],a[::2]]
        z=self.hist-self.hist.mean()
        e=rms(z)
        self.peak=max(e,self.peak*.995,.002)
        active=e>max(.001,self.peak*.035)
        amp=(e/self.peak)**.55 if active else 0.
        if self.mode=="f2_const": amp=float(active)
        pre=signal.lfilter([1,-.95],[1],z)*np.hamming(len(z))
        ac=signal.correlate(pre,pre,mode="full",method="fft")[239:252]
        nxt=self.freq.copy()
        try:
            coef=linalg.solve_toeplitz(ac[:12]+np.r_[max(ac[0]*1e-5,1e-10),np.zeros(11)],-ac[1:13])
            roots=np.roots(np.r_[1,coef]); roots=roots[np.imag(roots)>0]
            f=np.angle(roots)*8000/(2*np.pi)
            b=-8000/np.pi*np.log(np.maximum(abs(roots),1e-12))
            peaks=np.sort(f[(f>200)&(f<3650)&(b>0)&(b<850)])
            if len(peaks)>=3 and 230<peaks[0]<1200 and 650<peaks[1]<2650 and 1600<peaks[2]<3650:
                nxt=.25*self.freq+.75*peaks[:3]
        except (ValueError,linalg.LinAlgError): pass
        nxt=np.clip(nxt,[330,700,1650],[1100,2520,2630])
        f=np.linspace(self.freq,nxt,HOP,endpoint=True).T
        env=np.linspace(self.env,amp,HOP,endpoint=True)
        self.env=amp; self.freq=nxt
        if self.mode=="f12_mux":
            p=np.arange(HOP)/HOP
            w=np.clip((abs(p-.5)-.17)/.12,0,1)
            w=.5-.5*np.cos(np.pi*w)
            f[1]=w*f[0]+(1-w)*f[1]
            weights=(0,1,0)
        elif self.mode=="f2_chirp":
            spec=abs(np.fft.rfft(z*np.hanning(len(z)),512))**2
            centroid=np.sum(np.fft.rfftfreq(512,1/8000)*spec)/(spec.sum()+1e-12)
            raw=signal.correlate(z,z,mode="full",method="fft")[239:]
            voiced=np.max(raw[24:116]/(raw[0]+1e-12))>.42
            if active and not voiced and centroid>1400:
                c=int(np.clip(np.floor((centroid-1400)/650),0,3))
                f[1]=CHIRP_CENTERS[c]+np.linspace(-95,95,HOP)
            weights=(0,1,0)
        else:
            weights=WEIGHTS[self.mode]
        phase=self.phase[:,None]+2*np.pi*np.cumsum(f,axis=1)/FS
        self.phase=phase[:,-1]%(2*np.pi)
        out=env*sum(np.sqrt(w)*np.exp(1j*phase[i]) for i,w in enumerate(weights) if w)
        self.clock+=len(x)
        return out

class TxFilter:
    """Streaming, causal analytic sideband filter (instead of filtfilt)."""
    def __init__(self):
        self.state=np.zeros((LP.shape[0],2),dtype=complex)
        self.n=0
    def push(self,z):
        rot=np.exp(-2j*np.pi*np.mean(BAND)*(self.n+np.arange(len(z)))/FS)
        y,self.state=signal.sosfilt(LP,z*rot,zi=self.state)
        self.n+=len(z)
        return y*rot.conj()

class Rx:
    """Fixed lookahead MLP inference, continuous excitation WOLA.

    A stationary 140 Hz pulse-like excitation plus seeded white noise
    supplies phase. This is a low-compute placeholder for a proper
    streaming neural vocoder. No future text, speech, or whole-utterance
    iterative phase reconstruction.
    """
    def __init__(self,model,mode,seed=41):
        import torch
        from recover import NFFT,HOP as RHOP,RADIUS,BINS,SCALE,VARIANTS
        self.torch=torch; self.model=model
        self.nfft=NFFT; self.hop=RHOP; self.radius=RADIUS; self.bins=BINS; self.scale=SCALE
        self.win=signal.windows.hann(NFFT,sym=False)
        self.win_sum=self.win.sum()
        self.xbuf=np.zeros(NFFT-RHOP)
        self.features=deque(maxlen=2*RADIUS+1)
        self.frames=0
        self.tag=np.eye(len(VARIANTS),dtype=np.float32)[VARIANTS.index(mode)]
        self.ola=np.zeros(NFFT); self.den=np.zeros(NFFT)
        self.out_frame=0
        self.rng=np.random.default_rng(seed)
        self.exbuf=np.zeros(NFFT-RHOP)
        self.rms2=.16**2

    def push(self,x):
        if len(x)!=self.hop: raise ValueError("decoder expects 10 ms hops")
        # Slow causal receive AGC, with modest range limiting.
        p=float(np.mean(x*x))
        self.rms2=.98*self.rms2+.02*p
        x=x*min(5.,.16/np.sqrt(self.rms2+1e-10))
        self.xbuf=np.r_[self.xbuf,x][-self.nfft:]
        z=np.fft.rfft(self.xbuf*self.win)/self.win_sum
        a=np.log1p(self.scale*abs(z[self.bins])).astype(np.float32)
        if not self.features:
            for _ in range(self.radius): self.features.append(a)
        self.features.append(a)
        self.frames+=1
        if len(self.features)<self.features.maxlen: return None
        vec=np.r_[np.concatenate(self.features),self.tag].astype(np.float32)
        with self.torch.inference_mode():
            pred=self.model(self.torch.from_numpy(vec[None,:])).numpy()[0]
        mag=np.expm1(np.clip(pred,0,9))/self.scale
        # Streaming synthesis excitation: underlying continuous noise +
        # a periodic harmonic source; only phase guides predicted magnitude.
        t=self.out_frame*self.hop+np.arange(self.hop)
        excitation=.65*np.sin(2*np.pi*140*t/FS)+.35*signal.sawtooth(2*np.pi*140*t/FS)+.55*self.rng.standard_normal(self.hop)
        self.exbuf=np.r_[self.exbuf,excitation][-self.nfft:]
        ph=np.fft.rfft(self.exbuf*self.win)
        spec=mag*ph/(abs(ph)+1e-10)
        frame=np.fft.irfft(spec,self.nfft)*self.win_sum
        self.ola+=frame*self.win
        self.den+=self.win**2
        out=self.ola[:self.hop]/np.maximum(self.den[:self.hop],.05)
        self.ola=np.r_[self.ola[self.hop:],np.zeros(self.hop)]
        self.den=np.r_[self.den[self.hop:],np.zeros(self.hop)]
        self.out_frame+=1
        return out

def stats(times,frame_ms):
    t=np.asarray(times)*1000
    return dict(frames=len(t),mean_ms=float(t.mean()),p95_ms=float(np.percentile(t,95)),max_ms=float(t.max()),
                processing_rtf=float(t.mean()/frame_ms),deadline_ms=frame_ms,late_frames=int(sum(t>frame_ms)))

def encoder_benchmark(x,mode):
    enc=Encoder(mode); filt=TxFilter(); frames=[]; pre=[]; times=[]
    x=np.pad(x,(0,(-len(x))%HOP))
    for i in range(0,len(x),HOP):
        start=time.perf_counter()
        z=enc.push(x[i:i+HOP]); pre.append(z)
        frames.append(filt.push(z))
        times.append(time.perf_counter()-start)
    return np.concatenate(frames),np.concatenate(pre),stats(times,20.)

def decoder_benchmark(x,model,mode):
    d=Rx(model,mode)
    hop=d.hop
    x=np.pad(x,(0,(-len(x))%hop))
    # Account explicitly for future feature context and OLA history.
    frames=[]; times=[]
    for i in range(0,len(x),hop):
        start=time.perf_counter()
        r=d.push(x[i:i+hop])
        times.append(time.perf_counter()-start)
        if r is not None: frames.append(r)
    # Drain using zero input (bounded and explicit); excludes drain from
    # real-time frame statistics and removes initial WOLA history.
    for _ in range(d.radius+int(np.ceil(d.nfft/hop))):
        r=d.push(np.zeros(hop))
        if r is not None: frames.append(r)
    y=np.concatenate(frames)
    # Each initial frame begins NFFT-hop samples before first input hop.
    y=y[d.nfft-hop:d.nfft-hop+len(x)]
    return y,stats(times,10.)

def main():
    import torch
    from recover import make_model,VARIANTS,VERSION
    p=argparse.ArgumentParser()
    p.add_argument("--raw",type=Path,default=ROOT/"demo/cantus/v0")
    p.add_argument("--checkpoint",type=Path,default=ROOT/"demo/cantus/v0-neural/decoder.pt")
    p.add_argument("--out",type=Path,default=ROOT/"demo/cantus/v0-stream")
    p.add_argument("--threads",type=int,default=1)
    p.add_argument("--causal-loopback",action="store_true",help="feed causal clean transmitter to streaming decoder, no whole-utterance normalization")
    args=p.parse_args()
    torch.set_num_threads(args.threads)
    model=make_model()
    ck=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    assert ck["version"]==VERSION and ck["variants"]==VARIANTS
    model.load_state_dict(ck["state"]); model.eval()
    args.out.mkdir(parents=True,exist_ok=True); (args.out/"wav").mkdir(exist_ok=True)
    raw=json.loads((args.raw/"items.json").read_text())
    # All eight variants, held-out utterances, clean raw SSB receiver audio.
    # The model was trained on offline waveform generation; testing the
    # causal encoder would require retraining (separate domain shift).
    rows=[]; report=[]
    for r in raw:
        if r["mode"] not in VARIANTS or r["condition"]!="clean": continue
        mode=r["mode"]; clip=r["clip"]
        x=read_wav(ROOT/"demo/open_speech/vctk/wav"/(clip+".wav"))
        tx,pre,encstat=encoder_benchmark(x,mode)
        if r["condition"]=="clean":
            save_wav(args.out/"wav"/(clip+"__"+mode+"__causal_tx.wav"),tx)
        sr,a=wavfile.read(r["wav"])
        assert sr==FS
        rx=(tx.real*.35) if args.causal_loopback else (a.astype(float)/32768.)
        y,decstat=decoder_benchmark(rx,model,mode)
        dest=args.out/"wav"/(r["id"]+"__stream.wav")
        gain=save_wav(dest,y)
        row=dict(r,id=r["id"]+"__stream",wav=str(dest.resolve()),playback_gain=gain,decoder="fixed_lookahead_mlp_wola",causal_loopback=args.causal_loopback)
        if args.causal_loopback:
            row.update(prefilter=metrics(pre),tx=metrics(tx),fraction_power_retained=float(np.mean(abs(tx)**2)/np.mean(abs(pre)**2)),tx_mean_iq_power=float(np.mean(abs(tx)**2)),airtime_s=len(tx)/FS,chirps=None,raw_side_bits=0)
        rows.append(row)
        report.append(dict(clip=clip,mode=mode,encode=encstat,decode=decstat,
                           tx_metrics=metrics(tx),encoder_input_frame_ms=20.,
                           encoder_aa_filter_group_delay_ms=15/FS*1000,
                           receiver_model_lookahead_ms=40.,receiver_window_ms=32.,
                           receiver_first_output_max_ms=80.,
                           rx_input=("causal TX clean loopback, fixed gain" if args.causal_loopback else "offline v0 receive audio (not causal TX)")))
    (args.out/"items.json").write_text(json.dumps(rows,indent=2))
    (args.out/"timing.json").write_text(json.dumps(report,indent=2))
    from ab import build_html
    build_html(args.out,rows)
    print("stream timing cases",len(report))
    print("average frame mean ms",np.mean([r["encode"]["mean_ms"] for r in report]),np.mean([r["decode"]["mean_ms"] for r in report]))
    print("maximum frame p95 ms",max(r["encode"]["p95_ms"] for r in report),max(r["decode"]["p95_ms"] for r in report))
    print("late frames",sum(r["encode"]["late_frames"] for r in report),sum(r["decode"]["late_frames"] for r in report))
if __name__=="__main__":
    main()
