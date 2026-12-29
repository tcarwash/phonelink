#!/usr/bin/env python3
"""Cantus v0 perceptual / RF waveform benchmark. No radio or model downloads."""
import argparse
import json
from pathlib import Path
import subprocess
import html
import random
import sys

import numpy as np
from scipy import signal, ndimage, linalg
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[2]
FS = 16000
HOP = FS // 50
BAND = (300, 2700)
BW = BAND[1]-BAND[0]
LPF = signal.butter(6, BW/2, fs=FS, output="sos")
MODES = {
    "ssb": "Conventional speech (SSB reference)",
    "sing": "Existing phonelink prosody-only singing",
    "f2": "One carrier: F2 + envelope",
    "f2_const": "One carrier: F2, constant during activity",
    "f12_eq": "Two carriers: F1/F2 equal power",
    "f12_80": "Two carriers: F1/F2 20/80 power",
    "f123_eq": "Three carriers: equal power",
    "f123_70": "Three carriers: F1/F2/F3 20/70/10 power",
    "f12_mux": "One oscillator: time-multiplexed F1/F2",
    "f2_chirp": "One oscillator: F2 + frication-event chirps",
}
WEIGHTS = {
    "f2": (0, 1, 0), "f2_const": (0, 1, 0),
    "f12_eq": (.5,.5,0), "f12_80": (.2,.8,0),
    "f123_eq": (1/3,1/3,1/3), "f123_70": (.2,.7,.1),
}
# Four frication centroid classes, not phoneme identities. Even in clean
# conditions human recognition of the arbitrary chirps is unproven.
CHIRP_CENTERS = np.array([900, 1350, 1800, 2250])
CONDITIONS = (("clean",None), ("awgn",0), ("mpp",-5))

def rms(x):
    return np.sqrt(np.mean(np.abs(x)**2)+1e-20)

def band(x):
    rot = np.exp(-2j*np.pi*np.mean(BAND)*np.arange(len(x))/FS)
    return signal.sosfiltfilt(LPF, x*rot)*rot.conj()

def read_wav(p):
    sr, x = wavfile.read(p)
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(float) / max(abs(np.iinfo(x.dtype).min), np.iinfo(x.dtype).max)
    else:
        x = x.astype(float)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if sr != FS:
        from math import gcd
        g=gcd(sr,FS)
        x=signal.resample_poly(x,FS//g,sr//g)
    # Pad a short leading/trailing interval, keeping shared sample alignment.
    return np.pad(x,(HOP,HOP))

def extract(x):
    """20 ms features from a 30 ms 8 kHz LPC window; offline noncausal."""
    x8=signal.resample_poly(x,1,2)
    win=240
    half=win//2
    xp=np.pad(x8,(half,half))
    times=np.arange(0,len(x),HOP)+HOP//2
    tracks, energy, centroid, voiced = [],[],[],[]
    prior=np.array([550.,1500.,2450.])
    for t in times:
        fr=xp[t//2:t//2+win]
        if len(fr)<win: fr=np.pad(fr,(0,win-len(fr)))
        energy.append(rms(fr))
        z=fr-np.mean(fr)
        autoc=signal.correlate(z,z,mode="full",method="fft")[win-1:]
        corr=autoc[24:116]/(autoc[0]+1e-12)
        voiced.append(np.max(corr)>.42)
        spec=abs(np.fft.rfft(z*np.hanning(win),512))**2
        hz=np.fft.rfftfreq(512,1/8000)
        centroid.append(float(np.sum(hz*spec)/(np.sum(spec)+1e-12)))
        pre=signal.lfilter([1,-.95],[1],z)*np.hamming(win)
        ac=signal.correlate(pre,pre,mode="full",method="fft")[win-1:win+12]
        try:
            coef=linalg.solve_toeplitz(ac[:12]+np.r_[max(ac[0]*1e-5,1e-10),np.zeros(11)],-ac[1:13])
            roots=np.roots(np.r_[1,coef])
            roots=roots[np.imag(roots)>0]
            freqs=np.angle(roots)*8000/(2*np.pi)
            bws=-8000/np.pi*np.log(np.maximum(abs(roots),1e-12))
            peaks=np.sort(freqs[(freqs>200)&(freqs<3650)&(bws>0)&(bws<850)])
        except (ValueError, linalg.LinAlgError):
            peaks=np.array([])
        if len(peaks)>=3:
            guess=peaks[:3]
            if 230<guess[0]<1200 and 650<guess[1]<2650 and 1600<guess[2]<3650:
                prior=.25*prior+.75*guess
        tracks.append(prior.copy())
    e=np.asarray(energy)
    active=e>max(e.max()*.035,1e-6)
    formants=ndimage.median_filter(np.array(tracks),size=(3,1),mode="nearest")
    formants=np.clip(formants,[330,700,1650],[1100,2520,2630])
    # Frication candidates are unvoiced energetic frames with high spectral
    # centroid. This is an acoustic heuristic, not a phoneme recognizer.
    centroid=np.asarray(centroid)
    fric=active & (~np.asarray(voiced)) & (centroid>1400)
    cls=np.clip(np.floor((centroid-1400)/650),0,3).astype(int)
    env=np.where(active,(e/(e.max()+1e-10))**.55,0.)
    return times,formants,env,active,fric,cls

def interp(t,v,n):
    return np.interp(np.arange(n),t,v)

def osc(f):
    return np.exp(2j*np.pi*np.cumsum(f)/FS)

def chirp_freq(c,n=HOP):
    return CHIRP_CENTERS[c]+np.linspace(-95,95,n)

def build(x,mode,features):
    t, f, e, active, fric, cls=features
    n=len(x)
    if mode=="ssb":
        return signal.hilbert(x), []
    if mode=="sing":
        from phonelink import sing
        units=sing.analyze(signal.resample_poly(x,1,2))
        y=signal.resample_poly(sing.render_sung(units),2,1)
        y=np.pad(y,(0,max(0,n-len(y))))[:n]
        return signal.hilbert(y), []
    amp=interp(t,e,n)
    freqs=np.stack([interp(t,f[:,i],n) for i in range(3)])
    if mode in WEIGHTS:
        if mode=="f2_const":
            amp=interp(t,active.astype(float),n)
        z=sum(np.sqrt(w)*osc(freqs[i]) for i,w in enumerate(WEIGHTS[mode]) if w)
        return amp*z, []
    if mode=="f12_mux":
        # 20 ms cyclic excursions dwell longer near F2 (raised transition).
        # Never sum oscillators: one instantaneous frequency and phase.
        p=np.arange(n)%HOP/HOP
        w=np.clip((abs(p-.5)-.17)/.12,0,1)
        w=.5-.5*np.cos(np.pi*w)
        return amp*osc(w*freqs[0]+(1-w)*freqs[1]), []
    if mode=="f2_chirp":
        freq=freqs[1].copy()
        symbols=[]
        for i in np.flatnonzero(fric):
            start=i*HOP
            if start+HOP>n: continue
            c=int(cls[i])
            freq[start:start+HOP]=chirp_freq(c)
            symbols.append((int(start),c))
        # Frequency jumps, but oscillator phase stays continuous. Bandwidth
        # and filter memory measured explicitly.
        return amp*osc(freq), symbols
    raise ValueError(mode)

def metrics(z):
    P=abs(z)**2
    spec=abs(np.fft.fftshift(np.fft.fft(z*np.hanning(len(z)))))**2
    f=np.fft.fftshift(np.fft.fftfreq(len(z),1/FS))
    cum=np.cumsum(spec)/(np.sum(spec)+1e-20)
    lo, hi=np.interp([.005,.995],cum,f)
    return dict(papr_db=float(10*np.log10(max(P)/(np.mean(P)+1e-20))),
                obw99_hz=float(hi-lo), lo99_hz=float(lo), hi99_hz=float(hi))

def decode_chirps(y,symbols):
    # Oracle event positions only: actual class decisions from received IQ.
    # No carrier/clock acquisition, framing, FEC or event detector yet.
    templates=np.stack([osc(chirp_freq(c))*np.hanning(HOP) for c in range(4)])
    errors=bits=0
    for start,c in symbols:
        choice=int(np.argmax(abs(templates.conj()@y[start:start+HOP])))
        errors+=int(choice!=c)
        bits+=(choice^c).bit_count()
    return dict(events=len(symbols), symbol_errors=errors, bit_errors=bits,
                ber=(bits/(2*len(symbols)) if symbols else None),
                ser=(errors/len(symbols) if symbols else None))

def save_wav(p,x):
    # Common playback RMS target, with peak limiting to avoid clipping.
    # Per-file gain recorded for audit; normalization after channel preserves SNR.
    x=np.asarray(x).real
    gain=min(.16/rms(x),.95/(max(abs(x))+1e-10))
    wavfile.write(p, FS, np.asarray(np.clip(x*gain,-1,1)*32767,dtype=np.int16))
    return float(gain)

def generate(out, clips, modes, conditions, seeds):
    from rfsim import apply_iq
    if (out/"items.json").exists():
        raise FileExistsError(f"{out} already has a completed sweep; choose a new --out")
    out.mkdir(parents=True,exist_ok=True)
    (out/"wav").mkdir(exist_ok=True)
    refs=json.load(open(ROOT/"demo/vctk_refs.json"))
    rows=[]
    for name in clips:
        p=ROOT/"demo/open_speech/vctk/wav"/(name+".wav")
        x=read_wav(p)
        feats=extract(x)
        for mode in modes:
            z, symbols=build(x,mode,feats)
            rawm=metrics(z)
            tx=band(z)
            retained=float(np.mean(abs(tx)**2)/np.mean(abs(z)**2))
            tx=tx/rms(tx)
            txm=metrics(tx)
            for ch,snr in conditions:
                for seed in ([seeds[0]] if ch=="clean" else seeds):
                    rx=tx if ch=="clean" else apply_iq(tx, FS, ch, snr_db=snr, noise_bw_hz=BW, signal_power=1.,seed=seed)
                    rx=band(rx)
                    key=f"{name}__{mode}__{ch}__{snr}__s{seed}"
                    p=out/"wav"/(key+".wav")
                    gain=save_wav(p,rx)
                    sym=decode_chirps(rx,symbols) if mode=="f2_chirp" else None
                    rows.append(dict(id=key,clip=name,mode=mode,condition=ch,snr_db=snr,seed=seed,
                                     wav=str(p.resolve()),ref=refs[name],airtime_s=len(x)/FS,
                                     snr_ref_bw_hz=BW,tx_mean_iq_power=1.,prefilter=rawm,tx=txm,
                                     fraction_power_retained=retained,playback_gain=gain,chirps=sym,
                                     raw_side_bits=(2*len(symbols) if sym else 0)))
        print(name, len(rows), "rendered", flush=True)
    (out/"items.json").write_text(json.dumps(rows,indent=2))
    build_html(out,rows)
    return rows

def build_html(out,rows):
    # Labels hidden until explicitly revealed. All clips stay local.
    h=["<!doctype html><html><meta charset=utf-8><title>Cantus listening bench</title>",
       "<style>body{font:16px system-ui;max-width:850px;margin:36px auto;padding:0 18px;color:#192637;background:#f5f7fa}h1{font-size:28px}section{background:white;padding:18px;border-radius:12px;margin:14px 0}audio{width:100%}label{display:block;margin:10px 0}input{width:97%;padding:8px}button{padding:8px 12px}small{color:#56667b}details{margin:8px 0}</style>",
       "<h1>Cantus · blind listening bench</h1><p>Listen once, type what you hear, and rate intelligibility before revealing the mode or reference. Start with a different sentence per mode to avoid learning the text. Audio files are receive outputs, level-normalized for listening.</p><button onclick='exportScores()'>Export responses</button>"]
    groups={}
    for r in rows: groups.setdefault((r["clip"],r["condition"],r["snr_db"],r["seed"]),[]).append(r)
    rng=random.Random(2612)
    for (clip,ch,snr,seed),rr in groups.items():
        h.append(f"<section><h2>{html.escape(clip)} · {ch} {'' if snr is None else str(snr)+' dB'} · seed {seed}</h2>")
        rng.shuffle(rr)
        for j,r in enumerate(rr):
            ident=html.escape(r["id"])
            p=html.escape("wav/"+Path(r["wav"]).name)
            h.append(f'<article data-id="{ident}"><h3>Sample {j+1}</h3><audio controls preload="none" src="{p}"></audio><label>Transcript <input class="transcript" placeholder="What did you hear?"></label><label>Intelligibility <select class="rating"><option value="">Not rated</option><option value="0">0 — none</option><option value="1">1 — fragments</option><option value="2">2 — partial</option><option value="3">3 — mostly</option><option value="4">4 — all</option></select></label><details><summary>Reveal mode and reference</summary>{html.escape(MODES[r["mode"]])}<br>{html.escape(r["ref"])}</details></article>')
        h.append("</section>")
    h.append("""<script>function exportScores(){const items=[...document.querySelectorAll('article')].map(e=>({id:e.dataset.id,transcript:e.querySelector('.transcript').value,rating:e.querySelector('.rating').value})).filter(x=>x.transcript||x.rating);const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(items,null,2)],{type:'application/json'}));a.download='cantus-human-scores.json';a.click();URL.revokeObjectURL(a.href)}</script></html>""")
    (out/"listen.html").write_text("\n".join(h))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=ROOT/"demo/cantus/v0")
    p.add_argument("--clips",nargs="+",default=["p227_002_mic1","p318_002_mic1","p227_004_mic1","p318_005_mic1"])
    p.add_argument("--modes",nargs="+",choices=list(MODES),default=list(MODES))
    p.add_argument("--seeds",nargs="+",type=int,default=[7])
    p.add_argument("--conditions",nargs="+",default=["clean","awgn:0","mpp:-5"],help="clean or RFSim-profile:SNR-dB")
    args=p.parse_args()
    conditions=[]
    for c in args.conditions:
        if c=="clean": conditions.append(("clean",None))
        else:
            profile,snr=c.rsplit(":",1)
            conditions.append((profile,float(snr)))
    generate(args.out,args.clips,args.modes,conditions,args.seeds)

if __name__=="__main__":
    main()
