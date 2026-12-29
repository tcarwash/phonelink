#!/usr/bin/env python3
"""Cantus practical QSO / CW comparison. Local simulation only."""
import argparse
import json
import csv
import re
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import signal
from ab import ROOT, FS, BW, MODES, read_wav, extract, build, band, metrics, save_wav, rms
from qso_cases import CASES, QSO_MODES
from phonelink.espeak import Espeak
from phonelink.callsign_tts import ITU, DIGITS
from rfsim import apply_iq

CORPUS=ROOT/"demo/cantus/qso-corpus/wav"
CONDITIONS=(("clean",None),("awgn",-5),("awgn",-10),("awgn",-15),("mpp",-10))
PHONE_MODES=("ssb","f12_eq","f12_eq_stream","f12_80_stream")
MORSE=dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
    ".- -... -.-. -.. . ..-. --. .... .. .--- -.- .-.. -- -. --- .--. --.- .-. ... - ..- ...- .-- -..- -.-- --.. ----- .---- ..--- ...-- ....- ..... -.... --... ---.. ----.".split()))
INV={v:k for k,v in MORSE.items()}
from qso_fields import evaluate_fields, parse_fields

def generate_corpus():
    CORPUS.mkdir(parents=True,exist_ok=True)
    for voice in sorted(set(v["voice"] for v in CASES.values())):
        engine=Espeak(voice=voice,rate=168)
        for c in CASES.values():
            if c["voice"]!=voice: continue
            p=CORPUS/(c["clip"]+".wav")
            if p.exists(): continue
            sec=engine.render_wav(c["speech"],p,is_phonemes=False)
            print("TTS",p.name,round(sec,2),flush=True)

def cw_encode(text,wpm=20):
    dit=round(FS*1.2/wpm)
    units=[0]*7
    words=text.split()
    for j,word in enumerate(words):
        chars=[c for c in word if c in MORSE]
        for i,c in enumerate(chars):
            for k,s in enumerate(MORSE[c]):
                units.extend([1]*(1 if s=="." else 3))
                if k+1<len(MORSE[c]): units.append(0)
            if i+1<len(chars): units.extend([0]*3)
        if j+1<len(words): units.extend([0]*7)
    units.extend([0]*7)
    gate=np.repeat(np.asarray(units,dtype=float),dit)
    # Small causal ramp at key edges; preserves dit count.
    ramp=signal.windows.hann(2*int(FS*.003)+1); ramp/=ramp.sum()
    gate=signal.fftconvolve(gate,ramp,mode="same")
    z=gate*np.exp(2j*np.pi*700*np.arange(len(gate))/FS)
    return z,dit
def cw_decode(rx,dit):
    # Optimistic reference: exact carrier, capture boundaries and dit clock
    # are supplied, but the marks, spaces and text are not. Coherent energy
    # integrates each elementary clock cell; no transcript/field lexicon.
    n=(len(rx)//dit)*dit
    mix=rx[:n]*np.exp(-2j*np.pi*700*np.arange(n)/FS)
    e=abs(mix.reshape(-1,dit).mean(axis=1))
    lo,hi=np.quantile(e,[.2,.8])
    for _ in range(8):
        mask=e>(lo+hi)/2
        if mask.any() and (~mask).any(): hi=e[mask].mean();lo=e[~mask].mean()
    gate=(e>(lo+hi)/2).astype(int)
    segments=[]
    if len(gate):
        last=gate[0];count=1
        for b in gate[1:]:
            if b==last:count+=1
            else:segments.append((last,count));last=b;count=1
        segments.append((last,count))
    text="";marks=""
    def flush():
        nonlocal marks,text
        if marks:text+=INV.get(marks,"?");marks=""
    for b,n in segments:
        if b: marks+="." if n<2 else "-"
        elif n>=2:
            flush()
            if n>=5 and text and not text.endswith(" "):text+=" "
    flush()
    return text.strip()

def source_path(clip):return CORPUS/(clip+".wav")

def generate(out,clips,conditions,seeds):
    import torch
    from recover import make_model,VARIANTS,VERSION
    from stream import decoder_benchmark
    torch.set_num_threads(1)
    model=make_model()
    ck=torch.load(ROOT/"demo/cantus/v0-neural/decoder.pt",map_location="cpu",weights_only=True)
    assert ck["version"]==VERSION and ck["variants"]==VARIANTS
    model.load_state_dict(ck["state"]);model.eval()
    if (out/"items.json").exists(): raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True);(out/"wav").mkdir(exist_ok=True)
    generate_corpus()
    rows=[]
    for clip in clips:
        c=CASES[clip]
        x=read_wav(source_path(clip)); features=extract(x)
        for mode in (*PHONE_MODES,"cw20"):
            cw=(mode=="cw20")
            base=mode.replace("_stream","")
            pre,dit=cw_encode(c["cw"]) if cw else (build(x,base,features)[0],None)
            tx=band(pre)
            retained=float(np.mean(abs(tx)**2)/max(np.mean(abs(pre)**2),1e-20))
            # Equal peak envelope power, not equal utterance-average power.
            # Identical absolute channel noise for same reference SNR.
            tx/=max(abs(tx))+1e-12
            for ch,snr in conditions:
                for seed in ([seeds[0]] if ch=="clean" else seeds):
                    rx=tx if ch=="clean" else apply_iq(tx,FS,ch,snr_db=snr,noise_bw_hz=BW,signal_power=1.,seed=seed)
                    rx=band(rx)
                    hyp=cw_decode(rx,dit) if cw else None
                    audio=rx.real
                    if mode.endswith("_stream"):
                        audio,_=decoder_benchmark(audio*.35,model,base)
                    key=f"{clip}__{mode}__{ch}__{snr}__s{seed}"
                    p=out/"wav"/(key+".wav")
                    gain=save_wav(p,audio)
                    row=dict(id=key,clip=clip,kind=c["kind"],mode=mode,condition=ch,snr_db=snr,seed=seed,wav=str(p.resolve()),
                             ref=c["cw"] if cw else c["speech"],speech_ref=c["speech"],expected_fields=c["fields"],
                             airtime_s=len(tx)/FS,tx_mean_iq_power=float(np.mean(abs(tx)**2)),tx_peak_iq_power=1.,
                             snr_ref_bw_hz=BW,snr_reference="equal PEP / 2400 Hz",prefilter=metrics(pre),tx=metrics(tx),
                             fraction_power_retained=retained,playback_gain=gain,chirps=None,raw_side_bits=0,
                             decoder="cw-known-clock" if cw else ("fixed_lookahead_mlp_wola" if mode.endswith("_stream") else "raw audio"))
                    if cw: row["cw_hyp"]=hyp
                    rows.append(row)
        print("rendered",clip,len(rows),flush=True)
    (out/"items.json").write_text(json.dumps(rows,indent=2))

def main():
    p=argparse.ArgumentParser(); p.add_argument("action",choices=["generate","score","corpus"])
    p.add_argument("--out",type=Path,default=ROOT/"demo/cantus/qso-v0")
    p.add_argument("--clips",nargs="+",choices=list(CASES),default=list(CASES))
    p.add_argument("--seeds",nargs="+",type=int,default=[7])
    p.add_argument("--conditions",nargs="+",default=["clean","awgn:-5","awgn:-10","awgn:-15","mpp:-10"])
    a=p.parse_args()
    if a.action=="corpus": generate_corpus()
    elif a.action=="score":
        import subprocess
        subprocess.run([str(ROOT/".voice-venv/bin/python"),str(Path(__file__).with_name("qso_score.py")),str(a.out)],check=True,cwd=ROOT)
    else:
        cond=[("clean",None) if x=="clean" else (x.rsplit(":",1)[0],float(x.rsplit(":",1)[1])) for x in a.conditions]
        generate(a.out,a.clips,cond,a.seeds)
if __name__=="__main__": main()
