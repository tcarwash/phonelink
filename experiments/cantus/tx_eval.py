"""Matched raw-receiver A/B fixtures; use score.py with the ASR environment."""
import argparse,json,random,time
from pathlib import Path
import numpy as np
from ab import FS,BW,read_wav,extract,band,rms,metrics,save_wav
from cue import cue_waveform
from tx_design import TX_MODES,render
from ab import build
from copy_channel import apply_iq
MODES=("ssb","f12_eq","f12_80","f12_cue",*TX_MODES)
CHANNELS=(("clean",None),("awgn",0),("qrm1",0),("qrm3",0))
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--manifest",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);ap.add_argument("--per-voice",type=int,default=4);a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=False);(a.out/"wav").mkdir()
    sources=json.loads(a.manifest.read_text())["source_plan"];r=random.Random(48973);rows=[]
    # Same calls across the two voices; held-out source clips, no model training.
    v=sorted(set(x["voice"] for x in sources));calls=sorted(set(x["call"] for x in sources));calls=r.sample(calls,a.per_voice)
    sources=[x for x in sources if x["call"] in calls]
    for k,p in enumerate(sources):
        x=read_wav(p["path"]);f=extract(x);seeds={c:r.randrange(2**30) for c,_ in CHANNELS}
        for mode in MODES:
            st=time.perf_counter()
            z=(render(x,mode,f)[0] if mode in TX_MODES else cue_waveform(x,f)[0] if mode=="f12_cue" else build(x,mode,f)[0])
            tx=band(z);tx/=max(abs(tx))+1e-12;tm=metrics(tx);pm=metrics(z);dt=time.perf_counter()-st
            for ch,snr in CHANNELS:
                rx=tx if ch=="clean" else apply_iq(tx,FS,ch,snr_db=snr,noise_bw_hz=BW,signal_power=1.,seed=seeds[ch])
                y=band(rx).real
                sid=f"{k:02}-{mode}-{ch}";wav=(a.out/"wav"/(sid+".wav")).resolve()
                save_wav(wav,y)
                rows.append(dict(id=sid,wav=str(wav),ref=p["text"],call=p["call"],voice=p["voice"],mode=mode,condition=ch,snr_db=snr,peak_ref=True,
                    seed=seeds[ch],tx=tm,prefilter=pm,fraction_power_retained=float(rms(band(z))**2/rms(z)**2),chirps=None,airtime_s=len(x)/FS,render_rtf=dt/(len(x)/FS)))
        print("source",k+1,"/",len(sources),flush=True)
    (a.out/"items.json").write_text(json.dumps(rows,indent=2))
    print("fixtures",len(rows),flush=True)
if __name__=="__main__":main()
