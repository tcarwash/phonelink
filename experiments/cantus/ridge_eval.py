"""Fixed-parameter offline waveform-fidelity study; not intelligibility scores."""
import argparse,json,random,time
from pathlib import Path
from collections import defaultdict
import numpy as np
from ab import FS,BW,read_wav,extract,band,metrics,rms
from phonetic_rx import modulate
from rfsim import apply_iq
from ridge_rx import denoise

MODES=("ssb","f12_eq","f12_cue","f12_mux","f12_80")
def snr(target,obs):
    return float(10*np.log10((np.mean(target**2)+1e-16)/(np.mean((obs-target)**2)+1e-16)))
def si_sdr(target,obs):
    t=target-target.mean();y=obs-obs.mean();s=(np.dot(t,y)/(np.dot(t,t)+1e-18))*t
    return float(10*np.log10((np.dot(s,s)+1e-18)/(np.dot(y-s,y-s)+1e-18)))
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--sources",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    files=sorted(a.sources.glob("*.wav"));rng=random.Random(19027);rows=[]
    for i,p in enumerate(files):
        x=read_wav(p);f=extract(x)
        for mode in MODES:
            tx=band(modulate(x,f,mode)[0]);papr=metrics(tx)["papr_db"]
            for pref in ("peak","mean"):
                z=tx/(max(abs(tx))+1e-12 if pref=="peak" else rms(tx))
                ref=band(z).real
                clean=denoise(ref)
                rx=band(apply_iq(z,FS,"awgn",snr_db=0,noise_bw_hz=BW,signal_power=1.,seed=rng.randrange(2**30))).real
                st=time.perf_counter();y=denoise(rx);elapsed=1000*(time.perf_counter()-st)
                rows.append(dict(source=p.name,mode=mode,power=pref,papr_db=papr,actual_input_snr_db=snr(ref,rx),
                    raw_si_sdr=si_sdr(ref,rx),ridge_si_sdr=si_sdr(ref,y),clean_si_sdr=si_sdr(ref,clean),elapsed_ms=elapsed,airtime_s=len(x)/FS))
        if (i+1)%12==0:print("sources",i+1,"/",len(files),flush=True)
    (a.out/"results.json").write_text(json.dumps(rows,indent=2))
    for mode in MODES:
        for p in ("peak","mean"):
            v=[r for r in rows if r["mode"]==mode and r["power"]==p]
            def med(k):return float(np.median([r[k] for r in v]))
            gain=np.median([r["ridge_si_sdr"]-r["raw_si_sdr"] for r in v])
            print(mode,p,len(v),"PAPR",round(med("papr_db"),2),"measured input",round(med("actual_input_snr_db"),2),"raw SI-SDR",round(med("raw_si_sdr"),2),"ridge",round(med("ridge_si_sdr"),2),"paired gain",round(gain,2),"clean fidelity",round(med("clean_si_sdr"),2),"time ms",round(med("elapsed_ms"),2),flush=True)
if __name__=="__main__":main()
