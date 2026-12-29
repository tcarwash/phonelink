"""No-oracle cancellation benchmark on cached natural TTS speech."""
import argparse,json,random,time
from pathlib import Path
import numpy as np
from ab import FS,BW,read_wav,extract,band,rms
from phonetic_rx import modulate
from ridge_eval import si_sdr
from ridge_rx import denoise
from copy_channel import apply_iq
from qrm_rx import cancel

MODES=("ssb","f12_eq","f12_80","f12_mux","f12_cue")
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--sources",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    files=sorted(a.sources.glob("*.wav"))[::2];rng=random.Random(28173);rows=[]
    for i,p in enumerate(files):
        x=read_wav(p);f=extract(x)
        for mode in MODES:
            z=band(modulate(x,f,mode)[0]);z/=max(abs(z))+1e-12
            ref=band(z).real
            for channel in ("clean","awgn","qrm1","qrm3"):
                y=ref if channel=="clean" else band(apply_iq(z,FS,channel,snr_db=0,noise_bw_hz=BW,signal_power=1.,seed=rng.randrange(2**30))).real
                st=time.perf_counter();out,detect=cancel(y,True);dt=time.perf_counter()-st
                rows.append(dict(source=p.name,mode=mode,channel=channel,raw=si_sdr(ref,y),cancel=si_sdr(ref,out),
                                ridge=si_sdr(ref,denoise(y)),combined=si_sdr(ref,denoise(out)),
                                fraction_detected=np.mean([bool(t) for t in detect]),rtf=dt/(len(y)/FS)))
        if (i+1)%4==0:print("sources",i+1,"/",len(files),flush=True)
    (a.out/"results.json").write_text(json.dumps(rows,indent=2))
    for ch in ("clean","awgn","qrm1","qrm3"):
      for mode in MODES:
        v=[r for r in rows if r["mode"]==mode and r["channel"]==ch]
        med=lambda k:float(np.median([r[k] for r in v]))
        gain=lambda k:float(np.median([r[k]-r["raw"] for r in v]))
        print(ch,mode,"n",len(v),"raw",round(med("raw"),2),"cancel delta",round(gain("cancel"),2),"ridge delta",round(gain("ridge"),2),"cancel+ridge delta",round(gain("combined"),2),"detected",round(med("fraction_detected"),2),"rtf",round(med("rtf"),3),flush=True)
if __name__=="__main__":main()
