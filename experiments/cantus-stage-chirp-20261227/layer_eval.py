"""Quantify base-component PEP penalties, not intelligibility or exact RF separation."""
import argparse,json
from pathlib import Path
import numpy as np
from ab import band,read_wav,extract,rms,metrics,build
from tx_design import render
from layer_tx import LAYER_MODES,components
def main():
    p=argparse.ArgumentParser();p.add_argument("--sources",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for path in sorted(a.sources.glob("*.wav"))[::2]:
        x=read_wav(path);f=extract(x)
        base=band(build(x,"f12_eq",f)[0]);base/=max(abs(base))+1e-12
        for mode in LAYER_MODES:
            c,t=components(x,mode,f);C=band(c);T=band(t);z=C+T;peak=max(abs(z))
            rows.append(dict(source=path.name,mode=mode,texture_component_fraction=float(rms(T)**2/(rms(T)**2+rms(C)**2)),
                        core_penalty_db=float(20*np.log10(peak)),tx_papr_db=metrics(z)["papr_db"],obw99_hz=metrics(z)["obw99_hz"],
                        core_error=float(np.max(abs(C-base)))))
    (a.out/"results.json").write_text(json.dumps(rows,indent=2))
    for m in LAYER_MODES:
        r=[x for x in rows if x["mode"]==m];med=lambda k:np.median([x[k] for x in r])
        print(m,"n",len(r),"median texture fraction",round(float(med("texture_component_fraction")),3),"median core cost dB",round(float(med("core_penalty_db")),3),"max cost",round(max(x["core_penalty_db"] for x in r),3),"PAPR",round(float(med("tx_papr_db")),2),"OBW",round(float(med("obw99_hz")),1),"max core deviation",max(x["core_error"] for x in r),flush=True)
if __name__=="__main__":main()
