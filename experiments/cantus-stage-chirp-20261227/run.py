#!/usr/bin/env python3
"""Run the local Cantus end-to-end bench with no further interaction."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent

def run(*cmd,env=None):
    print("+"," ".join(map(str,cmd)),flush=True)
    subprocess.run(list(map(str,cmd)),cwd=ROOT,check=True,env=env)

def compare(raw,neural):
    a={(r["mode"],r["condition"],r["snr_db"]):r for r in json.loads((raw/"report.json").read_text())}
    b=json.loads((neural/"report.json").read_text())
    rows=[]
    for r in b:
        q=a[(r["mode"],r["condition"],r["snr_db"])]
        rows.append(dict(mode=r["mode"],channel=r["condition"],snr_db=r["snr_db"],
                         raw_wer=q["wer"],recovered_wer=r["wer"],
                         raw_cer=q["cer"],recovered_cer=r["cer"],
                         wer_delta=round(r["wer"]-q["wer"],4),
                         papr_db=q["tx_papr_db"],obw99_hz=q["tx_obw99_hz"]))
    with (neural/"comparison.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (neural/"comparison.json").write_text(json.dumps(rows,indent=2))
    for r in rows:
        print(r["mode"],r["channel"],r["snr_db"],"WER",r["raw_wer"],"->",r["recovered_wer"])
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--conditions",nargs="+",default=["clean","awgn:0","awgn:-5","mpp:0","mpp:-5"])
    p.add_argument("--seeds",nargs="+",default=["7","11","19"])
    p.add_argument("--clips",nargs="+")
    p.add_argument("--train",type=int,default=48)
    p.add_argument("--epochs",type=int,default=9)
    p.add_argument("--no-neural",action="store_true")
    p.add_argument("--compare-existing",type=Path,help="existing recovery path; compare only")
    args=p.parse_args()
    raw=args.out.resolve()
    neural=raw.with_name(raw.name+"-neural")
    if args.compare_existing:
        compare(raw,args.compare_existing.resolve()); return
    env=dict(os.environ,PYTHONPATH=f"{ROOT}:/storage5/dev/rfsim",OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="4")
    run(sys.executable,HERE/"test_ab.py","-v",env=env)
    rawcmd=[sys.executable,HERE/"ab.py","--out",raw,"--conditions",*args.conditions,"--seeds",*args.seeds]
    if args.clips: rawcmd+=["--clips",*args.clips]
    run(*rawcmd,env=env)
    run(ROOT/".voice-venv/bin/python",HERE/"score.py",raw,"--threads",6)
    if not args.no_neural:
        run(ROOT/".f5-venv/bin/python",HERE/"recover.py","--raw",raw,"--out",neural,"--train",args.train,"--epochs",args.epochs,env=env)
        run(ROOT/".voice-venv/bin/python",HERE/"score.py",neural,"--threads",6)
        compare(raw,neural)
if __name__=="__main__":
    main()
