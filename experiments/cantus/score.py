#!/usr/bin/env python3
"""Offline, fixed-setting ASR benchmark. No prompt, no model downloads."""
import argparse
import csv
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
import statistics

def words(text):
    return re.sub(r"[^a-z0-9 ]+"," ",text.lower()).split()

def distance(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]+[0]*len(b)
        for j,y in enumerate(b,1):
            cur[j]=min(prev[j]+1,cur[j-1]+1,prev[j-1]+(x!=y))
        prev=cur
    return prev[-1]

def score_text(ref,hyp):
    a,b=words(ref),words(hyp)
    ac,bc=list("".join(a)),list("".join(b))
    return dict(word_errors=distance(a,b),ref_words=len(a),
                char_errors=distance(ac,bc),ref_chars=len(ac),blank=not bool(b))

def aggregate(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[(r["mode"],r["condition"],r["snr_db"])].append(r)
    result=[]
    for (mode,ch,snr),g in groups.items():
        def sumkey(k): return sum(r[k] for r in g)
        sym=[r["chirps"] for r in g if r["chirps"]]
        count=sum(q["events"] for q in sym)
        result.append(dict(mode=mode,condition=ch,snr_db=snr,n=len(g),
            wer=round(sumkey("word_errors")/max(1,sumkey("ref_words")),4),
            cer=round(sumkey("char_errors")/max(1,sumkey("ref_chars")),4),
            blank=sumkey("blank"),ref_words=sumkey("ref_words"),
            tx_papr_db=round(statistics.mean(r["tx"]["papr_db"] for r in g),2),
            tx_obw99_hz=round(statistics.mean(r["tx"]["obw99_hz"] for r in g),1),
            prefilter_obw99_hz=round(statistics.mean(r["prefilter"]["obw99_hz"] for r in g),1),
            fraction_power_retained=round(statistics.mean(r["fraction_power_retained"] for r in g),3),
            event_symbols=count, event_raw_bps=round(2*count/sumkey("airtime_s"),2),
            event_ser=round(sum(q["symbol_errors"] for q in sym)/count,4) if count else None,
            event_ber=round(sum(q["bit_errors"] for q in sym)/(2*count),4) if count else None))
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--model",default="base.en")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--human",type=Path,help="optional listener scores JSON from listen.html (reported separately)")
    args=p.parse_args()
    manifest=(args.out/"items.json").read_bytes()
    items=json.loads(manifest)
    # Verify the manifest AND actual source WAV bytes before resuming scores.
    digest=hashlib.sha256(manifest)
    for r in items: digest.update(Path(r["wav"]).read_bytes())
    key=digest.hexdigest()
    fingerprint=args.out/"input.sha256"
    if fingerprint.exists() and fingerprint.read_text().strip()!=key:
        raise SystemExit("Input WAVs or manifest changed; choose a new result directory")
    fingerprint.write_text(key+"\n")
    from faster_whisper import WhisperModel
    config=dict(model=args.model,device="cpu",compute_type="int8",language="en",beam_size=1,temperature=0,
                vad_filter=False,condition_on_previous_text=False,max_new_tokens=64)
    # Resume only when model and decode configuration match.
    file=args.out/"scored.json"
    config_file=args.out/"asr_config.json"
    if config_file.exists() and json.loads(config_file.read_text())!=config:
        raise SystemExit("ASR configuration differs; use a new output directory")
    config_file.write_text(json.dumps(config,indent=2))
    done={r["id"]:r for r in json.loads(file.read_text())} if file.exists() else {}
    model=WhisperModel(args.model,device="cpu",compute_type="int8",cpu_threads=args.threads,local_files_only=True)
    for n,r in enumerate(items,1):
        if r["id"] in done: continue
        seg,_=model.transcribe(r["wav"],language="en",beam_size=1,temperature=0,vad_filter=False,
                               condition_on_previous_text=False,max_new_tokens=64)
        hyp=" ".join(s.text.strip() for s in seg)
        r.update(hyp=hyp,**score_text(r["ref"],hyp))
        done[r["id"]]=r
        if n%5==0 or n==len(items):
            file.write_text(json.dumps(list(done.values()),indent=2))
            print(f"{n}/{len(items)}",flush=True)
    scored=[done[r["id"]] for r in items]
    file.write_text(json.dumps(scored,indent=2))
    if args.human:
        byid={r["id"]:r for r in items}
        h=[]
        for row in json.loads(args.human.read_text()):
            ref=byid[row["id"]]["ref"]
            h.append(dict(**row,ref=ref,**score_text(ref,row["transcript"])))
        (args.out/"human_scored.json").write_text(json.dumps(h,indent=2))
    report=aggregate(scored)
    (args.out/"report.json").write_text(json.dumps(report,indent=2))
    with (args.out/"matrix.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(report[0])); w.writeheader(); w.writerows(report)
    print("mode          ch       snr   WER    CER    blanks  PAPR  OBW99    BER")
    for r in report:
        print(f'{r["mode"]:13s} {r["condition"]:7s} {str(r["snr_db"]):>4s} {r["wer"]:6.2f} {r["cer"]:6.2f} {r["blank"]:7d} {r["tx_papr_db"]:5.2f} {r["tx_obw99_hz"]:7.1f} {str(r["event_ber"]):>7s}')
if __name__=="__main__":
    main()
