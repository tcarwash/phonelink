"""Offline QSO field scoring in the cached ASR environment."""
import argparse,csv,json
from pathlib import Path
from collections import defaultdict
from statistics import mean
from qso_fields import evaluate_fields
def summarize(scored):
    groups=defaultdict(list)
    for r in scored:
        groups[(r["mode"],r["condition"],r["snr_db"])].append(r)
    result=[]
    for (m,ch,snr),g in groups.items():
        f=[v for r in g for v in r["field_results"].values()]
        def acc(field):
            rows=[r["field_results"][field] for r in g if field in r["field_results"]]
            return sum(v["status"]=="correct" for v in rows)/len(rows) if rows else None
        conv=[r for r in g if r["kind"]=="conversation"]
        result.append(dict(mode=m,condition=ch,snr_db=snr,n=len(g),wer=sum(r["word_errors"] for r in g)/max(1,sum(r["ref_words"] for r in g)),
          cer=sum(r["char_errors"] for r in g)/max(1,sum(r["ref_chars"] for r in g)),blank=sum(r["blank"] for r in g),
          call_accuracy=acc("call"),report_accuracy=acc("report"),serial_accuracy=acc("serial"),country_accuracy=acc("country"),section_accuracy=acc("section"),
          all_fields_accuracy=sum(r["full_exchange"] for r in g)/len(g),field_accuracy=sum(v["status"]=="correct" for v in f)/len(f),
          wrong_fields=sum(v["status"]=="wrong" for v in f),missing_fields=sum(v["status"]=="missing" for v in f),
          total_fields=len(f),conversation_wer=sum(r["word_errors"] for r in conv)/max(1,sum(r["ref_words"] for r in conv)) if conv else None,
          tx_papr_db=float(mean([r["tx"]["papr_db"] for r in g])),tx_obw99_hz=float(mean([r["tx"]["obw99_hz"] for r in g])),
          airtime_s=float(mean([r["airtime_s"] for r in g])),event_ber=None))
    return result

def score_run(out):
    from faster_whisper import WhisperModel
    from score import score_text
    items=json.loads((out/"items.json").read_text())
    path=out/"scored.json"
    done={r["id"]:r for r in json.loads(path.read_text())} if path.exists() else {}
    model=WhisperModel("base.en",device="cpu",compute_type="int8",cpu_threads=6,local_files_only=True)
    for i,r in enumerate(items,1):
        if r["id"] in done: continue
        if "cw_hyp" in r: hyp=r["cw_hyp"]
        else:
            seg,_=model.transcribe(r["wav"],language="en",beam_size=1,temperature=0,vad_filter=False,
                                  condition_on_previous_text=False,max_new_tokens=128)
            hyp=" ".join(s.text.strip() for s in seg)
        fields=evaluate_fields(hyp,r["expected_fields"])
        r.update(hyp=hyp,**score_text(r["ref"],hyp),field_results=fields,
                 full_exchange=all(v["status"]=="correct" for v in fields.values()))
        done[r["id"]]=r
        if i%10==0 or i==len(items):
            path.write_text(json.dumps(list(done.values()),indent=2));print("scored",i,len(items),flush=True)
    scored=[done[r["id"]] for r in items]
    path.write_text(json.dumps(scored,indent=2))
    report=summarize(scored)
    (out/"report.json").write_text(json.dumps(report,indent=2))
    with (out/"matrix.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(report[0]));w.writeheader();w.writerows(report)
    for r in report:
        print(r["mode"],r["condition"],r["snr_db"],"call",round(r["call_accuracy"],3),"report",round(r["report_accuracy"],3),"all",round(r["all_fields_accuracy"],3),"field",round(r["field_accuracy"],3),"WER",round(r["wer"],3),"air",round(r["airtime_s"],1))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out",type=Path);score_run(p.parse_args().out)
