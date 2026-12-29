"""Detector test: calibrate fixed reject threshold on distinct calls;
score held-out sources/raw controls with no oracle timing, class or channel.
"""
import argparse,json,random,statistics,time
from pathlib import Path
from collections import defaultdict
import numpy as np
from ab import FS,BW,read_wav,extract,band,rms,build,metrics
from coded_texture import MODES,components,traces,candidates,detect_from_candidates,N,LOOK,SLOT
from copy_channel import apply_iq

CONDITIONS=(("clean",None,0),("awgn",15,0),("awgn",10,0),("awgn",5,0),("awgn",0,0),("awgn",-5,0),("qrm1",5,0),("qrm1",0,0),("awgn",10,15))
THRESHOLDS=tuple(np.arange(.09,.50,.015))
TOL=round(.009*FS)

def match(events,dets):
    unused=set(range(len(events)));hits=correct=0;offs=[]
    for d in dets:
        found=[i for i in unused if abs(events[i][0]-d["start"])<=TOL]
        if not found:continue
        i=min(found,key=lambda j:abs(events[j][0]-d["start"]));unused.remove(i);hits+=1
        correct+=int(events[i][1]==d["label"]);offs.append(abs(events[i][0]-d["start"])/FS*1000)
    return dict(sent=len(events),detected=len(dets),matched=hits,correct=correct,offsets_ms=offs)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--manifest",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    src=json.loads(a.manifest.read_text())["source_plan"]
    rng=random.Random(41920);calls=rng.sample(sorted(set(p["call"] for p in src)),10);cal=set(calls[:4]);hold=set(calls[4:])
    src=[p for p in src if p["call"] in cal|hold]
    # Distinct call texts in calibration and held-out sets (same TTS speakers).
    rows=[];txrows=[]
    for j,p in enumerate(src):
        x=read_wav(p["path"]);f=extract(x);seeds={(ch,snr,cfo):rng.randrange(2**30) for ch,snr,cfo in CONDITIONS}
        for m in ("raw",*MODES):
            if m=="raw":
                z=band(build(x,"f12_eq",f)[0]);z/=max(abs(z))+1e-12;events=[]
            else:
                c,t,k,events=components(x,m,f);C,T,K=band(c),band(t),band(k)
                z=C+T+K;peak=max(abs(z));z/=peak
                txrows.append(dict(call=p["call"],voice=p["voice"],split="cal" if p["call"] in cal else "test",mode=m,
                                  base_loss_db=float(20*np.log10(peak)),code_fraction=float(rms(K)**2/(rms(C)**2+rms(T)**2+rms(K)**2)),
                                  tx=metrics(z),events=len(events),airtime_s=len(x)/FS))
            for ch,snr,cfo in CONDITIONS:
                y=z if ch=="clean" else apply_iq(z,FS,ch,snr_db=snr,noise_bw_hz=BW,signal_power=1.,seed=seeds[ch,snr,cfo],cfo_hz=cfo)
                audio=band(y).real  # detector gets ordinary SSB audio
                st=time.perf_counter();cand=candidates(traces(audio));rtf=(time.perf_counter()-st)/(len(audio)/FS)
                rows.append(dict(call=p["call"],voice=p["voice"],split="cal" if p["call"] in cal else "test",mode=m,channel=ch,snr=snr,cfo=cfo,rtf=rtf,events=events,candidates=cand,seconds=len(audio)/FS))
        print("source",j+1,len(src),flush=True)
    # A global fixed threshold, chosen ONLY on calibration sources; maximize
    # label recall while requiring >=90% precision (>=10 accepted cues),
    # including uncoded controls as false positives.
    curve=[]
    for th in THRESHOLDS:
        g=[match(r["events"],detect_from_candidates(r["candidates"],float(th))) for r in rows if r["split"]=="cal"]
        s={k:sum(v[k] for v in g) for k in ("sent","detected","matched","correct")}
        curve.append(dict(threshold=float(th),**s,precision=s["correct"]/max(1,s["detected"]),recall=s["correct"]/max(1,s["sent"])))
    good=[v for v in curve if v["precision"]>=.90 and v["detected"]>=10]
    chosen=max(good,key=lambda v:v["recall"]) if good else max(curve,key=lambda v:(v["precision"],v["recall"]))
    th=chosen["threshold"];print("CAL",chosen,"criterion met",bool(good),flush=True)
    scored=[];agg=defaultdict(list)
    for r in rows:
        ds=detect_from_candidates(r["candidates"],th);m=match(r["events"],ds)
        s={k:v for k,v in r.items() if k not in ("candidates",)}
        s.update(m, detections=ds);scored.append(s)
        if r["split"]=="test":agg[r["mode"],r["channel"],r["snr"],r["cfo"]].append(s)
    (a.out/"results.json").write_text(json.dumps(scored,indent=2));(a.out/"tx.json").write_text(json.dumps(txrows,indent=2));(a.out/"calibration.json").write_text(json.dumps(dict(chosen=chosen,criterion_met=bool(good),curve=curve,cal_calls=sorted(cal),test_calls=sorted(hold)),indent=2))
    report=[]
    for (mode,ch,snr,cfo),g in agg.items():
        s={k:sum(v[k] for v in g) for k in ("sent","detected","matched","correct")}
        report.append(dict(mode=mode,channel=ch,snr=snr,cfo=cfo,**s,precision=s["correct"]/max(1,s["detected"]),recall=s["correct"]/max(1,s["sent"]),false_per_min=(s["detected"]-s["matched"])/sum(v["seconds"] for v in g)*60,rtf=float(np.median([v["rtf"] for v in g]))))
    (a.out/"summary.json").write_text(json.dumps(report,indent=2))
    for mode in MODES:
        rr=[x for x in txrows if x["mode"]==mode and x["split"]=="test"];print(mode,"median core loss",round(statistics.median(x["base_loss_db"] for x in rr),2),"median code power fraction",round(statistics.median(x["code_fraction"] for x in rr),4),flush=True)
        for r in report:
            if r["mode"]==mode:print(r["channel"],r["snr"],"cfo",r["cfo"],"correct/sent",r["correct"],"/",r["sent"],"accepted",r["detected"],"precision",round(r["precision"],2),flush=True)
    print("raw false accepted",sum(r["detected"] for r in report if r["mode"]=="raw"),flush=True)
if __name__=="__main__":main()
