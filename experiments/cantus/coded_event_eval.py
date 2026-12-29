"""Compare event bursts and original 0.5 dB overlay, with real causal RX
CFO template bank. Calibration and test call splits identical to v1."""
import argparse,json,random,time,statistics
from pathlib import Path
from collections import defaultdict
import numpy as np
from ab import FS,BW,read_wav,extract,band,rms,build,metrics
from coded_texture import candidates,detect_from_candidates
from coded_event import EVENT_MODE,components,batch_evidence,CueRx
from coded_texture_eval import match,THRESHOLDS
from copy_channel import apply_iq

CONDS=(("clean",None,0),("awgn",15,0),("awgn",10,0),("awgn",5,0),("awgn",0,0),("qrm1",0,0),("awgn",10,15))
MODES=("raw","f12_code_peak",EVENT_MODE)
def main():
    p=argparse.ArgumentParser();p.add_argument("--manifest",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--split",type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    split=json.loads(a.split.read_text());cal=set(split["cal_calls"]);test=set(split["test_calls"]);rng=random.Random(644868)
    src=[p for p in json.loads(a.manifest.read_text())["source_plan"] if p["call"] in cal|test]
    rows=[];txr=[];stream_check=None
    for i,p in enumerate(src):
        x=read_wav(p["path"]);f=extract(x)
        seeds={c:rng.randrange(2**30) for c in CONDS}
        for mode in MODES:
            if mode=="raw":
                tx=band(build(x,"f12_eq",f)[0]);tx/=max(abs(tx))+1e-12;events=[]
            else:
                c,t,k,events=components(x,mode,f);C,T,K=band(c),band(t),band(k);tx=C+T+K;peak=max(abs(tx));tx/=peak
                txr.append(dict(call=p["call"],voice=p["voice"],split="cal" if p["call"] in cal else "test",mode=mode,base_loss=float(20*np.log10(peak)),code_fraction=float(rms(K)**2/(rms(C)**2+rms(T)**2+rms(K)**2)),events=len(events),airtime_s=len(x)/FS))
            for ch,snr,cfo in CONDS:
                y=tx if ch=="clean" else apply_iq(tx,FS,ch,snr_db=snr,noise_bw_hz=BW,signal_power=1.,seed=seeds[ch,snr,cfo],cfo_hz=cfo)
                audio=band(y).real
                st=time.perf_counter();cand=candidates(batch_evidence(audio));rtf=(time.perf_counter()-st)/(len(audio)/FS)
                rows.append(dict(call=p["call"],voice=p["voice"],split="cal" if p["call"] in cal else "test",mode=mode,channel=ch,snr=snr,cfo=cfo,rtf=rtf,candidates=cand,events=events,seconds=len(x)/FS))
                if stream_check is None and mode==EVENT_MODE and ch=="clean":
                    th=.25;st=time.perf_counter();rx=CueRx(th);d=[]
                    for j in range(0,len(audio),160):d.extend(rx.push(audio[j:j+160]))
                    exp=detect_from_candidates(cand,th)
                    assert [(v["start"],v["label"]) for v in d]==[(v["start"],v["label"]) for v in exp]
                    stream_check=dict(events=len(d),rtf=(time.perf_counter()-st)/(len(audio)/FS))
        print("source",i+1,len(src),flush=True)
    curve=[]
    for th in THRESHOLDS:
        g=[match(r["events"],detect_from_candidates(r["candidates"],float(th))) for r in rows if r["split"]=="cal"]
        s={k:sum(v[k] for v in g) for k in ("sent","detected","matched","correct")}
        curve.append(dict(threshold=float(th),**s,precision=s["correct"]/max(1,s["detected"]),recall=s["correct"]/max(1,s["sent"])))
    good=[v for v in curve if v["precision"]>=.9 and v["detected"]>=10]
    chosen=max(good,key=lambda v:v["recall"]) if good else max(curve,key=lambda v:(v["precision"],v["recall"]))
    print("cal",chosen,"criterion met",bool(good),"stream check",stream_check,flush=True)
    summary=defaultdict(list);scored=[]
    for r in rows:
        ds=detect_from_candidates(r["candidates"],chosen["threshold"])
        s={k:v for k,v in r.items() if k!="candidates"};s.update(match(r["events"],ds),detections=ds);scored.append(s)
        if r["split"]=="test":summary[r["mode"],r["channel"],r["snr"],r["cfo"]].append(s)
    report=[]
    for (mode,ch,snr,cfo),g in summary.items():
        s={k:sum(x[k] for x in g) for k in ("sent","detected","matched","correct")}
        report.append(dict(mode=mode,channel=ch,snr=snr,cfo=cfo,**s,precision=s["correct"]/max(1,s["detected"]),recall=s["correct"]/max(1,s["sent"]),false_per_min=(s["detected"]-s["matched"])/sum(v["seconds"] for v in g)*60,median_rtf=statistics.median(x["rtf"] for x in g)))
    for mode in MODES[1:]:
        rs=[x for x in txr if x["mode"]==mode and x["split"]=="test"]
        print(mode,"med base loss",round(statistics.median(x["base_loss"] for x in rs),3),"med code power",round(statistics.median(x["code_fraction"] for x in rs),3),"coded events/sec",round(sum(x["events"] for x in rs)/sum(x["airtime_s"] for x in rs),2),flush=True)
        for x in report:
            if x["mode"]==mode:print(x["channel"],x["snr"],"cfo",x["cfo"],"correct",x["correct"],"/",x["sent"],"accepted",x["detected"],"precision",round(x["precision"],2),flush=True)
    print("raw false accepted",sum(x["detected"] for x in report if x["mode"]=="raw"),flush=True)
    for name,obj in (("results",scored),("summary",report),("tx",txr),("calibration",dict(chosen=chosen,criterion_met=bool(good),curve=curve,stream_check=stream_check,cal_calls=sorted(cal),test_calls=sorted(test)))):
        (a.out/(name+".json")).write_text(json.dumps(obj,indent=2))
if __name__=="__main__":main()
