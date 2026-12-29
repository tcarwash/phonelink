"""Compare chirps on actual Cantus RF/base, real-input matched filter.
Existing cached KittenTTS corpus, disjoint calls, both voices in both splits.
"""
import argparse,json,random,statistics,time
from pathlib import Path
from collections import defaultdict
import numpy as np
from ab import FS,BW,band,build,extract,read_wav,rms
from copy_channel import apply_iq
from chirp_event import *
CONDS=(('clean',None),('awgn',0),('qrm1',0),('qrm3',0),('awgn',-5))
MODES=(('raw',0),('speech',.55),('coded',.35),('coded',.55),('coded',.75))
def stat(rows,th):
    a=[match(r['events'],detect(r['candidates'],th)) for r in rows]
    s={k:sum(v[k] for v in a) for k in ('sent','accepted','correct')}
    return dict(**s,precision=s['correct']/max(s['accepted'],1),
                recall=s['correct']/max(s['sent'],1),
                false_per_min=60*(s['accepted']-s['correct'])/max(sum(r['seconds'] for r in rows),1e-12))
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--max-calls',type=int,default=24);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    src=json.loads(a.manifest.read_text())['source_plan'];calls=sorted(set(v['call'] for v in src));rng=random.Random(781289);rng.shuffle(calls)
    calls=calls[:a.max_calls];cal=set(calls[:max(2,len(calls)//3)])
    rows=[];txr=[]
    for j,p in enumerate(src):
        if p['call'] not in calls:continue
        x=read_wav(p['path']);f=extract(x);seed=rng.randrange(2**30)
        core=band(build(x,'f12_eq',f)[0]);core/=max(abs(core))+1e-12
        for kind,b in MODES:
            if kind=='raw':tx=core;ev=[];metrics={}
            else:
                c,k,ev=components(x,f,b,kind);C=band(c);K=band(k);peak=max(abs(C+K))+1e-12
                tx=(C+K)/peak
                metrics=dict(carrier_change_db=float(20*np.log10(rms(C/peak)/rms(core))),
                         component_share=float(rms(K)**2/(rms(C)**2+rms(K)**2)),events=len(ev))
                if kind=='speech':ev=[]
            split='cal' if p['call'] in cal else 'test'
            txr.append(dict(split=split,kind=kind,budget=b,call=p['call'],voice=p['voice'],**metrics))
            for k,(ch,snr) in enumerate(CONDS):
                y=tx if ch=='clean' else apply_iq(tx,FS,ch,snr_db=snr,noise_bw_hz=BW,signal_power=1.,seed=seed+k)
                audio=band(y).real
                st=time.perf_counter();cand=candidates(audio);dt=time.perf_counter()-st
                rows.append(dict(kind=kind,budget=b,split=split,channel=ch,snr=snr,events=ev,candidates=cand,
                                 seconds=len(x)/FS,rtf=dt/(len(x)/FS),call=p['call'],voice=p['voice']))
        print('source',j,p['voice'],p['call'],flush=True)
    reports=[]
    for b in (.35,.55,.75):
        ca=[r for r in rows if r['split']=='cal' and r['kind']=='coded' and r['budget']==b]
        neg=[r for r in rows if r['split']=='cal' and r['kind']!='coded']
        curve=[]
        for t in np.arange(.25,.651,.015):
            s=stat(ca,float(t));n=stat(neg,float(t))
            curve.append(dict(threshold=float(t),positive=s,negative=n))
        good=[r for r in curve if r['positive']['precision']>=.95 and r['negative']['false_per_min']<=3]
        chosen=max(good,key=lambda r:r['positive']['recall']) if good else max(curve,key=lambda r:r['positive']['precision'])
        report=dict(budget=b,calibration=chosen,criterion_met=bool(good),test=[])
        print('budget',b,'cal',chosen,'criterion met',bool(good),flush=True)
        for ch,snr in CONDS:
            test=[r for r in rows if r['split']=='test' and r['kind']=='coded' and r['budget']==b and (r['channel'],r['snr'])==(ch,snr)]
            negative=[r for r in rows if r['split']=='test' and r['kind']!='coded' and (r['channel'],r['snr'])==(ch,snr)]
            s=stat(test,chosen['threshold']);n=stat(negative,chosen['threshold'])
            report['test'].append(dict(channel=ch,snr=snr,positive=s,negative=n))
            print(ch,snr,s,'negative false/min',round(n['false_per_min'],2),flush=True)
        m=[r for r in txr if r['kind']=='coded' and r['budget']==b and r['split']=='test']
        report['median_base_db']=statistics.median(x['carrier_change_db'] for x in m)
        report['median_code_share']=statistics.median(x['component_share'] for x in m)
        print('base db',report['median_base_db'],'code share',report['median_code_share'],flush=True)
        reports.append(report)
    (a.out/'summary.json').write_text(json.dumps(dict(cal=sorted(cal),test=sorted(set(calls)-cal),reports=reports),indent=2))
    (a.out/'tx.json').write_text(json.dumps(txr,indent=2))
if __name__=='__main__':main()
