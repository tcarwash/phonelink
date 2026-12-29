"""Build natural multi-voice NATO corpus, local cached Kitten only.
No network; distinct text/callsign and speaker splits. Atomic per-clip manifest.
"""
import argparse,json,random,os
from pathlib import Path
import numpy as np
import soundfile as sf
from natural_tts import load,readiness,SAMPLE_RATE
from phonelink.callsign_tts import ITU,DIGITS
ALPHABET='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
TRAIN=('Luna','Bruno','Rosie','Hugo','Kiki')
VAL=('Leo',)
PREFIXES=('K','N','W','AA','AG','KB','KD','KI','VE','VA','G','M','DL','F','VK','ZL','JA','PA','SM')
def spell(s):return ' '.join(DIGITS[int(c)] if c.isdigit() else ITU[ord(c)-65] for c in s)
def atomic_json(p,d):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2));t.replace(p)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True);p.add_argument('--test-manifest',type=Path,required=True)
    p.add_argument('--train-calls-per-voice',type=int,default=64);p.add_argument('--val-calls',type=int,default=48)
    a=p.parse_args();d=readiness()
    if not d:raise RuntimeError('Kitten source unavailable')
    model=load(d['snapshot']);rng=random.Random(582191)
    test=json.loads(a.test_manifest.read_text())['source_plan']
    used={v['call'] for v in test}
    plan=[]
    for split,voices,n in [('train',TRAIN,a.train_calls_per_voice),('validation',VAL,a.val_calls)]:
        for voice in voices:
            for c in ALPHABET:
                plan.append(dict(split=split,voice=voice,kind='isolated',label=c,text=spell(c),speed=round(rng.uniform(.88,1.12),3)))
            for i in range(n):
                while True:
                    if i%2:
                        call=rng.choice(PREFIXES)+rng.choice('0123456789')+''.join(rng.choices(ALPHABET[:26],k=rng.choice((2,3))))
                    else:call=''.join(rng.choices(ALPHABET,k=rng.randint(3,7)))
                    if call not in used:used.add(call);break
                plan.append(dict(split=split,voice=voice,kind='connected',label=call,text=spell(call),speed=round(rng.uniform(.88,1.12),3)))
    # Don't overwrite or reuse existing corpus.
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'audio').mkdir()
    manifest=dict(schema='cantus-natural-nato-v1',model_signature=d['signature'],train_voices=TRAIN,
                  validation_voices=VAL,test_voices=['Bella','Jasper'],sample_rate=SAMPLE_RATE,seed=582191,
                  planned=len(plan),complete=False,source_plan=[],heldout_test=test)
    atomic_json(a.out/'manifest.json',manifest)
    for i,q in enumerate(plan):
        y=np.asarray(model.generate(q['text']+'.',voice=q['voice'],speed=q['speed']),dtype=np.float32).reshape(-1)
        if len(y)<SAMPLE_RATE*.1 or not np.isfinite(y).all() or np.max(abs(y))<.005:raise RuntimeError(f'invalid clip {q}')
        path=a.out/'audio'/f'{i:04d}.wav';tmp=path.with_suffix('.part.wav')
        sf.write(tmp,y,SAMPLE_RATE,subtype='PCM_16');tmp.replace(path)
        manifest['source_plan'].append(dict(**q,path=str(path.resolve()),seconds=len(y)/SAMPLE_RATE))
        atomic_json(a.out/'manifest.json',manifest)
        if (i+1)%20==0:print(i+1,'/',len(plan),q['split'],q['voice'],flush=True)
    manifest['complete']=True;atomic_json(a.out/'manifest.json',manifest)
    print('complete',len(plan),'new clips,',len(test),'held-out test references',flush=True)
if __name__=='__main__':main()
