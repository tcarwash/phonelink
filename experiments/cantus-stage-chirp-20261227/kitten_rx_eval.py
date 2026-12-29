"""Cross-engine transfer benchmark: no Kitten training or known word boundaries."""
import argparse,json,os,random,subprocess
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from ab import read_wav,extract,band,FS
from phonetic_rx import MODES_RX,TokenRx,modulate,rx_audio,features_rx,evaluate,summarize
from qso_cases import spell
import natural_tts

WORKER=r"""
import json,sys
from pathlib import Path
import numpy as np,soundfile as sf
from natural_tts import readiness,load,SAMPLE_RATE
d=readiness();m=load(d["snapshot"])
for x in json.load(sys.stdin):
    y=m.generate(x["text"]+".",voice=x["voice"])
    if not len(y) or not np.isfinite(y).all():raise RuntimeError("Invalid source")
    sf.write(x["path"],y,SAMPLE_RATE,subtype="PCM_16")
"""
CONDS=(("clean",None,"peak"),("awgn",5,"peak"),("awgn",0,"peak"),("awgn",5,"mean"),("awgn",0,"mean"))

def main():
    p=argparse.ArgumentParser(); p.add_argument("--checkpoint",required=True,type=Path)
    p.add_argument("--manifest",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=False);(a.out/"source").mkdir()
    d=natural_tts.readiness();assert d
    manifest=json.loads(a.manifest.read_text());calls=manifest["heldout_voice"]
    plan=[dict(call=c,voice=v,text=spell(c),path=str(a.out.resolve()/"source"/f"{v}-{i:03}.wav"))
          for v in ("Bella","Jasper") for i,c in enumerate(calls)]
    (a.out/"manifest.json").write_text(json.dumps(dict(model=d["model_id"],model_signature=d["signature"],source_plan=plan,conditions=CONDS,checkpoint=str(a.checkpoint)),indent=2))
    env=dict(os.environ,PYTHONPATH=str(natural_tts.CHECKOUT)+os.pathsep+str(Path(__file__).parent.resolve()),HF_HUB_OFFLINE="1",OMP_NUM_THREADS="2")
    r=subprocess.run([str(natural_tts.PYTHON),"-c",WORKER],input=json.dumps(plan),text=True,capture_output=True,env=env,timeout=100,check=True)
    print("source clips",len(plan),flush=True)
    rng=random.Random(2185);items=[]
    for i,x in enumerate(plan):
        sig=read_wav(x["path"]);f=extract(sig)
        for mode in MODES_RX:
            tx=band(modulate(sig,f,mode)[0])
            for ch in CONDS:
                seed=rng.randrange(2**30)
                y=rx_audio(tx,ch,seed)
                items.append((features_rx(y,mode),dict(call=x["call"],voice=x["voice"],mode=mode,channel=ch[0],snr=ch[1],power=ch[2],airtime_s=len(sig)/FS,seed=seed)))
        if (i+1)%12==0:print("modulated source",i+1,"/",len(plan),flush=True)
    torch.set_num_threads(3);m=TokenRx();m.load_state_dict(torch.load(a.checkpoint,map_location="cpu",weights_only=True)["model"])
    rs=evaluate(m,items)
    (a.out/"results.json").write_text(json.dumps(rs,indent=2))
    (a.out/"summary.json").write_text(json.dumps(summarize(rs),indent=2))
    print("all",sum(x["correct"] for x in rs),len(rs),"CER",sum(x["char_errors"] for x in rs)/sum(x["ref_chars"] for x in rs),flush=True)
    for voice in ("Bella","Jasper"):
        for mode in MODES_RX:
            rows=[x for x in rs if x["voice"]==voice and x["mode"]==mode and x["channel"]=="clean"]
            print(voice,mode,sum(x["correct"] for x in rows),len(rows),"CER",round(sum(x["char_errors"] for x in rows)/sum(x["ref_chars"] for x in rows),3),"mean airtime",round(np.mean([x["airtime_s"] for x in rows]),2),flush=True)
if __name__=="__main__":main()
