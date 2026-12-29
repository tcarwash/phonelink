"""Local, optional KittenTTS source; no network in workbench rendering."""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
CHECKOUT=Path("/storage5/dev/KittenTTS")
PYTHON=ROOT/".cantus-tts-venv/bin/python"
MODEL_ID="KittenML/kitten-tts-nano-0.8-int8"
MARKER=ROOT/"demo/cantus/kitten-source.json"
CACHE=Path.home()/".cache/huggingface/hub/models--KittenML--kitten-tts-nano-0.8-int8"
SAMPLE_RATE=24000

def readiness():
    try:
        d=json.loads(MARKER.read_text())
        if d["model_id"]!=MODEL_ID or not PYTHON.is_file() or not Path(d["snapshot"]).is_dir():return None
        if not d["voices"] or not d["signature"]:return None
        return d
    except (OSError,ValueError,KeyError,TypeError):return None

def family(voice):
    return "kitten" if isinstance(voice,str) and (voice=="kitten-mixed" or voice.startswith("kitten:")) else "espeak"

def choices():
    d=readiness()
    if not d:return []
    return ["kitten-mixed"]+["kitten:"+v for v in d["voices"]]

def signature():
    d=readiness()
    return d["signature"] if d else None

def render(text,voice,path):
    d=readiness()
    if not d or not voice.startswith("kitten:") or voice[7:] not in d["voices"]:
        raise ValueError("KittenTTS source unavailable")
    env=dict(os.environ,PYTHONPATH=str(CHECKOUT),HF_HUB_OFFLINE="1",OMP_NUM_THREADS="2")
    p=subprocess.run([str(PYTHON),str(Path(__file__).resolve()),"render",str(path),voice[7:]],
                     input=json.dumps({"text":text}),text=True,capture_output=True,env=env,timeout=40)
    if p.returncode or not Path(path).is_file():
        raise RuntimeError("KittenTTS rendering failed: "+p.stderr[-300:])

def load(snapshot):
    from kittenml import KittenTTS
    return KittenTTS(str(snapshot),backend="cpu")

def probe():
    import numpy as np
    import time
    snapshots=[x for x in (CACHE/"snapshots").iterdir() if (x/"config.json").is_file() and (x/"voices.npz").is_file() and (x/"kitten_tts_nano_v0_8.onnx").is_file()]
    if not snapshots:raise RuntimeError("Model weights not cached")
    snapshot=max(snapshots,key=lambda p:p.stat().st_mtime)
    model=load(snapshot); voices=list(model.available_voices)
    durations={}
    for voice in voices:
        st=time.monotonic()
        audio=model.generate("Alfa Golf seven Sierra Uniform.",voice=voice)
        if len(audio)<SAMPLE_RATE or not np.isfinite(audio).all() or np.max(abs(audio))<.01:raise RuntimeError("Invalid test audio")
        durations[voice]=[round(len(audio)/SAMPLE_RATE,3),round(time.monotonic()-st,3)]
    h=hashlib.sha256()
    for f in ("config.json","voices.npz","kitten_tts_nano_v0_8.onnx"):
        h.update((snapshot/f).read_bytes())
    commit=subprocess.check_output(["git","-C",str(CHECKOUT),"rev-parse","HEAD"],text=True).strip()
    h.update(commit.encode())
    d=dict(model_id=MODEL_ID,snapshot=str(snapshot),revision=snapshot.name,checkout_revision=commit,signature=h.hexdigest()[:16],voices=voices,sample_rate=SAMPLE_RATE,probe_seconds=durations)
    MARKER.parent.mkdir(parents=True,exist_ok=True);p=MARKER.with_suffix(".tmp");p.write_text(json.dumps(d,indent=2));p.replace(MARKER)
    print(json.dumps(d,indent=2))

def main():
    a=argparse.ArgumentParser();a.add_argument("action",choices=["probe","render"]);a.add_argument("path",nargs="?");a.add_argument("voice",nargs="?")
    cfg=a.parse_args()
    if cfg.action=="probe":return probe()
    import numpy as np
    import soundfile as sf
    d=readiness()
    if not d or cfg.voice not in d["voices"]:raise ValueError("Unknown local KittenTTS voice")
    text=json.load(sys.stdin)["text"]
    if not isinstance(text,str) or not 1<=len(text)<=500:raise ValueError("Invalid speech text")
    model=load(d["snapshot"])
    audio=model.generate(text if text.endswith(".") else text+".",voice=cfg.voice)
    if not len(audio) or not np.isfinite(audio).all():raise ValueError("Invalid generated audio")
    sf.write(cfg.path,audio,SAMPLE_RATE,subtype="PCM_16")
if __name__=="__main__": main()
