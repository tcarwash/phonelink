"""Blind, balanced callsign-copy trials, local synthetic TTS and simulated RF."""
import base64, copy, hashlib, inspect, io, json, re, secrets, string, tempfile, threading, time
import copy_schedule
import natural_tts
from datetime import datetime, timezone
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from ab import ROOT, FS, BW, MODES, read_wav, extract, build as base_build, band, rms
from cue import cue_waveform
from ridge_rx import denoise as ridge_denoise
from qrm_rx import cancel as cancel_carriers
from tx_design import TX_MODES,render as render_tx
from layer_tx import LAYER_MODES,render as render_layer
from coded_event import CODE_MODES,render as render_coded
from chirp_event import BUDGETS as CHIRP_BUDGETS,render as render_chirp
CHIRP_MODES={m:f"F1/F2 + {b:.0%} power-switched chirp cues" for m,b in CHIRP_BUDGETS.items()}
from phonelink.espeak import Espeak
from qso_cases import spell, QSO_MODES
from phonelink.callsign_tts import DIGITS
from qso import cw_encode
from copy_channel import apply_iq,QRM_CHANNELS

NAMES={**MODES, **{k:v for k,v in QSO_MODES.items() if k.endswith("_stream")}}
NAMES["cw20"]="CW 20 WPM · human copy"
NAMES["f12_cue"]="F1/F2 + gated consonant residual (experimental)"
MODES_ALLOWED=("cw20","ssb","f2","f2_const","f12_eq","f12_80","f123_eq","f123_70","f12_mux","f2_chirp","f12_cue","f12_eq_stream","f12_80_stream")
RIDGE_BASE=("ssb","f12_eq","f12_80","f12_mux","f12_cue")
RIDGE_MODES=tuple(m+"_ridge" for m in RIDGE_BASE)
NAMES.update({m+"_ridge":NAMES[m]+" · selective RX" for m in RIDGE_BASE})
CANCEL_MODES=tuple(m+"_cancel" for m in RIDGE_BASE)+("f12_eq_cancel_only",)
NAMES.update({m+"_cancel":NAMES[m]+" · QRM cancel + selective RX" for m in RIDGE_BASE})
NAMES["f12_eq_cancel_only"]=NAMES["f12_eq"]+" · QRM cancel only"
NAMES.update(TX_MODES)
NAMES.update(LAYER_MODES)
NAMES.update(CODE_MODES)
NAMES.update(CHIRP_MODES)
MODES_ALLOWED+=RIDGE_MODES+CANCEL_MODES+tuple(TX_MODES)+tuple(LAYER_MODES)+tuple(CODE_MODES)+tuple(CHIRP_MODES)
CHANNELS=("clean","awgn","mpp","mpg","mpd","mps","nvis-d","flutter")+QRM_CHANNELS
LOCK=threading.RLock()
SYNTH_LOCK=threading.Lock()
SESSIONS={}
MODEL=None
MAX_SESSIONS=12
MAX_TRIALS=120
RNG=secrets.SystemRandom()
HISTORY=ROOT/"demo/cantus/copy-history"
CAMPAIGNS=ROOT/"demo/cantus/copy-hypotheses.json"
def revision():
    h=hashlib.sha256()
    for name in ("ab.py","stream.py","recover.py","qso.py","qso_cases.py","copytest.py","copy_schedule.py","cue.py","natural_tts.py","ridge_rx.py","copy_channel.py","qrm_rx.py","tx_design.py","layer_tx.py","coded_texture.py","coded_event.py","chirp_event.py"):
        h.update(Path(__file__).with_name(name).read_bytes())
    cp=ROOT/"demo/cantus/v0-neural/decoder.pt"
    if cp.is_file(): h.update(cp.read_bytes())
    return h.hexdigest()[:16]
REVISION=revision()
CUE_SIGNATURE=hashlib.sha256(Path(__file__).with_name("cue.py").read_bytes()).hexdigest()[:16]
QRM_SIGNATURE=hashlib.sha256(Path(__file__).with_name("copy_channel.py").read_bytes()).hexdigest()[:16]
TX_SIGNATURE=hashlib.sha256(Path(__file__).with_name("tx_design.py").read_bytes()).hexdigest()[:16]
LAYER_SIGNATURE=hashlib.sha256(Path(__file__).with_name("layer_tx.py").read_bytes()+Path(__file__).with_name("tx_design.py").read_bytes()).hexdigest()[:16]
CODE_SIGNATURE=hashlib.sha256(b"".join(Path(__file__).with_name(n).read_bytes() for n in ("coded_texture.py","coded_event.py","layer_tx.py","tx_design.py"))).hexdigest()[:16]

CHIRP_SIGNATURE=hashlib.sha256(Path(__file__).with_name("chirp_event.py").read_bytes()).hexdigest()[:16]

def build(x,mode,features):
    if mode in TX_MODES:return render_tx(x,mode,features)
    if mode in LAYER_MODES:return render_layer(x,mode,features)
    if mode in CODE_MODES:return render_coded(x,mode,features)
    if mode in CHIRP_MODES:return render_chirp(x,mode,features)
    if mode=="f12_cue":return cue_waveform(x,features)
    return base_build(x,mode,features)

def options():
    voices=[dict(id="mixed",label="eSpeak · mixed US/UK"),dict(id="en-us",label="eSpeak · US English"),dict(id="en-gb-x-rp",label="eSpeak · UK English")]
    voices += [dict(id=v,label="KittenTTS · mixed voices" if v=="kitten-mixed" else "KittenTTS · "+v[7:]) for v in natural_tts.choices()]
    return dict(modes=[dict(id=m,label=NAMES[m]) for m in MODES_ALLOWED],voices=voices,channels=CHANNELS,revision=REVISION,max_trials=MAX_TRIALS)

ID_PATTERN=re.compile(r"[0-9]{8}T[0-9]{6}Z-[a-f0-9]{12}")

def now_iso():
    return datetime.now(timezone.utc).isoformat()

def record_path(ident):
    if not isinstance(ident,str) or not ID_PATTERN.fullmatch(ident):
        raise ValueError("Unknown session ID")
    return HISTORY/(ident+".json")

def read_record(ident):
    p=record_path(ident)
    if not p.is_file() or p.is_symlink(): raise ValueError("Unknown session; older unsaved tests cannot be resumed")
    return json.loads(p.read_text())

def public_record(r):
    return {k:v for k,v in r.items() if not k.startswith("_")}

def history():
    rows=[]
    with LOCK:
        if HISTORY.is_dir():
            for p in HISTORY.glob("*.json"):
                try:
                    if not ID_PATTERN.fullmatch(p.stem) or p.is_symlink(): continue
                    r=json.loads(p.read_text())
                    status=r.get("status","complete")
                    entry={k:r[k] for k in ("id","revision","power","voice","total")}
                    entry.update(status=status,answered=r.get("answered",len(r.get("results",[]))),
                                 updated_at=r.get("updated_at",r.get("finished_at")),
                                 finished_at=r.get("finished_at"),
                                 strategy=r.get("strategy","balanced"),
                                 resumable=status=="active" and compatible(r))
                    # Don't disclose answers, mode allocations, or scores in a blind active session.
                    if status!="active": entry["summary"]=r["summary"]
                    rows.append(entry)
                except (OSError,ValueError,KeyError): pass
    return sorted(rows,key=lambda r:r.get("updated_at") or "",reverse=True)[:200]

def history_detail(ident):
    with LOCK:
        r=read_record(ident)
        if r.get("status","complete")=="active":
            raise ValueError("Finish early to reveal results, or resume the blind session")
        return public_record(r)

def write_record(s, status="active"):
    # One atomic checkpoint contains the submitted answers and, while active,
    # the private randomized trial plan. Only sanitized data reaches HTTP.
    r=dict(done=status!="active",id=s["id"],status=status,created_at=s["created_at"],
           updated_at=now_iso(),finished_at=now_iso() if status!="active" else None,
           revision=s["revision"],dsp_signature=s.get("dsp_signature") or (DSP_SIGNATURE if compatible(s) else None),strategy=s.get("strategy","balanced"),cue_signature=s.get("cue_signature"),ridge_signature=s.get("ridge_signature"),cancel_signature=s.get("cancel_signature"),tx_signature=s.get("tx_signature"),layer_signature=s.get("layer_signature"),code_signature=s.get("code_signature"),chirp_signature=s.get("chirp_signature"),qrm_signature=s.get("qrm_signature"),tts_signature=s.get("tts_signature"),
           total=None if s.get("scheduler") else len(s["trials"]),answered=len(s["results"]),
           power=s["power"],voice=s["voice"],spelling=s["spelling"],
           summary=summarize(s["results"]),hypothesis_summary=summarize_hypotheses(s["results"]),results=s["results"])
    if status=="active":
        r["_trials"]=s["trials"]
        r["_audio"]=s["audio"]
        if s.get("scheduler"):r["_scheduler"]=s["scheduler"]
    HISTORY.mkdir(parents=True,exist_ok=True)
    path=record_path(s["id"])
    # Same directory for atomic rename; never leave a partially written JSON.
    with tempfile.NamedTemporaryFile(mode="w",dir=HISTORY,prefix=".copy-",suffix=".tmp",delete=False) as f:
        tmp=Path(f.name)
        try:
            json.dump(r,f,indent=2)
            f.flush()
            import os
            os.fsync(f.fileno())
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    if status!="active": s["finished"]=public_record(r)
    return public_record(r)

def cache_session(ident,s):
    while len(SESSIONS)>=MAX_SESSIONS:
        SESSIONS.pop(min(SESSIONS,key=lambda t:SESSIONS[t]["touched"]))
    SESSIONS[ident]=s

def random_call():
    # Plausible syntax only; no registry lookup or assignment claims.
    prefix=RNG.choice(("K","N","W","AA","AB","AG","KB","KD","KF","KI","VE","VA","G","M","DL","F","VK","ZL","JA","PA","SM"))
    return prefix+RNG.choice("0123456789")+"".join(RNG.choices(string.ascii_uppercase,k=RNG.choice((2,3))))

LETTER_NAMES=("ay","bee","see","dee","ee","eff","gee","aitch","eye","jay","kay","ell","em","en","oh","pee","cue","are","ess","tee","you","vee","double you","ex","why","zee")

def spoken(call,spelling,voice):
    if spelling=="phonetic": return spell(call)
    return ", ".join(DIGITS[int(c)] if c.isdigit() else ("zed" if c=="Z" and voice!="en-us" else LETTER_NAMES[ord(c)-65]) for c in call)

def normalize(s):
    return re.sub(r"[^A-Z0-9?]","",s.upper())

def distance(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nxt=[i]
        for j,y in enumerate(b,1):
            nxt.append(min(row[j]+1,nxt[-1]+1,row[j-1]+(x!=y)))
        row=nxt
    return row[-1]

def create(cfg):
    modes=cfg.get("modes"); conditions=cfg.get("conditions")
    strategy=cfg.get("strategy","balanced")
    if strategy not in ("balanced","random","guided"): raise ValueError("Unknown session strategy")
    repeats=cfg.get("per_cell",2); power=cfg.get("power","peak"); voice=cfg.get("voice","mixed"); spelling=cfg.get("spelling","phonetic")
    if not isinstance(modes,list) or not modes or len(set(modes))!=len(modes) or any(m not in MODES_ALLOWED for m in modes): raise ValueError("Select distinct waveforms")
    if not isinstance(conditions,list) or not conditions or len(conditions)>6: raise ValueError("Select at least one channel condition")
    cond=[]
    for c in conditions:
        if not isinstance(c,dict): raise ValueError("Invalid channel condition")
        ch=c.get("channel"); snr=c.get("snr")
        if ch not in CHANNELS or (ch!="clean" and (type(snr) not in (int,float) or not -20<=snr<=25)): raise ValueError("Invalid channel or SNR")
        pair=(ch,None if ch=="clean" else snr)
        if pair in cond: raise ValueError("Duplicate channel condition")
        cond.append(pair)
    if spelling not in ("phonetic","letters","both"): raise ValueError("Invalid callsign spelling style")
    styles=("phonetic","letters") if spelling=="both" else (spelling,)
    cells=[(m,ch,snr,style) for m in modes for ch,snr in cond for style in (("morse",) if m=="cw20" else styles)]
    if type(repeats)!=int or not 1<=repeats<=12 or (strategy=="balanced" and len(cells)*repeats>MAX_TRIALS): raise ValueError("Choose 1–12 calls per cell and at most 120 trials")
    if power not in ("peak","mean") or voice not in ("mixed","en-us","en-gb-x-rp",*natural_tts.choices()): raise ValueError("Invalid test setting")
    trials=[]; done=set()
    for m,ch,snr,style in cells if strategy=="balanced" else []:
        for i in range(repeats):
            call=random_call()
            while call in done: call=random_call()
            done.add(call)
            speaker=("en-us","en-gb-x-rp")[i%2] if voice=="mixed" else voice
            if voice=="mixed" and repeats%2 and i==repeats-1: speaker=RNG.choice(("en-us","en-gb-x-rp"))
            if voice=="kitten-mixed":
                ks=natural_tts.choices()[1:]
                speaker=ks[i%len(ks)] if repeats>=len(ks) else RNG.choice(ks)
            trials.append(dict(call=call,mode=m,channel=ch,snr=snr,seed=RNG.randrange(2**30),voice=speaker,spelling=style))
    RNG.shuffle(trials)
    now=datetime.now(timezone.utc)
    token=now.strftime("%Y%m%dT%H%M%SZ")+"-"+secrets.token_hex(6)
    with LOCK:
        s=dict(id=token,created_at=now.isoformat(),revision=REVISION,
               trials=trials,results=[],power=power,voice=voice,spelling=spelling,
               strategy=strategy,dsp_signature=DSP_SIGNATURE,cue_signature=CUE_SIGNATURE if any(m in ("f12_cue","f12_cue_ridge","f12_cue_cancel") for m in modes) else None,ridge_signature=RIDGE_SIGNATURE if any(m in RIDGE_MODES or m.endswith("_cancel") for m in modes) else None,cancel_signature=CANCEL_SIGNATURE if any(m in CANCEL_MODES for m in modes) else None,tx_signature=TX_SIGNATURE if any(m in TX_MODES for m in modes) else None,layer_signature=LAYER_SIGNATURE if any(m in LAYER_MODES for m in modes) else None,code_signature=CODE_SIGNATURE if any(m in CODE_MODES for m in modes) else None,chirp_signature=CHIRP_SIGNATURE if any(m in CHIRP_MODES for m in modes) else None,qrm_signature=QRM_SIGNATURE if any(ch in QRM_CHANNELS for ch,_ in cond) else None,tts_signature=natural_tts.signature() if natural_tts.family(voice)=="kitten" else None,scheduler=copy_schedule.make(cells,strategy) if strategy!="balanced" else None,
               touched=time.monotonic(),audio=None)
        write_record(s)
        cache_session(token,s)
    return token

def get_session(token):
    if not isinstance(token,str): raise ValueError("Unknown session ID")
    s=SESSIONS.get(token)
    if s is None:
        r=read_record(token)
        if r.get("status","complete")!="active":
            s=dict(finished=public_record(r),touched=time.monotonic())
        else:
            s=dict(id=r["id"],created_at=r["created_at"],revision=r["revision"],
                   trials=r["_trials"],results=r["results"],power=r["power"],
                   voice=r["voice"],spelling=r["spelling"],audio=r.get("_audio"),touched=time.monotonic(),
                   dsp_signature=r.get("dsp_signature"),cue_signature=r.get("cue_signature"),ridge_signature=r.get("ridge_signature"),cancel_signature=r.get("cancel_signature"),tx_signature=r.get("tx_signature"),layer_signature=r.get("layer_signature"),code_signature=r.get("code_signature"),chirp_signature=r.get("chirp_signature"),qrm_signature=r.get("qrm_signature"),tts_signature=r.get("tts_signature"),strategy=r.get("strategy","balanced"),scheduler=r.get("_scheduler"))
        cache_session(token,s)
    s["touched"]=time.monotonic()
    return s

def synth(trial,power):
    global MODEL
    # eSpeak has global C state; serialize its use and lazy neural model load.
    with SYNTH_LOCK:
        with tempfile.TemporaryDirectory(prefix="cantus-copy-") as d:
            p=Path(d)/"clip.wav"
            engine=Espeak(voice=trial["voice"],rate=168)
            engine.render_wav(spoken(trial["call"],trial["spelling"],trial["voice"]),p,is_phonemes=False)
            x=read_wav(p)
        mode=trial["mode"]; base=mode.replace("_stream","")
        pre,_=cw_encode(trial["call"]) if mode=="cw20" else build(x,base,extract(x))
        tx=band(pre)
        tx/=max(abs(tx))+1e-12 if power=="peak" else rms(tx)
        rx=tx if trial["channel"]=="clean" else apply_iq(tx,FS,trial["channel"],snr_db=trial["snr"],noise_bw_hz=BW,signal_power=1.,seed=trial["seed"])
        audio=band(rx).real
        if mode.endswith("_stream"):
            import torch
            from recover import make_model, VERSION, VARIANTS
            from stream import decoder_benchmark
            if MODEL is None:
                torch.set_num_threads(1)
                ck=torch.load(ROOT/"demo/cantus/v0-neural/decoder.pt",map_location="cpu",weights_only=True)
                if ck["version"]!=VERSION or ck["variants"]!=VARIANTS: raise ValueError("Streaming model version mismatch")
                MODEL=make_model();MODEL.load_state_dict(ck["state"]);MODEL.eval()
            audio,_=decoder_benchmark(audio*.35,MODEL,base)
        gain=min(.16/rms(audio),.95/(max(abs(audio))+1e-10))
        b=io.BytesIO();wavfile.write(b,FS,np.asarray(np.clip(audio*gain,-1,1)*32767,dtype=np.int16))
        return base64.b64encode(b.getvalue()).decode(),len(audio)/FS

def synth_natural(trial,power):
    global MODEL
    with SYNTH_LOCK:
        if trial["mode"]!="cw20":
            with tempfile.TemporaryDirectory(prefix="cantus-kitten-") as d:
                p=Path(d)/"clip.wav"
                natural_tts.render(spoken(trial["call"],trial["spelling"],"en-us"),trial["voice"],p)
                x=read_wav(p)
        mode=trial["mode"]; base=mode.replace("_stream","")
        pre,_=cw_encode(trial["call"]) if mode=="cw20" else build(x,base,extract(x))
        tx=band(pre)
        tx/=max(abs(tx))+1e-12 if power=="peak" else rms(tx)
        rx=tx if trial["channel"]=="clean" else apply_iq(tx,FS,trial["channel"],snr_db=trial["snr"],noise_bw_hz=BW,signal_power=1.,seed=trial["seed"])
        audio=band(rx).real
        if mode.endswith("_stream"):
            import torch
            from recover import make_model, VERSION, VARIANTS
            from stream import decoder_benchmark
            if MODEL is None:
                torch.set_num_threads(1)
                ck=torch.load(ROOT/"demo/cantus/v0-neural/decoder.pt",map_location="cpu",weights_only=True)
                if ck["version"]!=VERSION or ck["variants"]!=VARIANTS: raise ValueError("Streaming model version mismatch")
                MODEL=make_model();MODEL.load_state_dict(ck["state"]);MODEL.eval()
            audio,_=decoder_benchmark(audio*.35,MODEL,base)
        gain=min(.16/rms(audio),.95/(max(abs(audio))+1e-10))
        b=io.BytesIO();wavfile.write(b,FS,np.asarray(np.clip(audio*gain,-1,1)*32767,dtype=np.int16))
        return base64.b64encode(b.getvalue()).decode(),len(audio)/FS


def synth_ridge(trial,power):
    """Same transmitted waveform and channel as raw copy; RX mask only."""
    with SYNTH_LOCK:
        with tempfile.TemporaryDirectory(prefix="cantus-ridge-") as d:
            p=Path(d)/"clip.wav"
            if natural_tts.family(trial["voice"])=="kitten":
                natural_tts.render(spoken(trial["call"],trial["spelling"],"en-us"),trial["voice"],p)
            else:
                engine=Espeak(voice=trial["voice"],rate=168)
                engine.render_wav(spoken(trial["call"],trial["spelling"],trial["voice"]),p,is_phonemes=False)
            x=read_wav(p)
        base=trial["mode"].removesuffix("_ridge")
        pre,_=build(x,base,extract(x))
        tx=band(pre)
        tx/=max(abs(tx))+1e-12 if power=="peak" else rms(tx)
        rx=tx if trial["channel"]=="clean" else apply_iq(tx,FS,trial["channel"],snr_db=trial["snr"],noise_bw_hz=BW,signal_power=1.,seed=trial["seed"])
        audio=ridge_denoise(band(rx).real)
        gain=min(.16/rms(audio),.95/(max(abs(audio))+1e-10))
        b=io.BytesIO();wavfile.write(b,FS,np.asarray(np.clip(audio*gain,-1,1)*32767,dtype=np.int16))
        return base64.b64encode(b.getvalue()).decode(),len(audio)/FS

RIDGE_SIGNATURE=hashlib.sha256(Path(__file__).with_name("ridge_rx.py").read_bytes()+inspect.getsource(synth_ridge).encode()).hexdigest()[:16]

def synth_cancel(trial,power):
    """Voice-only QRM cancellation, optionally followed by the selective receiver."""
    with SYNTH_LOCK:
        with tempfile.TemporaryDirectory(prefix="cantus-cancel-") as d:
            p=Path(d)/"clip.wav"
            if natural_tts.family(trial["voice"])=="kitten":
                natural_tts.render(spoken(trial["call"],trial["spelling"],"en-us"),trial["voice"],p)
            else:
                engine=Espeak(voice=trial["voice"],rate=168)
                engine.render_wav(spoken(trial["call"],trial["spelling"],trial["voice"]),p,is_phonemes=False)
            x=read_wav(p)
        base=trial["mode"].removesuffix("_only").removesuffix("_cancel")
        pre,_=build(x,base,extract(x))
        tx=band(pre)
        tx/=max(abs(tx))+1e-12 if power=="peak" else rms(tx)
        rx=tx if trial["channel"]=="clean" else apply_iq(tx,FS,trial["channel"],snr_db=trial["snr"],noise_bw_hz=BW,signal_power=1.,seed=trial["seed"])
        audio=cancel_carriers(band(rx).real)
        if not trial["mode"].endswith("_only"): audio=ridge_denoise(audio)
        gain=min(.16/rms(audio),.95/(max(abs(audio))+1e-10))
        b=io.BytesIO();wavfile.write(b,FS,np.asarray(np.clip(audio*gain,-1,1)*32767,dtype=np.int16))
        return base64.b64encode(b.getvalue()).decode(),len(audio)/FS

CANCEL_SIGNATURE=hashlib.sha256(Path(__file__).with_name("qrm_rx.py").read_bytes()+inspect.getsource(synth_cancel).encode()).hexdigest()[:16]

def waveform_signature():
    h=hashlib.sha256()
    for n in ("ab.py","stream.py","recover.py","qso.py","qso_cases.py"):
        h.update(Path(__file__).with_name(n).read_bytes())
    cp=ROOT/"demo/cantus/v0-neural/decoder.pt"
    h.update(cp.read_bytes() if cp.is_file() else b"missing checkpoint")
    for fn in (spoken,synth):h.update(inspect.getsource(fn).encode())
    h.update(repr(LETTER_NAMES).encode())
    return h.hexdigest()[:16]

DSP_SIGNATURE=waveform_signature()
# The immediately prior autosave build has byte-identical waveform generation.
# Never resume older DSP revisions merely because their scheduler is compatible.
def compatible(r):
    if r.get("cue_signature") not in (None,CUE_SIGNATURE):return False
    if r.get("ridge_signature") not in (None,RIDGE_SIGNATURE):return False
    if r.get("qrm_signature") not in (None,QRM_SIGNATURE):return False
    if r.get("cancel_signature") not in (None,CANCEL_SIGNATURE):return False
    if r.get("tx_signature") not in (None,TX_SIGNATURE):return False
    if r.get("layer_signature") not in (None,LAYER_SIGNATURE):return False
    if r.get("code_signature") not in (None,CODE_SIGNATURE):return False
    if r.get("chirp_signature") not in (None,CHIRP_SIGNATURE):return False
    if natural_tts.family(r.get("voice"))=="kitten" and (not natural_tts.signature() or r.get("tts_signature")!=natural_tts.signature()):return False
    return (r["revision"]==REVISION or r.get("dsp_signature")==DSP_SIGNATURE or
            (r["revision"]=="740329093eb1711c" and DSP_SIGNATURE=="aa7cb85da95e5a5e"))

def extend_session(s):
    # Exactly one upcoming item is generated and persisted. The private bag
    # and pending comparison block survive a restart.
    before=copy.deepcopy(s["scheduler"])
    a=copy_schedule.next_arm(s["scheduler"],RNG,s["power"],CAMPAIGNS,HISTORY,compatible,natural_tts.family(s["voice"]))
    used={r["call"] for r in s["trials"]}
    call=random_call()
    while call in used:call=random_call()
    speaker=a.pop("block_voice") if s["voice"]=="mixed" else s["voice"]
    a.pop("block_voice",None)
    if s["voice"]=="kitten-mixed":
        state=s["scheduler"]
        if state.get("kitten_block")!=a["block"]:
            state["kitten_block"]=a["block"]
            state["kitten_voice"]=RNG.choice(natural_tts.choices()[1:])
        speaker=state["kitten_voice"]
    s["trials"].append(dict(**a,call=call,voice=speaker,seed=RNG.randrange(2**30)))
    try:write_record(s)
    except Exception:
        s["trials"].pop();s["scheduler"]=before
        raise

def current(token):
    with LOCK:
        s=get_session(token)
        if "finished" in s: return s["finished"]
        i=len(s["results"])
        if not compatible(s): raise ValueError("DSP revision changed; finish early to keep this session's results")
        if i==len(s["trials"]):
            if not s.get("scheduler"):return finish(s)
            extend_session(s)
        trial=s["trials"][i];power=s["power"]; cached=s["audio"]
    if cached is None:
        audio,seconds=(synth_cancel if trial["mode"] in CANCEL_MODES else synth_ridge if trial["mode"] in RIDGE_MODES else synth_natural if natural_tts.family(trial["voice"])=="kitten" else synth)(trial,power)
        with LOCK:
            s=get_session(token)
            if "finished" in s: return s["finished"]
            if len(s["results"])!=i: raise ValueError("Trial already advanced")
            if s["audio"] is None:
                s["audio"]=(audio,seconds)
                try: write_record(s)
                except Exception:
                    s["audio"]=None
                    raise
            else:
                audio,seconds=s["audio"]
    else: audio,seconds=cached
    return dict(token=token,index=i+1,total=None if s.get("scheduler") else len(s["trials"]),strategy=s.get("strategy","balanced"),revision=s["revision"],wav_base64=audio,seconds=seconds)

def submit(cfg):
    token=cfg.get("token")
    with LOCK:
        s=get_session(token)
        if "finished" in s: return s["finished"]
        i=len(s["results"])
        if not compatible(s): raise ValueError("DSP revision changed; finish early to keep this session's results")
        if i==len(s["trials"]):
            if not s.get("scheduler"):return finish(s)
            raise ValueError("Trial already submitted; reload current clip")
        if cfg.get("index")!=i+1 or s["audio"] is None: raise ValueError("Stale trial; reload current clip")
        answer=cfg.get("answer",""); plays=cfg.get("plays",0); complete=cfg.get("completed",0); elapsed=cfg.get("elapsed_s",0)
        if not isinstance(answer,str) or len(answer)>80 or type(plays)!=int or type(complete)!=int or not 0<=complete<=plays<=500 or type(elapsed) not in (int,float) or not 0<=elapsed<=86400: raise ValueError("Invalid response")
        speechlike=cfg.get("speechlike")
        if speechlike is not None and (type(speechlike)!=int or not 1<=speechlike<=3): raise ValueError("Invalid speech-likeness rating")
        trial=s["trials"][i]; norm=normalize(answer)
        result=dict(**trial,answer=answer,normalized=norm,correct=norm==trial["call"],char_errors=distance(trial["call"],norm),ref_chars=len(trial["call"]),plays=plays,repeats=max(plays-1,0),completed_plays=complete,elapsed_s=round(elapsed,2),airtime_s=round(s["audio"][1],3))
        if speechlike is not None:result["speechlike"]=speechlike
        s["results"].append(result)
        previous_audio=s["audio"]; s["audio"]=None
        # Checkpoint before generating the next clip or responding. If disk
        # write fails, retain this trial so the client can try submitting again.
        try:
            if not s.get("scheduler") and len(s["results"])==len(s["trials"]): return finish(s)
            write_record(s)
        except Exception:
            s["results"].pop();s["audio"]=previous_audio
            raise
    return current(token)

def summarize(results):
    cells=defaultdict(list)
    for r in results: cells[(r["mode"],r["channel"],r["snr"],r["spelling"])].append(r)
    summary=[]
    for (mode,ch,snr,style),rs in sorted(cells.items(),key=lambda kv:(kv[0][0],kv[0][1],kv[0][2] or 0,kv[0][3])):
        n=len(rs); ok=[r for r in rs if r["correct"]]
        ratings=[r["speechlike"] for r in rs if r.get("speechlike") in (1,2,3)]
        summary.append(dict(mode=mode,channel=ch,snr=snr,spelling=style,n=n,correct=len(ok),accuracy=len(ok)/n,first_play_correct=sum(r["correct"] and r["plays"]==1 for r in rs),cer=sum(r["char_errors"] for r in rs)/sum(r["ref_chars"] for r in rs),mean_plays=sum(r["plays"] for r in rs)/n,mean_plays_correct=sum(r["plays"] for r in ok)/len(ok) if ok else None,mean_airtime_s=sum(r["airtime_s"] for r in rs)/n,speechlike_n=len(ratings),speechlike_count=ratings.count(3),speechlike_counts=[ratings.count(v) for v in (1,2,3)]))
    return summary

def summarize_hypotheses(results):
    groups=defaultdict(list)
    for r in results:
        if r.get("hypothesis") and r["hypothesis"]!="random":
            groups[(r["hypothesis"],r["hypothesis_label"])].append(r)
    return [dict(hypothesis=ident,label=label,total=len(rs),arms=summarize(rs)) for (ident,label),rs in sorted(groups.items())]

def finish(s):
    if "finished" in s: return s["finished"]
    status="complete" if s.get("scheduler") or len(s["results"])==len(s["trials"]) else "partial"
    result=write_record(s,status)
    s["audio"]=None
    return result

def route(path,cfg):
    if path=="/api/copy/start": return current(create(cfg))
    if path=="/api/copy/next": return submit(cfg)
    if path=="/api/copy/current": return current(cfg.get("token"))
    if path=="/api/copy/finish":
        with LOCK: return finish(get_session(cfg.get("token")))
    raise ValueError("Unknown trial endpoint")
