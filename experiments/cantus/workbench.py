#!/usr/bin/env python3
"""LAN-only Cantus research bench. No radio access or private speech uploads."""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import mimetypes
import os
from pathlib import Path
import re
import threading
import subprocess
import time
from urllib.parse import urlparse, parse_qs, urlencode

import numpy as np
from scipy.io import wavfile
from ab import ROOT, FS, BW, MODES, WEIGHTS, read_wav, extract, build, interp, osc, band, rms, metrics, decode_chirps
from rfsim import apply_iq, PROFILES
from qso_cases import CASES, QSO_MODES
from qso import CORPUS, cw_encode, cw_decode
from qso_fields import evaluate_fields
import copytest

HERE=Path(__file__).resolve().parent
DEMO=ROOT/"demo/cantus"
SRC=ROOT/"demo/open_speech/vctk/wav"
REFS=json.loads((ROOT/"demo/vctk_refs.json").read_text())
REFS={k:v for k,v in REFS.items() if (SRC/(k+".wav")).is_file()}
SOURCES={k:SRC/(k+".wav") for k in REFS}
for k,c in CASES.items():
    if (CORPUS/(k+".wav")).is_file():
        REFS[k]=c["speech"]; SOURCES[k]=CORPUS/(k+".wav")
PROFILES_ALLOWED=["clean","awgn","mpg","mpp","mpd","mps","nvis-d","flutter"]
GATE=threading.BoundedSemaphore(2)
ASR_GATE=threading.Lock()
SAFE=re.compile(r"^[a-zA-Z0-9_-]{1,80}$")
RENDER_MODES=dict(MODES,custom="Custom F1/F2/F3 power allocation",cw20=QSO_MODES["cw20"])
MODE_NAMES=dict(RENDER_MODES,**QSO_MODES)

def load_json(p,default=None):
    try: return json.loads(p.read_text())
    except (OSError,ValueError): return default

def run_data(name):
    """Catalog only public test-corpus outputs, never arbitrary host files."""
    if not SAFE.fullmatch(name): return None
    root=(DEMO/name).resolve()
    if root.parent!=DEMO.resolve(): return None
    items=load_json(root/"items.json",[])
    if not isinstance(items,list) or not items: return None
    found={}
    for r in items:
        if not isinstance(r,dict) or r.get("clip") not in REFS or r.get("mode") not in MODE_NAMES: return None
        ident=r.get("id","")
        if not isinstance(ident,str) or not re.fullmatch(r"[a-zA-Z0-9_.+-]{1,220}",ident): return None
        p=Path(r.get("wav","")).resolve()
        if p.parent!=(root/"wav").resolve() or (root/"wav").resolve().parent!=root or p.suffix!=".wav" or not p.is_file(): return None
        found[ident]=(r,p)
    return root,found

def catalog():
    runs=[]
    for p in sorted(DEMO.iterdir()) if DEMO.is_dir() else []:
        if not p.is_dir(): continue
        data=run_data(p.name)
        if not data: continue
        root,found=data
        scored=load_json(root/"scored.json",[])
        score={r["id"]:r for r in scored if isinstance(r,dict) and "id" in r}
        rows=[]
        for ident,(r,path) in found.items():
            row={k:v for k,v in r.items() if k not in ("wav","ref")}
            row["audio"]="/api/audio?"+urlencode(dict(run=p.name,id=ident))
            if ident in score:
                row.update({k:score[ident].get(k) for k in ("hyp","word_errors","ref_words","char_errors","ref_chars","blank","field_results","full_exchange")})
            rows.append(row)
        report=load_json(root/"report.json",[])
        timing=load_json(root/"timing.json",[])
        runs.append(dict(name=p.name,count=len(rows),items=rows,report=report,timing=timing))
    return dict(modes=MODE_NAMES,render_modes=RENDER_MODES,clips=[dict(id=k,ref=v,source="/api/source?clip="+k,kind=CASES[k]["kind"] if k in CASES else "speech",fields=list(CASES[k]["fields"]) if k in CASES else []) for k,v in REFS.items()],
                runs=runs,profiles=PROFILES_ALLOWED,sample_rate=FS,snr_ref_bw_hz=BW)

def new_render(config):
    clip=config.get("clip")
    mode=config.get("mode")
    profile=config.get("profile","clean")
    if clip not in REFS or mode not in RENDER_MODES or profile not in PROFILES_ALLOWED: raise ValueError("Unknown clip, waveform, or channel")
    snr=float(config.get("snr",0))
    seed=int(config.get("seed",7))
    if not np.isfinite(snr) or not -20<=snr<=25 or not 0<=seed<=2**30: raise ValueError("SNR or seed out of range")
    power=config.get("power_reference","mean")
    if power not in ("mean","peak"): raise ValueError("Unknown power reference")
    if mode=="cw20" and clip not in CASES: raise ValueError("CW reference requires a QSO fixture")
    x=read_wav(SOURCES[clip])
    if len(x)>FS*25: raise ValueError("Clip is too long")
    features=extract(x)
    start=time.perf_counter()
    dit=None
    if mode=="cw20":
        z,dit=cw_encode(CASES[clip]["cw"]);symbols=[];weights=np.array([])
    elif mode=="custom":
        weights=np.asarray(config.get("weights",[20,70,10]),dtype=float)
        if weights.shape!=(3,) or not np.isfinite(weights).all() or (weights<0).any() or not 0<weights.sum()<=300: raise ValueError("Invalid formant power weights")
        weights=weights/weights.sum()
        t,f,e,active,fric,cls=features
        amp=interp(t,e,len(x))
        z=amp*sum(np.sqrt(w)*osc(interp(t,f[:,i],len(x))) for i,w in enumerate(weights) if w>0)
        symbols=[]
    else:
        z,symbols=build(x,mode,features)
        weights=np.array(WEIGHTS.get(mode,[]))
    raw=metrics(z)
    tx=band(z)
    retained=float(np.mean(abs(tx)**2)/max(np.mean(abs(z)**2),1e-20))
    tx=tx/(rms(tx) if power=="mean" else max(abs(tx))+1e-12)
    rx=tx if profile=="clean" else apply_iq(tx,FS,profile,snr_db=snr,noise_bw_hz=BW,signal_power=1.,seed=seed)
    rx=band(rx)
    sym=decode_chirps(rx,symbols) if mode=="f2_chirp" else None
    y=rx.real
    gain=float(min(.16/rms(y),.95/(max(abs(y))+1e-10)))
    buf=io.BytesIO()
    wavfile.write(buf,FS,np.asarray(np.clip(y*gain,-1,1)*32767,dtype=np.int16))
    result=dict(clip=clip,mode=mode,condition=profile,snr_db=None if profile=="clean" else snr,seed=seed,
                airtime_s=len(tx)/FS,prefilter=raw,tx=metrics(tx),fraction_power_retained=retained,snr_reference=("equal PEP" if power=="peak" else "equal mean IQ power")+" / 2400 Hz",tx_mean_iq_power=float(np.mean(abs(tx)**2)),
                playback_gain=gain,chirps=sym,weights=weights.tolist(),render_ms=round((time.perf_counter()-start)*1000,1))
    wav=buf.getvalue()
    if clip in CASES:
        result.update(kind=CASES[clip]["kind"],expected_fields=CASES[clip]["fields"],speech_ref=CASES[clip]["speech"])
    if dit:
        from score import score_text
        hyp=cw_decode(rx,dit); result.update(hyp=hyp,**score_text(CASES[clip]["cw"],hyp),decoder="cw-known-clock")
    elif config.get("score") is True:
        from score import score_text
        begin=time.perf_counter()
        try:
            with ASR_GATE:
                output=subprocess.run([str(ROOT/".voice-venv/bin/python"),str(HERE/"workbench_asr.py")],
                                      input=wav,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                                      cwd=ROOT,timeout=45,check=True)
            hyp=json.loads(output.stdout)["hyp"]
            result.update(hyp=hyp,**score_text(REFS[clip],hyp))
            result["asr_ms"]=round((time.perf_counter()-begin)*1000,1)
        except (OSError,subprocess.SubprocessError,ValueError,KeyError):
            result["asr_error"]="Local recognizer unavailable or timed out"
    if clip in CASES and "hyp" in result:
        fields=evaluate_fields(result["hyp"],CASES[clip]["fields"]);result.update(field_results=fields,full_exchange=all(x["status"]=="correct" for x in fields.values()))
    return dict(item=result,wav_base64=base64.b64encode(wav).decode("ascii"))

class Handler(BaseHTTPRequestHandler):
    server_version="Cantus/0.1"
    def setup(self):
        self.request.settimeout(15)
        super().setup()
    def send(self,data,ctype="application/json",status=200,extra=None,head=False):
        if not isinstance(data,bytes): data=json.dumps(data,allow_nan=False,separators=(",",":")).encode()
        self.send_response(status)
        self.send_header("Content-Type",ctype)
        self.send_header("Content-Length",str(len(data)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Referrer-Policy","no-referrer")
        self.send_header("X-Frame-Options","DENY")
        self.send_header("Content-Security-Policy",(extra or {}).get("Content-Security-Policy","default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self'; media-src 'self' blob:; connect-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'"))
        if extra:
            for k,v in extra.items():
                if k!="Content-Security-Policy": self.send_header(k,v)
        self.end_headers()
        if not head: self.wfile.write(data)
    def error(self,status,msg,head=False): self.send(dict(error=msg),status=status,head=head)
    def file(self,p,ctype,head=False,ranges=False,extra=None):
        data=p.read_bytes()
        if not ranges: return self.send(data,ctype,extra=extra,head=head)
        extra=dict(extra or {}); extra["Accept-Ranges"]="bytes"
        hdr=self.headers.get("Range")
        if hdr:
            m=re.fullmatch(r"bytes=(\d*)-(\d*)",hdr)
            if not m: return self.error(416,"Unsupported range",head)
            if m[1]:
                a=int(m[1]); b=min(int(m[2]) if m[2] else len(data)-1,len(data)-1)
            else:
                a=max(0,len(data)-int(m[2] or 0)); b=len(data)-1
            if a>b or a>=len(data): return self.error(416,"Range not satisfiable",head)
            extra["Content-Range"]=f"bytes {a}-{b}/{len(data)}"
            return self.send(data[a:b+1],ctype,206,extra,head)
        return self.send(data,ctype,extra=extra,head=head)
    def get(self,head=False):
        u=urlparse(self.path); q=parse_qs(u.query); path=u.path
        try:
            if path=="/": return self.file(HERE/"workbench.html","text/html; charset=utf-8",head)
            if path=="/ui.js": return self.file(HERE/"workbench.js","application/javascript; charset=utf-8",head)
            if path=="/copy.js": return self.file(HERE/"copytest.js","application/javascript; charset=utf-8",head)
            if path=="/ui.css": return self.file(HERE/"workbench.css","text/css; charset=utf-8",head)
            if path=="/health": return self.send(dict(ok=True,service="cantus"),head=head)
            if path=="/api/catalog": return self.send(catalog(),head=head)
            if path=="/api/copy/options": return self.send(copytest.options(),head=head)
            if path=="/api/copy/history": return self.send(copytest.history(),head=head)
            if path=="/api/copy/result": return self.send(copytest.history_detail(q.get("id",[""])[0]),head=head)
            if path=="/api/sets":
                sets_dir=DEMO/"sets"; out=[]
                if sets_dir.is_dir():
                    for p in sorted(sets_dir.iterdir()):
                        idx=p/"index.html"
                        if p.is_dir() and idx.is_file() and re.fullmatch(r"[A-Za-z0-9._-]+",p.name):
                            meta=json.loads((p/"manifest.json").read_text()) if (p/"manifest.json").is_file() else {}
                            out.append(dict(name=p.name,title=meta.get("title",p.name),trials=len(meta.get("trials",[])),url=f"/sets/{p.name}/"))
                return self.send(out,head=head)
            if path.startswith("/sets/"):
                m=re.fullmatch(r"/sets/([A-Za-z0-9._-]+)(?:/|/index\.html)?",path)
                if not m: return self.error(404,"Not found",head)
                target=DEMO/"sets"/m[1]/"index.html"
                if not target.is_file(): return self.error(404,"Test set not found",head)
                return self.file(target,"text/html; charset=utf-8",head,extra={"Content-Security-Policy":"default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; media-src 'self' blob: data:; connect-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'"})
            if path=="/api/audio":
                data=run_data(q.get("run",[""])[0])
                item=data[1].get(q.get("id",[""])[0]) if data else None
                if not item: return self.error(404,"Sample not found",head)
                return self.file(item[1],"audio/wav",head,True)
            if path=="/api/source":
                clip=q.get("clip",[""])[0]
                if clip not in REFS: return self.error(404,"Source not found",head)
                return self.file(SOURCES[clip],"audio/wav",head,True)
            return self.error(404,"Not found",head)
        except (ValueError,OSError) as e: return self.error(500,"Could not load requested resource",head)
    def do_GET(self): self.get()
    def do_HEAD(self): self.get(True)
    def do_POST(self):
        path=urlparse(self.path).path
        if path not in ("/api/render","/api/copy/start","/api/copy/next","/api/copy/current","/api/copy/finish","/api/sets/save"): return self.error(404,"Not found")
        if self.headers.get("Sec-Fetch-Site")=="cross-site": return self.error(403,"Cross-site request rejected")
        if self.headers.get("Content-Type","").split(";")[0]!="application/json": return self.error(415,"JSON required")
        try: length=int(self.headers.get("Content-Length","0"))
        except ValueError: return self.error(400,"Bad length")
        max_len=1_000_000 if path=="/api/sets/save" else 4096
        if not 1<=length<=max_len: return self.error(413,"Request too large")
        if not GATE.acquire(blocking=False): return self.error(429,"Render lab busy; retry shortly")
        try:
            cfg=json.loads(self.rfile.read(length))
            if not isinstance(cfg,dict): return self.error(400,"Expected object")
            if path=="/api/sets/save":
                name=str(cfg.get("set_name",""))
                if not re.fullmatch(r"[A-Za-z0-9._-]+",name): return self.error(400,"Invalid set name")
                out_dir=DEMO/"sets"/name/"results"
                out_dir.mkdir(parents=True,exist_ok=True)
                stamp=time.strftime("%Y%m%dT%H%M%SZ",time.gmtime())
                p=out_dir/f"{stamp}-{os.urandom(3).hex()}.json"
                p.write_text(json.dumps(cfg,indent=2))
                return self.send(dict(ok=True,path=str(p.relative_to(ROOT)),file=p.name))
            self.send(copytest.route(path,cfg) if path.startswith("/api/copy/") else new_render(cfg))
        except (ValueError,TypeError,OverflowError,KeyError) as e: self.error(400,str(e))
        except Exception: self.error(500,"Rendering failed")
        finally: GATE.release()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--host",default="127.0.0.1")
    p.add_argument("--port",type=int,default=8794)
    args=p.parse_args()
    server=ThreadingHTTPServer((args.host,args.port),Handler)
    print(f"Cantus workbench listening on {args.host}:{args.port}",flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()

if __name__=="__main__": main()
