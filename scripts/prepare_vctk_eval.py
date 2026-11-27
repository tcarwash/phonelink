#!/usr/bin/env python3
"""Fetch a small, licensed multi-speaker VCTK subset for acoustic codec research.

CSTR VCTK version 0.92, University of Edinburgh, CC BY 4.0.
https://datashare.ed.ac.uk/items/30e7453c-9ea8-48b4-8e18-f96d0dc62928/full
Mirror: https://huggingface.co/datasets/ifmanzhang/huangquan-audio-training-data
Uses 8 mic1 utterances of p227 for training, 8 of p318 for speaker-held-out
validation. These utterances must NEVER be used as operator voice packs.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from hashlib import sha256
import argparse
import json
import subprocess
from urllib.request import Request,urlopen
import time
import wave

DATASET="ifmanzhang/huangquan-audio-training-data"
BASE="https://huggingface.co/datasets/"+DATASET+"/resolve/main/"
TREE="https://huggingface.co/api/datasets/"+DATASET+"/tree/main/"
ROLES={"p227":"train","p318":"validation_new_speaker"}
MAX_AUDIO_BYTES=4*1024*1024


def get(url,max_bytes):
    for attempt in range(4):
        try:
            with urlopen(Request(url,headers={"User-Agent":"PhonelinkAcousticResearch/0.1"}),timeout=35) as resp:
                raw=resp.read(max_bytes+1)
            if len(raw)>max_bytes:raise ValueError("remote object exceeds size limit")
            return raw
        except Exception:
            if attempt==3:raise
            time.sleep(attempt+1)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,default=Path("demo/open_speech/vctk"))
    p.add_argument("--per-speaker",type=int,default=8)
    args=p.parse_args()
    if not 2<=args.per_speaker<=12:p.error("--per-speaker must be 2..12")
    dest=args.output.resolve()
    dest.mkdir(parents=True,exist_ok=True)
    items=[]
    for speaker,role in ROLES.items():
        listing=json.loads(get(TREE+speaker+"?limit=200",200000))
        paths=sorted(x["path"] for x in listing if x["path"].endswith("_mic1.flac"))
        if len(paths)<args.per_speaker:raise RuntimeError("Not enough clips for "+speaker)
        for item in paths[:args.per_speaker]:items.append((speaker,role,item))
    def fetch(item):
        speaker,role,path=item
        flac=dest/"source"/path
        wav=dest/"wav"/f"{Path(path).stem}.wav"
        wav.parent.mkdir(parents=True,exist_ok=True)
        flac.parent.mkdir(parents=True,exist_ok=True)
        if not flac.is_file():flac.write_bytes(get(BASE+path,MAX_AUDIO_BYTES))
        if not wav.is_file():
            subprocess.run([
                "ffmpeg","-nostdin","-hide_banner","-loglevel","error","-y",
                "-i",str(flac),"-ac","1","-ar","8000","-c:a","pcm_s16le",str(wav)
            ],check=True,capture_output=True,timeout=20)
        with wave.open(str(wav),"rb") as w:
            assert w.getframerate()==8000 and w.getnchannels()==1 and w.getsampwidth()==2
            duration=w.getnframes()/w.getframerate()
        return {
            "speaker":speaker,"split":role,"relative_path":wav.relative_to(dest).as_posix(),
            "original_path":path,"sha256":sha256(wav.read_bytes()).hexdigest(),
            "duration_s":round(duration,4)
        }
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(fetch,x) for x in items]
        records=[f.result() for f in futures]
    manifest={
        "schema":1,"corpus":"CSTR VCTK 0.92","license":"CC BY 4.0",
        "origin":"https://datashare.ed.ac.uk/items/30e7453c-9ea8-48b4-8e18-f96d0dc62928/full",
        "mirror":"https://huggingface.co/datasets/"+DATASET,
        "attribution":"CSTR VCTK Corpus (version 0.92), University of Edinburgh, CC BY 4.0",
        "speaker_partition":{"train":"p227","validation_new_speaker":"p318"},
        "scope":"Audio-only generalization test for generic acoustic LPC codec. Not a consented personal voice model.",
        "items":records
    }
    (dest/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print("DONE",len(records),"clips",round(sum(x["duration_s"] for x in records),2),"seconds",
          {s:sum(r["speaker"]==s for r in records) for s in ROLES},flush=True)


if __name__=="__main__":main()
