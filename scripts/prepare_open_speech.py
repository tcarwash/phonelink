#!/usr/bin/env python3
"""Fetch a small, reproducible public-domain LJ Speech training/validation split.

Audio stays under demo/open_speech (gitignored). No user speech is accessed.
The upstream source is the LJSpeech-1.1 corpus, Keith Ito / public domain:
  https://keithito.com/LJ-Speech-Dataset/
Mirror containing individual WAV files:
  https://huggingface.co/datasets/flexthink/ljspeech
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
from pathlib import Path
import argparse
import csv
import json
import time
from urllib.request import Request, urlopen
import wave

BASE = "https://huggingface.co/datasets/flexthink/ljspeech/resolve/main"
TRAIN_IDS = [f"LJ001-{n:04d}" for n in range(1,49)]
VALID_IDS = [f"LJ002-{n:04d}" for n in range(1,13)]
MAX_BYTES = 8 * 1024 * 1024


def download(url: str, dest: Path) -> None:
    if dest.is_file():
        return
    for attempt in range(4):
        try:
            req = Request(url, headers={"User-Agent": "PhonelinkSpeechResearch/0.1"})
            with urlopen(req, timeout=35) as response:
                if response.status != 200:
                    raise RuntimeError(f"unexpected HTTP {response.status}")
                data = response.read(MAX_BYTES+1)
            if len(data) > MAX_BYTES:
                raise RuntimeError("WAV exceeds 8MB safety maximum")
            dest.parent.mkdir(parents=True, exist_ok=True)
            temp = dest.with_suffix(dest.suffix+".part")
            temp.write_bytes(data)
            if dest.suffix == ".wav":
                with wave.open(str(temp), "rb") as wav:
                    if wav.getnchannels()!=1 or wav.getsampwidth()!=2 or wav.getframerate()!=22050:
                        raise ValueError(f"Unexpected LJSpeech WAV format for {dest.name}")
            temp.replace(dest)
            return
        except Exception:
            if attempt == 3: raise
            time.sleep(1.5*(attempt+1))


def main():
    a=argparse.ArgumentParser()
    a.add_argument("--output",type=Path,default=Path("demo/open_speech/ljspeech"))
    a.add_argument("--train-count",type=int,default=48)
    a.add_argument("--validation-count",type=int,default=12)
    args=a.parse_args()
    if not 1<=args.train_count<=48 or not 1<=args.validation_count<=12:
        a.error("counts must be 1..48 and 1..12")
    out=args.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    transcripts=out/"metadata.csv"
    download(BASE+"/metadata.csv",transcripts)
    with transcripts.open(newline="",encoding="utf8") as fd:
        lines={x[0]:x[2] if len(x)>2 else x[1] for x in csv.reader(fd,delimiter="|") if len(x)>=2}
    choices=[("train",x) for x in TRAIN_IDS[:args.train_count]]+[
        ("validation",x) for x in VALID_IDS[:args.validation_count]]
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures={pool.submit(download,BASE+f"/wavs/{id}.wav",out/"wavs"/f"{id}.wav"):(split,id) for split,id in choices}
        for future in as_completed(futures):
            split,identifier=futures[future]
            future.result()
            print("retrieved",split,identifier,flush=True)
    entries=[]
    for split,identifier in choices:
        path=out/"wavs"/f"{identifier}.wav"
        with wave.open(str(path),"rb") as wav:
            duration=wav.getnframes()/wav.getframerate()
        entries.append({
            "id":identifier,"split":split,"relative_path":f"wavs/{identifier}.wav",
            "text":lines.get(identifier,""),"duration_s":round(duration,4),
            "sha256":sha256(path.read_bytes()).hexdigest()
        })
    manifest={
        "schema":1,"corpus":"LJSpeech-1.1",
        "upstream":"https://keithito.com/LJ-Speech-Dataset/",
        "mirror":"https://huggingface.co/datasets/flexthink/ljspeech",
        "rights":"public domain (original corpus; mirror follows original)",
        "speaker_count":1,
        "split_policy":"train: LJ001 first 48 / validation: LJ002 first 12 (different text chapters, SAME speaker). No speaker-independent generalization claim.",
        "train_count":args.train_count, "validation_count":args.validation_count,
        "items":entries,
    }
    (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print("DONE",len(entries),"files",
          round(sum(x["duration_s"] for x in entries),2),"seconds",
          "manifest:",out/"manifest.json",flush=True)


if __name__=="__main__":
    main()
