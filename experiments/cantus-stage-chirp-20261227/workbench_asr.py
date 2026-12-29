#!/usr/bin/env python3
"""Bounded offline ASR subprocess for generated Cantus audio, no model download."""
import io
import json
import sys
from faster_whisper import WhisperModel

data=sys.stdin.buffer.read(16*1024*1024+1)
if len(data)>16*1024*1024 or not data.startswith(b"RIFF"):
    raise SystemExit("Expected a bounded WAV")
model=WhisperModel("base.en",device="cpu",compute_type="int8",cpu_threads=4,local_files_only=True)
segments,_=model.transcribe(io.BytesIO(data),language="en",beam_size=1,temperature=0,vad_filter=False,
                            condition_on_previous_text=False,max_new_tokens=64)
print(json.dumps({"hyp":" ".join(seg.text.strip() for seg in segments)}))
