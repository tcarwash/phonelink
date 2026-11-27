#!/usr/bin/env python3
"""Offline-only faster-whisper word timestamp stage for preliminary alignment.

Input/output JSONL paths live in ignored datasets/alignments. The Whisper
model MUST already exist in the local Hugging Face cache; no downloads.
This stage does not read or modify human review state.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--model", default="base.en")
    p.add_argument("--cpu-threads", type=int, default=4)
    args = p.parse_args()
    from faster_whisper import WhisperModel
    model = WhisperModel(args.model, device="cpu", compute_type="int8",
                         local_files_only=True, cpu_threads=args.cpu_threads)
    lines = [json.loads(s) for s in args.input.read_text().splitlines() if s.strip()]
    with args.output.open("w", encoding="utf-8") as dest:
        for i, item in enumerate(lines, 1):
            result = {"id": item["id"], "source": "faster-whisper", "model": args.model,
                      "words": [], "segments": [], "error": None}
            try:
                path = Path(item["audio"])
                if not path.is_file():
                    raise FileNotFoundError(f"missing clip: {path}")
                segments, _ = model.transcribe(str(path), language="en",
                                               beam_size=3, word_timestamps=True,
                                               vad_filter=False,
                                               condition_on_previous_text=False)
                for segment in segments:
                    result["segments"].append({
                        "text": segment.text,
                        "start": float(segment.start), "end": float(segment.end),
                        "avg_logprob": float(segment.avg_logprob),
                    })
                    for word in segment.words or []:
                        if word.start is None or word.end is None:
                            continue
                        result["words"].append({
                            "text": word.word.strip(),
                            "start": round(float(word.start), 4),
                            "end": round(float(word.end), 4),
                            "probability": (round(float(word.probability), 5)
                                            if word.probability is not None else None),
                        })
            except Exception as exc:
                result["error"] = f"{type(exc).__name__}: {str(exc)[:240]}"
            dest.write(json.dumps(result, ensure_ascii=False)+"\n")
            dest.flush()
            print(f"[{i}/{len(lines)}] {item['id']} words={len(result['words'])}"
                  + (f" ERROR={result['error']}" if result["error"] else ""),
                  file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
