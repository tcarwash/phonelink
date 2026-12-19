"""Word error rate of rendered speech with a local faster-whisper model.

Runs in the voice venv (faster-whisper + cached base.en; nothing is
downloaded: local_files_only). Input: JSON list of {"id", "wav", "ref"};
output: the same list with "hyp" and "wer" added, plus a summary.

    .voice-venv/bin/python scripts/asr_score.py items.json scored.json

WER = word-level Levenshtein distance / reference words, after lowercasing
and dropping punctuation; digits are spelled out (0-99) so "5" == "five".
ASR scores reflect the recognizer's own biases and are a screening signal,
not a listening test (same caveat as RADE's published WER thresholds).
"""
from __future__ import annotations

import json
import re
import sys

ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen " \
       "fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def _num(n: int) -> str:
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    return " ".join(ONES[int(d)] for d in str(n))


def normalize(text: str) -> list[str]:
    text = re.sub(r"\d+", lambda m: " " + _num(int(m.group())) + " ", text.lower())
    text = re.sub(r"[^a-z' ]+", " ", text).replace("'", "")
    return text.split()


def wer(ref: list[str], hyp: list[str]) -> float:
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1] / len(ref)


def main(argv=None):
    argv = argv or sys.argv[1:]
    if len(argv) != 2:
        sys.exit(__doc__)
    from faster_whisper import WhisperModel
    model = WhisperModel("base.en", device="cpu", compute_type="int8", cpu_threads=4,
                         local_files_only=True)
    items = json.load(open(argv[0]))
    # Resume: reuse results already in the output file (written every 10 items).
    done = {}
    try:
        done = {d["id"]: d for d in json.load(open(argv[1])) if "wer" in d}
    except (OSError, ValueError):
        pass
    for n, it in enumerate(items, 1):
        if it["id"] in done:
            it.update(done[it["id"]])
            continue
        if n % 10 == 0:
            json.dump([x for x in items if "wer" in x], open(argv[1], "w"))
            print(f"{n}/{len(items)}", flush=True)
        # Two transcripts per file, best kept, the same rule for every system:
        # without VAD Whisper can hallucinate long text in trailing silence
        # (seen on a clean LJSpeech source); with VAD it can drop buzzy
        # vocoder speech entirely (seen on PAV2-F). Taking the better of the
        # two is optimistic for everyone alike.
        best = None
        for vad in (False, True):
            # Default temperature fallback (it rejects repetition loops); cap
            # per 30 s window (clips are ~30 words) so garbled audio can't
            # loop for minutes. Word timestamps / hallucination_silence_threshold
            # were tried and dropped: ~10x slower on CPU for no gain here.
            segments, _ = model.transcribe(it["wav"], language="en", beam_size=5,
                                           condition_on_previous_text=False, vad_filter=vad,
                                           max_new_tokens=128)
            hyp = " ".join(s.text.strip() for s in segments)
            score = min(wer(normalize(it["ref"]), normalize(hyp)), 1.0)
            if best is None or score < best[0]:
                best = (score, hyp, vad)
        it["wer"], it["hyp"], it["vad"] = round(best[0], 4), best[1], best[2]
    json.dump(items, open(argv[1], "w"), indent=1)
    mean = sum(i["wer"] for i in items) / len(items) if items else 0
    print(f"{len(items)} items, mean WER {mean:.3f}")


if __name__ == "__main__":
    main()
