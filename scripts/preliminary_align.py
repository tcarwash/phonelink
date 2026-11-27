#!/usr/bin/env python3
"""Preliminary offline phoneme-time candidate dataset for Phonelink recordings.

This is NOT ground-truth forced alignment: Whisper word timestamps are
measured/inferred from audio, but within-word phone boundaries come from
Sotto lexical pronunciation and relative duration priors.

Privacy: all outputs (ASR candidates, alignment JSON and review queue) stay
inside ignored datasets/alignments/; original WAVs and review.json untouched.
"""
from __future__ import annotations

import argparse
import csv
from difflib import SequenceMatcher
import json
from pathlib import Path
import subprocess
import sys
from collections import Counter, defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phonelink.preliminary_alignment import (
    acoustic_track, align_words, summarize_acoustics, summarize_clip
)


def ordered_clips(clips: list[dict]) -> list[dict]:
    """Validation sources and one clip per source first, then round-robin.

    This is for a representative *preview*, NOT reassigning train/val split.
    """
    by_source = defaultdict(list)
    for c in clips:
        by_source[c["source_recording_id"]].append(c)
    sources = list(by_source)
    sources.sort(key=lambda source: (
        0 if any(c.get("split") == "validation" for c in by_source[source]) else 1,
        source,
    ))
    chosen = []
    while any(by_source[s] for s in sources):
        for source in sources:
            if by_source[source]:
                chosen.append(by_source[source].pop(0))
    return chosen


def canonical_text(s: str) -> list[str]:
    import re
    return re.findall(r"[a-z0-9]+", s.casefold())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--session-id",
                   default="8c9d917177144b6c9b521f50ef869b5b")
    p.add_argument("--dataset-root", type=Path, default=Path("datasets/tts"))
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--sotto-root", type=Path, default=Path("build/sotto-upstream"))
    p.add_argument("--asr-python", type=Path, default=Path(".voice-venv/bin/python"))
    p.add_argument("--max-clips", type=int, default=8,
                   help="Preview count; 0 means all 75 clips")
    p.add_argument("--cpu-threads", type=int, default=4)
    p.add_argument("--reuse-asr", action="store_true",
                   help="Use existing word candidates if clip IDs exactly match")
    args = p.parse_args()

    base = (args.dataset_root / args.session_id).resolve()
    manifest_file = base / "review.json"
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    if manifest.get("schema") != 1 or manifest.get("session_id") != args.session_id:
        p.error("unexpected manifest schema/session")
    if args.max_clips < 0:
        p.error("--max-clips must be nonnegative")
    all_clips = ordered_clips(manifest["clips"])
    clips = all_clips[:args.max_clips] if args.max_clips else all_clips
    if not clips:
        p.error("no clips in manifest")
    output = (args.out or Path("datasets/alignments") / args.session_id /
              ("preview" if args.max_clips else "all")).resolve()
    output.mkdir(parents=True, exist_ok=True)

    plan = []
    for clip in clips:
        full = (base / clip["relative_audio"]).resolve()
        if not full.is_relative_to(base) or not full.is_file():
            raise ValueError(f"missing/unsafe clip: {clip['id']}")
        plan.append({"id": clip["id"], "audio": str(full)})
    asr_input = output / "asr_input.jsonl"
    asr_result = output / "asr_word_candidates.jsonl"
    if args.reuse_asr:
        if not asr_result.is_file():
            p.error("--reuse-asr requested but no cached ASR word candidates")
        existing = [json.loads(line) for line in asr_result.read_text().splitlines()]
        if [x["id"] for x in existing] != [x["id"] for x in plan]:
            p.error("cached ASR clip IDs do not match planned clips")
    else:
        asr_input.write_text("".join(json.dumps(x)+"\n" for x in plan), encoding="utf-8")
        # Path.absolute preserves venv Python entrypoint, unlike resolve().
        asr_python = str(args.asr_python.absolute())
        cmd = [asr_python, str(Path(__file__).with_name("align_asr_words.py")),
               "--input", str(asr_input), "--output", str(asr_result),
               "--cpu-threads", str(args.cpu_threads)]
        subprocess.run(cmd, check=True)
    asr_by_id = {r["id"]: r for r in
                 (json.loads(line) for line in asr_result.read_text().splitlines())}
    if set(asr_by_id) != {c["id"] for c in clips}:
        raise RuntimeError("ASR results/manifest clip IDs differ")

    external = args.sotto_root.resolve()
    if not (external / "tts" / "frontend.py").is_file():
        raise ValueError("external Sotto checkout must contain tts/frontend.py")
    sys.path.insert(0, str(external))
    from tts import frontend, table

    tab = table.read((external / "tts" / "data" / "diphone.stt").read_bytes())

    def pronounce(word: str):
        phrases = frontend.text_to_phrases(word)
        return [(phone, stress) for phrase in phrases
                for part in phrase["words"] for phone, stress in part["phones"]]

    def prior(phone: str, stress: int):
        if phone not in tab["dur"]:
            raise ValueError("invalid Sotto phone ID")
        return tab["dur"][phone][0 if stress else 1]

    import numpy as np
    import soundfile as sf
    results = []
    needs_review = []
    phoneme_totals = Counter()
    summary_rows = []
    for i, clip in enumerate(clips, 1):
        source_audio = base / clip["relative_audio"]
        pcm, fs = sf.read(source_audio, dtype="float32", always_2d=False)
        if pcm.ndim != 1:
            raise ValueError(f"clip {clip['id']} is not mono")
        duration = len(pcm) / fs
        asr = asr_by_id[clip["id"]]
        track = acoustic_track(np.asarray(pcm), fs)
        aligned = align_words(asr["words"], pronounce, prior, duration)
        aligned["phonemes"] = summarize_acoustics(aligned["phonemes"], track)
        times = np.asarray(track["timestamps"])
        rms_track = np.asarray(track["rms_dbfs"])
        clip_median_rms = float(np.median(rms_track))
        for word in aligned["words"]:
            mask = (times >= word["start"]) & (times < word["end"])
            median_energy = float(np.median(rms_track[mask])) if mask.any() else None
            suspiciously_quiet = (median_energy is not None
                                  and median_energy < -45
                                  and median_energy < clip_median_rms - 15
                                  and word["end"] - word["start"] >= 0.12)
            word["median_rms_dbfs_from_audio"] = (
                round(median_energy, 2) if median_energy is not None else None)
            word["weak_acoustic_support"] = bool(suspiciously_quiet)
            if suspiciously_quiet:
                word["review_suggested"] = True
                aligned["warnings"].append(
                    f"word_{word['index']}_weak_acoustic_support")
        transcript = " ".join(x["text"] for x in aligned["words"])
        draft = clip.get("transcript", "")
        ratio = SequenceMatcher(
            None, canonical_text(draft), canonical_text(transcript),
            autojunk=False,
        ).ratio() if draft else None
        for ph in aligned["phonemes"]:
            phoneme_totals[ph["phone"]] += 1
        for word in aligned["words"]:
            if word["review_suggested"]:
                needs_review.append({
                    "clip_id": clip["id"], "split": clip["split"],
                    "word": word["text"], "asr_start": word["asr_start"],
                    "asr_end": word["asr_end"],
                    "asr_word_probability": word["asr_word_probability"],
                    "issue": ("weak_acoustic_support_plus_other_flags"
                              if word.get("weak_acoustic_support")
                              else "low_probability_or_radio_token_or_missing_phones"),
                })
        if asr.get("error"):
            needs_review.append({"clip_id": clip["id"], "split": clip["split"],
                                 "word": "", "asr_start": "", "asr_end": "",
                                 "asr_word_probability": "", "issue": asr["error"]})
        doc = {
            "schema": 1,
            "clip_id": clip["id"], "session_id": args.session_id,
            "source_recording_id": clip["source_recording_id"],
            "relative_audio": clip["relative_audio"], "sample_rate": fs,
            "audio_duration_seconds": round(duration, 4),
            "split_from_existing_manifest": clip.get("split"),
            "transcript_reviewed": bool(clip.get("reviewed", False)),
            "transcript_is_unverified_asr": not bool(clip.get("reviewed", False)),
            "source_draft_transcript": draft,
            "current_word_asr_transcript": transcript,
            "draft_asr_word_similarity_not_accuracy": (round(ratio, 3)
                                                       if ratio is not None else None),
            "asr_model": asr.get("model"), "asr_error": asr.get("error"),
            "alignment": aligned,
            "acoustic_summary": summarize_clip(track),
            "acoustic_track": track,
            "method_warning": (
                "Whisper word timestamps + lexicon relative-duration phone boundaries. "
                "There is NO acoustic phone forced alignment, phone-level posterior, "
                "human verified transcript, or direct microphone-to-phoneme recognition. "
                "Audio RMS and F0 are measured, phone boundaries are estimated."
            ),
        }
        (output / f"{clip['id']}.json").write_text(
            json.dumps(doc, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
        summary_rows.append({
            "clip_id": clip["id"], "split": clip.get("split"),
            "source_recording_id": clip["source_recording_id"],
            "audio_seconds": round(duration, 3),
            "words": len(aligned["words"]),
            "phone_intervals": len(aligned["phonemes"]),
            "review_words": sum(bool(w["review_suggested"]) for w in aligned["words"]),
            "draft_similarity": doc["draft_asr_word_similarity_not_accuracy"],
            "median_pitch_hz": doc["acoustic_summary"]["pitch_median_hz"],
            "asr_error": asr.get("error") or "",
        })
        results.append(doc)
        print(f"[{i}/{len(clips)}] {clip['id']} "
              f"{len(aligned['words'])} words {len(aligned['phonemes'])} phone intervals "
              f"{len(aligned['warnings'])} flags", flush=True)

    def csv_write(name: str, rows: list[dict], fields: list[str]):
        with (output/name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fields)
            writer.writeheader()
            writer.writerows(rows)

    csv_write("clip_summary.csv", summary_rows,
              ["clip_id", "split", "source_recording_id", "audio_seconds",
               "words", "phone_intervals", "review_words",
               "draft_similarity", "median_pitch_hz", "asr_error"])
    csv_write("review_queue.csv", needs_review,
              ["clip_id", "split", "word", "asr_start", "asr_end",
               "asr_word_probability", "issue"])
    summary = {
        "schema": 1, "session_id": args.session_id,
        "method": "Whisper ASR word times + Sotto lexical/phone-duration priors",
        "external_sotto_directory": str(external),
        "total_clips_available": len(manifest["clips"]),
        "processed_clips": len(clips),
        "processed_seconds": round(sum(r["audio_duration_seconds"] for r in results), 2),
        "source_recording_count": len(set(r["source_recording_id"] for r in results)),
        "existing_split_counts": dict(Counter(r["split_from_existing_manifest"]
                                               for r in results)),
        "human_reviewed_clip_count": sum(r["transcript_reviewed"] for r in results),
        "ASR_word_count": sum(len(r["alignment"]["words"]) for r in results),
        "phone_interval_count": sum(len(r["alignment"]["phonemes"]) for r in results),
        "review_queue_word_count": len(needs_review),
        "clips_with_asr_errors": [r["clip_id"] for r in results if r["asr_error"]],
        "phone_distribution_including_pauses": dict(phoneme_totals.most_common()),
        "recordings_and_original_review_manifest_untouched": True,
        "ground_truth": False,
        "caveats": (
            "Phone label identities are LTS dictionary hypotheses from unverified ASR; "
            "phone times are NOT acoustic forced alignment. Whisper word posterior is "
            "not phone confidence. Pitch/RMS measured independently. "
            "No training/validation re-splitting, human review, or privacy upload."
        ),
    }
    (output/"index.json").write_text(json.dumps(summary, indent=2)+"\n",
                                     encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
