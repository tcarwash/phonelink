"""Preliminary speech alignment: word timestamps + pronunciation duration priors.

This is *not* an acoustic phone forced aligner. Word times and word posterior
scores come from an ASR model; phone labels come from a text lexicon/LTS; each
phone's start/end is proportional to pronunciation duration priors within the
word time span. Energy/pitch evidence is measured independently from audio.

No training labels are promoted to "human reviewed" and no input WAV or
existing transcript is ever modified.
"""
from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from scipy.signal import correlate, resample_poly


def _valid_time(x: object) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(float(x))


def align_words(
    words: Sequence[dict[str, Any]],
    phone_pronunciation: Callable[[str], Sequence[tuple[str, int]]],
    duration_prior: Callable[[str, int], float],
    audio_duration: float,
    *,
    pause_threshold: float = 0.075,
) -> dict[str, Any]:
    """Build words and heuristic phone intervals in clip-relative seconds.

    Clamps ASR overlaps deterministically; returns review flags if a word has
    unusable timestamps, no pronunciation or an extremely short allocation.
    Does not synthesize nonexistent time or claim posterior probability for
    the phones. All phone start/end times are **estimated**.
    """
    if not _valid_time(audio_duration) or audio_duration <= 0:
        raise ValueError("audio_duration must be positive and finite")
    aligned_words = []
    phonemes = []
    warnings: list[str] = []
    previous_end = 0.0
    word_count = 0
    for item in words:
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        if not _valid_time(item.get("start")) or not _valid_time(item.get("end")):
            warnings.append(f"word_{word_count}_nonfinite_asr_time")
            continue
        raw_start, raw_end = float(item["start"]), float(item["end"])
        start = max(0.0, min(audio_duration, raw_start), previous_end)
        end = max(0.0, min(audio_duration, raw_end))
        if end <= start:
            warnings.append(f"word_{word_count}_zero_or_overlapping_interval")
            continue
        if start - previous_end >= pause_threshold:
            phonemes.append({
                "phone": "PAU", "stress": 0,
                "start": round(previous_end, 4), "end": round(start, 4),
                "word_index": None, "source": "whisper_interword_gap",
                "timing_verified": False,
            })
        try:
            phones = [(str(phone), int(stress))
                      for phone, stress in phone_pronunciation(text)]
        except (ValueError, KeyError, IndexError) as exc:
            warnings.append(f"word_{word_count}_pronunciation_error:{type(exc).__name__}")
            phones = []
        if not phones:
            warnings.append(f"word_{word_count}_missing_pronunciation")
        probability = item.get("probability")
        if not _valid_time(probability) or not (0 <= float(probability) <= 1):
            probability = None
        else:
            probability = round(float(probability), 4)
        needs_review = (not phones or probability is None or probability < 0.6
                        or bool(re.search(r"(?i)(?=[a-z-]*\d)[a-z0-9-]+", text)))
        if needs_review:
            warnings.append(f"word_{word_count}_review_suggested")
        wi = len(aligned_words)
        aligned_words.append({
            "index": wi, "text": text,
            "asr_start": round(raw_start, 4),
            "asr_end": round(raw_end, 4),
            "start": round(start, 4), "end": round(end, 4),
            "asr_word_probability": probability,
            "transcript_human_verified": False,
            "review_suggested": bool(needs_review),
            "phone_count": len(phones),
            "pronunciation_source": "Sotto-TTS frontend text lexicon/LTS",
        })
        if phones:
            raw_weights = np.asarray(
                [float(duration_prior(phone, stress))
                 for phone, stress in phones], dtype=np.float64)
            if not np.all(np.isfinite(raw_weights)) or np.any(raw_weights <= 0):
                raise ValueError("duration priors must be finite and positive")
            weights = np.maximum(0.005, raw_weights)
            spans = (weights / weights.sum()) * (end - start)
            edges = [start] + list(start + np.cumsum(spans))
            edges[-1] = end
            for (phone, stress), t0, t1 in zip(phones, edges[:-1], edges[1:]):
                phonemes.append({
                    "phone": phone, "stress": stress,
                    "start": round(float(t0), 4), "end": round(float(t1), 4),
                    "word_index": wi,
                    "source": "duration_prior_interpolation_inside_asr_word",
                    "timing_verified": False,
                    "asr_word_probability": probability,
                })
        previous_end = end
        word_count += 1
    return {
        "words": aligned_words, "phonemes": phonemes,
        "warnings": sorted(set(warnings)),
        "phone_alignment_method": "duration_prior_interpolation_inside_whisper_word_times",
        "phoneme_boundary_confidence": None,
        "phoneme_boundaries_acoustically_verified": False,
        "transcripts_human_verified": False,
    }


def acoustic_track(pcm: np.ndarray, sample_rate: int,
                   *, hop_seconds: float = 0.02,
                   frame_seconds: float = 0.04,
                   f0_low: float = 70.0,
                   f0_high: float = 450.0) -> dict[str, Any]:
    """Measured energy and rough F0 over recorded PCM, at 20ms steps.

    Uses 8kHz normalized autocorrelation and a conservative voicing threshold.
    F0 estimates can octave-fold and must not be interpreted as phone labels.
    """
    if sample_rate < 8000 or pcm.ndim != 1:
        raise ValueError("expected mono PCM >= 8kHz")
    if pcm.size == 0:
        raise ValueError("cannot analyze empty recording")
    audio = pcm.astype(np.float64)
    audio = np.nan_to_num(audio, nan=0, posinf=0, neginf=0)
    if sample_rate != 8000:
        from math import gcd
        g = gcd(sample_rate, 8000)
        audio = resample_poly(audio, 8000 // g, sample_rate // g)
    fs = 8000
    hop = int(round(hop_seconds * fs))
    frame_size = int(round(frame_seconds * fs))
    if hop <= 0 or frame_size <= 0:
        raise ValueError("invalid frame/hop")
    window = np.hanning(frame_size)
    min_lag = max(1, int(fs / f0_high))
    max_lag = min(frame_size - 4, int(fs / f0_low))
    timestamps = []
    energy_db = []
    pitch_hz = []
    voiced = []
    for at in range(0, len(audio), hop):
        chunk = audio[at:at + frame_size].copy()  # avoid editing the overlapping source
        if len(chunk) < frame_size:
            chunk = np.pad(chunk, (0, frame_size - len(chunk)))
        chunk -= np.mean(chunk)
        rms = float(np.sqrt(np.mean(chunk ** 2)))
        db = float(20 * np.log10(max(rms, 1e-8)))
        f0 = None
        if db > -48:
            x = chunk * window
            ac = correlate(x, x, mode="full", method="fft")[frame_size - 1:]
            # Lag-wise normalized correlation penalizes truncated overlaps.
            power = np.cumsum((x * x)[::-1])[::-1]
            denominator = np.sqrt(np.maximum(1e-12, power[0] * power))
            scores = ac[min_lag:max_lag + 1] / denominator[min_lag:max_lag + 1]
            if len(scores):
                best = int(np.argmax(scores)) + min_lag
                if float(scores[best-min_lag]) >= 0.55:
                    f0 = round(fs / best, 2)
        timestamps.append(round((at + frame_size/2) / fs, 4))
        energy_db.append(round(db, 2))
        pitch_hz.append(f0)
        voiced.append(f0 is not None)
    return {
        "method": "rms_dbfs_and_normalized_autocorrelation_pitch_rough",
        "hop_seconds": hop_seconds, "frame_seconds": frame_seconds,
        "timestamps": timestamps, "rms_dbfs": energy_db,
        "f0_hz": pitch_hz, "voiced": voiced,
        "note": "Pitch is approximate; octave errors and unvoiced misclassification possible",
    }


def summarize_acoustics(phonemes: list[dict[str, Any]],
                        track: dict[str, Any]) -> list[dict[str, Any]]:
    """Attach actual per-interval acoustic summaries without moving boundaries."""
    tt = np.asarray(track["timestamps"])
    rms = np.asarray(track["rms_dbfs"])
    f0 = np.asarray([np.nan if x is None else x for x in track["f0_hz"]])
    results = []
    for phone in phonemes:
        start, end = phone["start"], phone["end"]
        mask = (tt >= start) & (tt < end)
        vals = f0[mask]
        valid = vals[np.isfinite(vals)]
        out = dict(phone)
        out["acoustics"] = {
            "n_acoustic_frames": int(mask.sum()),
            "mean_rms_dbfs": round(float(rms[mask].mean()), 2) if mask.any() else None,
            "median_pitch_hz": round(float(np.median(valid)), 1) if valid.size else None,
            "voiced_fraction": round(float(valid.size / mask.sum()), 3)
            if mask.any() else None,
            "measured_from_original_audio": True,
        }
        results.append(out)
    return results


def summarize_clip(track: dict[str, Any]) -> dict[str, Any]:
    energy = np.asarray(track["rms_dbfs"])
    f0 = np.asarray([np.nan if v is None else v for v in track["f0_hz"]])
    valid = f0[np.isfinite(f0)]
    return {
        "frames": len(track["timestamps"]),
        "pitch_median_hz": round(float(np.median(valid)), 1) if len(valid) else None,
        "voiced_fraction": round(float(len(valid)/len(f0)), 3) if len(f0) else 0,
        "rms_median_dbfs": round(float(np.median(energy)), 2) if len(energy) else None,
        "rms_peak_dbfs": round(float(np.max(energy)), 2) if len(energy) else None,
    }
