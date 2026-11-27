"""Preliminary aligner tests (no ASR downloads, audio or private clips)."""
import numpy as np
import pytest

from phonelink.preliminary_alignment import (
    acoustic_track, align_words, summarize_acoustics, summarize_clip
)


def phones(word):
    return {
        "hello": [("HH", 0), ("EH", 1), ("L", 0), ("OW", 0)],
        "world": [("W", 0), ("ER", 1), ("L", 0), ("D", 0)],
        "unknown": [],
    }[word]


def weight(phone, stress):
    return 0.08 if stress else 0.05


def test_word_anchor_duration_prior_phone_intervals():
    words = [
        {"text": "hello", "start": 0.2, "end": 0.6, "probability": 0.98},
        {"text": "world", "start": 0.8, "end": 1.3, "probability": 0.4},
    ]
    a = align_words(words, phones, weight, 2.0)
    assert len(a["words"]) == 2
    assert a["words"][0]["review_suggested"] is False
    assert a["words"][1]["review_suggested"] is True
    assert len(a["phonemes"]) == 10  # two pauses + eight phone segments
    assert a["phonemes"][0]["phone"] == "PAU"
    assert a["phonemes"][0]["start"] == 0
    assert a["phonemes"][1]["start"] == 0.2
    assert a["phonemes"][4]["end"] == 0.6
    assert a["phonemes"][5]["phone"] == "PAU"
    assert a["phonemes"][5]["start"] == 0.6
    assert a["phonemes"][5]["end"] == 0.8
    assert a["phonemes"][-1]["end"] == 1.3
    assert not a["phoneme_boundaries_acoustically_verified"]
    assert a["phoneme_boundary_confidence"] is None
    assert all(p["timing_verified"] is False for p in a["phonemes"])
    assert sum(x["end"] - x["start"] for x in a["phonemes"]) == pytest.approx(1.3, abs=.001)


def test_out_of_range_and_overlap_and_bad_words():
    a = align_words([
        {"text": "hello", "start": -1, "end": .5, "probability": 0.98},
        {"text": "world", "start": .3, "end": .8, "probability": 0.95},
        {"text": "world", "start": .4, "end": .7, "probability": 0.95},
        {"text": "unknown", "start": .85, "end": 1.4, "probability": None},
        {"text": "hello", "start": float("nan"), "end": 1.6},
    ], phones, weight, 1.0)
    assert len(a["words"]) == 3
    assert a["words"][1]["start"] == .5
    assert a["words"][2]["end"] == 1.0
    assert a["words"][2]["phone_count"] == 0
    assert "word_2_missing_pronunciation" in a["warnings"]
    assert any("overlapping_interval" in t for t in a["warnings"])
    assert any("nonfinite_asr_time" in t for t in a["warnings"])


def test_invalid_duration_and_nonfinite_weights():
    with pytest.raises(ValueError):
        align_words([], phones, weight, -2)
    with pytest.raises(ValueError):
        align_words([{"text":"hello","start":0,"end":.4}],phones,
                    lambda p,s: float("nan"), 1)


@pytest.mark.parametrize("rate", [8000, 16000, 24000])
def test_pitch_track_tone_and_energy_do_not_modify_audio(rate):
    sec = 0.6
    tt = np.arange(int(rate*sec)) / rate
    raw = 0.1*np.sin(2*np.pi*180*tt)
    original = raw.copy()
    track = acoustic_track(raw,rate)
    assert np.array_equal(raw,original)
    summary = summarize_clip(track)
    assert summary["frames"] >= 25
    assert summary["pitch_median_hz"] == pytest.approx(180, abs=15)
    assert summary["voiced_fraction"] >= .7
    assert -35 < summary["rms_median_dbfs"] < -15
    ph = summarize_acoustics(
        [{"phone":"AA","start":.2,"end":.5,"timing_verified":False}],
        track
    )
    assert ph[0]["acoustics"]["median_pitch_hz"] == pytest.approx(180, abs=15)
    assert ph[0]["timing_verified"] is False


def test_silence_pitch_is_absent():
    a = acoustic_track(np.zeros(8000, dtype=np.float32),8000)
    assert all(f is None for f in a["f0_hz"])
    assert summarize_clip(a)["pitch_median_hz"] is None
    assert summarize_clip(a)["voiced_fraction"] == 0


def test_reject_multichannel_and_empty():
    with pytest.raises(ValueError):
        acoustic_track(np.zeros((10,2)),8000)
    with pytest.raises(ValueError):
        acoustic_track(np.zeros(0),8000)
