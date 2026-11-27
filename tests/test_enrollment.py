"""Core-first guided enrollment compatibility and long-take tests."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import json
import math
import shutil
import wave
import zipfile

import pytest
from phonelink.workbench import (
    ADVANCED, ENROLLMENT, PROMPTS, PROMPT_MAP, CORE_ID, CORE_MIN_SECONDS,
    MAX_DURATION, MAX_AUDIO, MAX_SHORT_DURATION,
    WorkbenchStore, WorkbenchError, enrollment_status, inspect_pcm_wav
)


def silent_wav(seconds: float, rate=8000):
    # Silence is intentional: validate length + format, NOT voice quality.
    sample_count = int(seconds*rate)
    out = BytesIO()
    with wave.open(out, "wb") as wav:
        wav.setframerate(rate)
        wav.setsampwidth(2)
        wav.setnchannels(1)
        wav.writeframes(b"\x00\x00"*sample_count)
    return out.getvalue()


def test_three_tiers_and_core_script():
    assert len(ENROLLMENT) == 9
    assert len(ADVANCED) == 68
    assert len(PROMPTS) == 77
    assert len(PROMPT_MAP) == 77
    assert PROMPTS[0]["id"] == CORE_ID
    assert PROMPTS[0]["tier"] == "core"
    script = PROMPTS[0]["text"]
    assert 160 <= len(script.split()) <= 200
    assert len(script.split("\n\n")) == 3
    assert PROMPTS[0]["target_seconds"] == 80
    assert PROMPTS[0]["min_qualified_seconds"] == 50
    assert "{CALLSIGN}" in script
    refinements = [p for p in PROMPTS if p["tier"] == "refine"]
    assert len(refinements) == 8
    assert len([p for p in refinements if p.get("suggested")]) == 4
    assert all(30 <= len(p["text"].split()) <= 65 for p in refinements)
    assert all(p["target_seconds"] == 20 for p in refinements)
    assert len([p for p in PROMPTS if p["tier"] == "advanced"]) == 68
    assert "radio-phrases-01" in PROMPT_MAP  # preserve older session IDs


def test_old_session_progress_compatibility():
    legacy = [{
        "prompt_id": "radio-phrases-01", "status": "keep",
        "duration_seconds": 16
    }]
    progress = enrollment_status(legacy)
    assert progress["advanced_kept"] == 1
    assert progress["core_complete"] is False
    assert progress["refinements_kept"] == 0
    assert progress["export_allowed"] is True


def test_short_core_completion_threshold():
    records = [{"prompt_id": CORE_ID, "status": "keep", "duration_seconds": 49.9}]
    assert enrollment_status(records)["core_complete"] is False
    assert enrollment_status(records)["core_target_seconds"] == 80
    assert enrollment_status(records)["suggested_total"] == 4
    records[0]["duration_seconds"] = 50.0
    assert enrollment_status(records)["core_complete"] is True
    records[0]["status"] = "reject"
    assert enrollment_status(records)["core_complete"] is False


def test_short_core_never_satisfies_core_qualification():
    records = [{"prompt_id": CORE_ID, "status": "keep", "duration_seconds": 30},
               {"prompt_id": CORE_ID, "status": "reject", "duration_seconds": 70},
               {"prompt_id": "refine-01", "status": "keep", "duration_seconds": 20}]
    progress = enrollment_status(records)
    assert not progress["core_complete"]
    assert progress["core_longest_kept_seconds"] == 30
    assert progress["refinements_kept"] == 1
    assert progress["suggested_kept"] == 0
    assert progress["suggested_total"] == 4
    records[1]["status"] = "keep"
    assert enrollment_status(records)["core_complete"] is True
    records[1]["status"] = "reject"
    assert enrollment_status(records)["core_complete"] is False


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg needed")
def test_real_long_core_take_roundtrip_and_partial_export(tmp_path):
    store = WorkbenchStore(tmp_path / "recordings")
    session = store.new_session("AG7SU", True)
    sid = session["id"]
    assert not session["enrollment"]["core_complete"]
    assert session["prompts"][0]["tier"] == "core"
    assert "AG7SU" in session["prompts"][0]["text"]
    assert session["enrollment"]["refinements_total"] == 8

    short = store.add_recording(sid, CORE_ID, silent_wav(24))
    assert not store.session(sid)["enrollment"]["core_complete"]
    with BytesIO() as stream:
        store.write_export(sid, stream)
        with zipfile.ZipFile(stream) as archive:
            export = json.loads(archive.read("manifest.json"))
            assert export["enrollment"]["core_complete"] is False
            assert export["recordings"][0]["id"] == short["id"]

    long_t = store.add_recording(sid, CORE_ID, silent_wav(155))
    assert long_t["duration_seconds"] == 155
    assert store.session(sid)["enrollment"]["core_complete"]
    with wave.open(str(store.audio_path(long_t["id"], "8k"))) as audio:
        assert audio.getnframes() == 155 * 8000
    with wave.open(str(store.audio_path(long_t["id"], "16k"))) as audio:
        assert audio.getframerate() == 16000
        assert audio.getnframes() == 155 * 16000
    store.set_review(long_t["id"], "reject")
    assert not store.session(sid)["enrollment"]["core_complete"]
    store.set_review(long_t["id"], "keep")
    assert store.session(sid)["enrollment"]["core_complete"]
    store.delete_take(long_t["id"])
    assert not store.session(sid)["enrollment"]["core_complete"]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg needed")
def test_short_prompt_limit_and_core_can_exceed_it(tmp_path):
    store = WorkbenchStore(tmp_path/"recordings")
    sid = store.new_session("AG7SU", True)["id"]
    take = silent_wav(95)
    assert inspect_pcm_wav(take)["duration_seconds"] == 95
    with pytest.raises(WorkbenchError, match="90s"):
        store.add_recording(sid, "refine-01", take)
    with pytest.raises(WorkbenchError, match="90s"):
        store.add_recording(sid, "radio-phrases-01", take)
    record = store.add_recording(sid, CORE_ID, take)
    assert record["duration_seconds"] == 95
    assert store.session(sid)["enrollment"]["core_complete"] is True


def test_boundaries_and_truncation():
    assert MAX_AUDIO >= 60 * 1024 * 1024
    assert MAX_DURATION >= 300
    assert MAX_SHORT_DURATION == 90
    assert CORE_MIN_SECONDS == 50
    assert inspect_pcm_wav(silent_wav(2))["duration_seconds"] == 2
    with pytest.raises(WorkbenchError, match="96 kHz"):
        inspect_pcm_wav(silent_wav(1, rate=100000))
