"""End-to-end local workbench fixtures. Never upload recordings to GitHub."""
from __future__ import annotations

import io
import json
import math
from pathlib import Path
import shutil
import socket
import threading
import urllib.request
import urllib.error
import wave
import zipfile

import pytest
from phonelink.workbench import (
    PROMPTS, PROMPT_MAP, WorkbenchError, WorkbenchStore,
    inspect_pcm_wav, make_server, prompt_text
)


def generated_wav(rate=16000, seconds=1):
    samples = bytearray()
    for i in range(int(rate * seconds)):
        x = round(math.sin(i * 2 * math.pi * 210 / rate) * 7000)
        samples += int(x).to_bytes(2, "little", signed=True)
    b = io.BytesIO()
    with wave.open(b, "wb") as wav:
        wav.setnchannels(1)
        wav.setframerate(rate)
        wav.setsampwidth(2)
        wav.writeframes(samples)
    return b.getvalue()


def test_prompt_diversity():
    assert len(PROMPTS) >= 60
    assert len(PROMPT_MAP) == len(PROMPTS)
    assert len({p["category"] for p in PROMPTS}) >= 8
    assert "AG7SU" in prompt_text(PROMPT_MAP["warm-up-01"], "AG7SU")
    assert any(p["kind"] == "spontaneous" for p in PROMPTS)


def test_audio_statistics():
    stats = inspect_pcm_wav(generated_wav())
    assert stats["duration_seconds"] == 1
    assert stats["sample_rate"] == 16000
    assert -20 < stats["rms_dbfs"] < -5
    assert stats["clip_fraction"] == 0
    with pytest.raises(WorkbenchError):
        inspect_pcm_wav(b"not wav")


def test_consent_and_callsign(tmp_path):
    store = WorkbenchStore(tmp_path/"private")
    with pytest.raises(WorkbenchError, match="Permission"):
        store.new_session("AG7SU", False)
    with pytest.raises(WorkbenchError):
        store.new_session("../../evil", True)
    with pytest.raises(WorkbenchError):
        store.new_session("AG7SU", True, 123)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required for derived WAVs")
def test_store_record_review_delete_export(tmp_path):
    data = tmp_path/"private"
    store = WorkbenchStore(data)
    session = store.new_session("ag7su", True, "desktop microphone, quiet room")
    sid = session["id"]
    assert session["callsign"] == "AG7SU"
    assert session["consent"]
    assert len(session["prompts"]) >= 60
    assert "AG7SU" in session["prompts"][0]["text"]
    assert data.stat().st_mode & 0o777 == 0o700
    original = generated_wav(48000, 1.5)
    entry = store.add_recording(sid, "radio-phrases-01", original, "easy read")
    assert entry["status"] == "keep"
    assert entry["sample_rate"] == 48000
    assert entry["duration_seconds"] == 1.5
    assert store.audio_path(entry["id"], "source").read_bytes() == original
    for name, hz in [("8k", 8000), ("16k", 16000)]:
        with wave.open(str(store.audio_path(entry["id"], name))) as wav:
            assert wav.getframerate() == hz
            assert wav.getnchannels() == 1
            assert wav.getnframes() > 1000
    assert store.recent("AG7SU")[0]["takes"] == 1
    assert store.set_review(entry["id"], "reject")["status"] == "reject"
    with pytest.raises(WorkbenchError):
        store.set_review(entry["id"], "not-a-status")
    assert store.set_review(entry["id"], "keep")["status"] == "keep"
    blob = io.BytesIO()
    store.write_export(sid, blob)
    with zipfile.ZipFile(io.BytesIO(blob.getvalue())) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["session"]["callsign"] == "AG7SU"
        assert manifest["recordings"][0]["prompt_id"] == "radio-phrases-01"
        assert len([n for n in archive.namelist() if n.endswith(".wav")]) == 3
    assert store.delete_take(entry["id"]) == {"deleted": entry["id"]}
    with pytest.raises(WorkbenchError):
        store.recording(entry["id"])


def make_client(server):
    base = f"http://127.0.0.1:{server.server_port}"
    def call(path, data=None, method=None, origin=None):
        headers = {}
        if isinstance(data, dict):
            data = json.dumps(data).encode()
            headers["Content-Type"] = "application/json"
        if origin:
            headers["Origin"] = origin
        req = urllib.request.Request(
            base+path, data=data, method=method or ("POST" if data is not None else "GET"),
            headers=headers,
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as reply:
                raw = reply.read()
                if "application/json" in reply.headers.get("Content-Type", ""):
                    return reply.status, json.loads(raw)
                return reply.status, raw
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())
    return call


@pytest.fixture
def http_workbench(tmp_path):
    server = make_server("127.0.0.1", 0, tmp_path/"audio")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, make_client(server)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_local_only(tmp_path):
    with pytest.raises(ValueError, match="localhost"):
        make_server("0.0.0.0", 0, tmp_path/"unsafe")


def test_http_assets_and_session(http_workbench):
    server, request = http_workbench
    status, page = request("/")
    assert status == 200
    assert b"Record take" in page
    for name in ("/assets/app.js","/assets/style.css","/assets/recorder-worklet.js"):
        status, body = request(name)
        assert status == 200
        assert len(body) > 100
    status, res = request("/api/prompts")
    assert status == 200 and len(res) == len(PROMPTS)
    status, forbidden = request("/api/sessions", {"callsign": "AG7SU", "consent": False})
    assert status == 400 and "Permission" in forbidden["error"]
    status, x = request("/api/sessions", {"callsign": "AG7SU", "consent": True})
    assert status == 201
    sid = x["id"]
    assert request("/api/session/"+sid)[1]["callsign"] == "AG7SU"
    assert request("/api/sessions?callsign=AG7SU")[1][0]["id"] == sid
    bad_origin = "http://evil.example"
    status, _ = request("/api/sessions", {"callsign":"N0CALL","consent":True},
                        origin=bad_origin)
    assert status == 403
    assert request("/api/session/"+"f"*32)[0] == 404


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg required")
def test_http_recording_zip_and_review(http_workbench):
    server, call = http_workbench
    _, session = call("/api/sessions", {"callsign":"K7ABC", "consent":True})
    sid = session["id"]
    path = f"/api/session/{sid}/recordings?prompt_id=warm-up-01"
    code, saved = call(path, generated_wav(), "POST")
    assert code == 201, saved
    rid = saved["id"]
    assert saved["prompt_text"].startswith("Hello there.")
    code, audiobytes = call(f"/api/recordings/{rid}/audio?variant=8k")
    assert code == 200 and audiobytes[:4] == b"RIFF"
    code, updated = call(f"/api/recordings/{rid}/review", {"status":"reject"})
    assert code == 200 and updated["status"] == "reject"
    code, blob = call(f"/api/session/{sid}/export")
    assert code == 200
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        assert len(archive.namelist()) == 4
    code, removed = call(f"/api/recordings/{rid}", method="DELETE")
    assert code == 200 and removed["deleted"] == rid
    assert call(f"/api/recordings/{rid}/audio")[0] == 404


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg needed")
def test_http_accepts_three_minute_core_take(http_workbench):
    server, call = http_workbench
    _, sess = call("/api/sessions", {"callsign": "AG7SU", "consent": True})
    sid = sess["id"]
    # ~2.6MB WAV through the real HTTP POST path, not only a direct store call.
    with io.BytesIO() as output:
        with wave.open(output, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(8000)
            wav.writeframes(b"\x00\x00" * (8000*165))
        audio = output.getvalue()
    code, rec = call(f"/api/session/{sid}/recordings?prompt_id=core-enrollment-01",
                     audio, "POST")
    assert code == 201, rec
    assert rec["duration_seconds"] == 165
    code, progress = call(f"/api/session/{sid}")
    assert code == 200
    assert progress["enrollment"]["core_complete"] is True
    assert progress["enrollment"]["refinements_kept"] == 0
    code, archive = call(f"/api/session/{sid}/export")
    assert code == 200
    with zipfile.ZipFile(io.BytesIO(archive)) as exported:
        manifest = json.loads(exported.read("manifest.json"))
        assert manifest["enrollment"]["core_complete"] is True
        assert len([x for x in exported.namelist() if x.endswith(".wav")]) == 3


def test_bad_audio_http(http_workbench):
    _, call = http_workbench
    _, sess = call("/api/sessions", {"callsign":"N0CALL","consent":True})
    sid = sess["id"]
    code, err = call(f"/api/session/{sid}/recordings?prompt_id=warm-up-01",
                     b"not a sound recording","POST")
    assert code == 400
    assert "WAV" in err["error"]
