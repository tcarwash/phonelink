"""Local-only guided speech collection workbench for Phonelink.

No accounts, uploads, trackers, third-party services, pretrained models or
automatic speaker-cloning. Audio stays in --data-dir until explicitly exported.
Browser records uncompressed PCM WAV; FFmpeg derives 16 kHz and 8 kHz WAVs.

Default bind = 127.0.0.1. For access from another machine, use an SSH
port-forward rather than exposing this collection API to a LAN or Internet.
"""
from __future__ import annotations

import argparse
from array import array
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from threading import Lock
from urllib.parse import parse_qs, urlparse
from uuid import uuid4
import wave
import zipfile

from .lab import LabService, LabError
from .voice_tts import VoiceTTSService, TTSLabError


CALLSIGN = re.compile(r"^[A-Z0-9]{1,4}[0-9][A-Z0-9]{1,6}(?:/[A-Z0-9]{1,6})?$")
ID = re.compile(r"^[0-9a-f]{32}$")
# Five-minute core takes at up to 96 kHz mono PCM (57.6 MB) fit this cap.
MAX_AUDIO = 64 * 1024 * 1024
MAX_JSON = 8192
MAX_DURATION = 305.0
MAX_SHORT_DURATION = 90.0
CORE_MIN_SECONDS = 50.0
ENROLLMENT = json.loads(files("phonelink").joinpath(
    "data/workbench_enrollment_prompts.json").read_text(encoding="utf-8"))
ADVANCED = json.loads(files("phonelink").joinpath(
    "data/workbench_prompts.json").read_text(encoding="utf-8"))
# Do not change existing prompt IDs: old sessions and archives must remain readable.
PROMPTS = ENROLLMENT + [{**p, "tier": "advanced", "title": p["category"],
                         "target_seconds": 25} for p in ADVANCED]
PROMPT_MAP = {x["id"]: x for x in PROMPTS}
CORE_ID = "core-enrollment-01"


def enrollment_status(recordings: list[dict]) -> dict:
    """Qualified core is one *kept* uninterrupted >=50s core take.

    Short attempts remain exportable/reviewable, but aren't called complete.
    Refinement and legacy advanced prompt counts never gate ZIP export.
    """
    core_kept = [r for r in recordings if r["prompt_id"] == CORE_ID and
                 r["status"] == "keep"]
    core_best = max((r["duration_seconds"] for r in core_kept), default=0)
    qualified = core_best >= CORE_MIN_SECONDS
    refine_kept = {r["prompt_id"] for r in recordings if
                   r["status"] == "keep" and r["prompt_id"] in PROMPT_MAP and
                   PROMPT_MAP[r["prompt_id"]]["tier"] == "refine"}
    suggested_ids = {p["id"] for p in ENROLLMENT if p.get("suggested")}
    advanced_kept = {r["prompt_id"] for r in recordings if
                     r["status"] == "keep" and r["prompt_id"] in PROMPT_MAP and
                     PROMPT_MAP[r["prompt_id"]]["tier"] == "advanced"}
    return {
        "core_complete": qualified,
        "core_longest_kept_seconds": round(core_best, 2),
        "core_minimum_seconds": CORE_MIN_SECONDS,
        "core_target_seconds": 80,
        "refinements_kept": len(refine_kept),
        "refinements_total": len(ENROLLMENT) - 1,
        "suggested_kept": len(refine_kept & suggested_ids),
        "suggested_total": len(suggested_ids),
        "advanced_kept": len(advanced_kept),
        "advanced_total": len(ADVANCED),
        "export_allowed": True,
    }


class WorkbenchError(ValueError):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalized_call(value: str) -> str:
    s = str(value).strip().upper()
    if not CALLSIGN.fullmatch(s):
        raise WorkbenchError("Please enter a normal amateur callsign (such as AG7SU).")
    return s


def validate_id(identifier: str) -> str:
    if not ID.fullmatch(identifier):
        raise WorkbenchError("Invalid ID", 404)
    return identifier


def prompt_text(prompt: dict, callsign: str) -> str:
    return prompt["text"].replace("{CALLSIGN}", callsign)


def inspect_pcm_wav(data: bytes) -> dict:
    try:
        with wave.open(BytesIO(data), "rb") as wav:
            if wav.getcomptype() != "NONE" or wav.getsampwidth() != 2 or wav.getnchannels() != 1:
                raise WorkbenchError("Recording must be uncompressed, mono, 16-bit PCM WAV")
            rate, frames = wav.getframerate(), wav.getnframes()
            duration = frames / max(rate, 1)
            if not (8000 <= rate <= 96000 and .3 <= duration <= MAX_DURATION):
                raise WorkbenchError("Recording must be 0.3–305 seconds at 8–96 kHz")
            count, clipped_count, max_abs, sum_sq = 0, 0, 0, 0.0
            # Analyze incrementally so a 4-minute take doesn't require
            # another 50+ MiB allocation for raw PCM and a separate array.
            while True:
                raw = wav.readframes(32768)
                if not raw:
                    break
                samples = array("h")
                samples.frombytes(raw)
                if sys.byteorder == "big":
                    samples.byteswap()
                count += len(samples)
                max_abs = max(max_abs, max(abs(x) for x in samples))
                clipped_count += sum(abs(x) >= 32700 for x in samples)
                sum_sq += sum(float(x)*x for x in samples)
    except (wave.Error, EOFError) as exc:
        raise WorkbenchError("Invalid WAV audio") from exc
    if count != frames:
        raise WorkbenchError("WAV frame count does not match data")
    peak = max_abs / 32768
    clipped = clipped_count / count
    rms = math.sqrt(sum_sq / count) / 32768
    return {
        "sample_rate": rate,
        "duration_seconds": round(duration, 3),
        "peak_dbfs": round(20 * math.log10(max(peak, 1e-9)), 2),
        "rms_dbfs": round(20 * math.log10(max(rms, 1e-9)), 2),
        "clip_fraction": round(clipped, 6),
        "sha256": sha256(data).hexdigest(),
    }


def convert_audio(source: Path, dest: Path, rate: int) -> None:
    try:
        subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-i", str(source), "-ac", "1", "-ar", str(rate),
            "-c:a", "pcm_s16le", str(dest),
        ], check=True, capture_output=True, timeout=90)
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise WorkbenchError("FFmpeg conversion failed; install ffmpeg and retry", 500) from exc


class WorkbenchStore:
    """One simple local SQLite metadata store; audio files are not placed in Git."""

    def __init__(self, base: str | Path):
        self.base = Path(base).expanduser().resolve()
        self.base.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.base.chmod(0o700)
        self.db_path = self.base / "metadata.sqlite3"
        self._lock = Lock()
        with self._db() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY, callsign TEXT NOT NULL,
                    consent INTEGER NOT NULL, notes TEXT NOT NULL,
                    created_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS recordings (
                    id TEXT PRIMARY KEY, session_id TEXT NOT NULL,
                    prompt_id TEXT NOT NULL, prompt_text TEXT NOT NULL,
                    notes TEXT NOT NULL, status TEXT NOT NULL,
                    sample_rate INTEGER NOT NULL, duration_seconds REAL NOT NULL,
                    peak_dbfs REAL NOT NULL, rms_dbfs REAL NOT NULL,
                    clip_fraction REAL NOT NULL, sha256 TEXT NOT NULL,
                    created_utc TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(id)
                );
                CREATE INDEX IF NOT EXISTS ix_recording_session
                ON recordings(session_id);
            """)

    @contextmanager
    def _db(self):
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
        finally:
            conn.close()

    def new_session(self, callsign: str, consent: bool, notes: str = "") -> dict:
        call = normalized_call(callsign)
        if consent is not True:
            raise WorkbenchError("Permission from the speaker is required to record a dataset.")
        if not isinstance(notes, str) or len(notes) > 500:
            raise WorkbenchError("Session note too long")
        sid = uuid4().hex
        with self._lock, self._db() as db:
            db.execute("INSERT INTO sessions VALUES (?,?,?,?,?)",
                       (sid, call, 1, notes, utc_now()))
            db.commit()
        (self.base / sid).mkdir(mode=0o700)
        return self.session(sid)

    def session(self, sid: str) -> dict:
        validate_id(sid)
        with self._db() as db:
            row = db.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()
            if row is None:
                raise WorkbenchError("Session not found", 404)
            recs = db.execute(
                "SELECT * FROM recordings WHERE session_id=? ORDER BY created_utc, rowid", (sid,)
            ).fetchall()
        session = dict(row)
        session["consent"] = bool(session["consent"])
        session["recordings"] = [dict(r) for r in recs]
        session["enrollment"] = enrollment_status(session["recordings"])
        session["prompts"] = [
            {**p, "text": prompt_text(p, session["callsign"])} for p in PROMPTS
        ]
        return session

    def recent(self, callsign: str) -> list[dict]:
        call = normalized_call(callsign)
        with self._db() as db:
            rows = db.execute(
                """SELECT s.id, s.callsign, s.created_utc,
                   COUNT(r.id) AS takes, SUM(CASE WHEN r.status='keep' THEN 1 ELSE 0 END) AS kept
                   FROM sessions s LEFT JOIN recordings r ON s.id=r.session_id
                   WHERE s.callsign=?
                   GROUP BY s.id ORDER BY s.created_utc DESC LIMIT 20""", (call,)
            ).fetchall()
        return [dict(row) for row in rows]

    def add_recording(self, sid: str, prompt_id: str, wav_data: bytes, notes: str = "") -> dict:
        session = self.session(sid)
        if prompt_id not in PROMPT_MAP:
            raise WorkbenchError("Unknown prompt")
        if not isinstance(notes, str) or len(notes) > 500:
            raise WorkbenchError("Recording notes too long")
        if not (.3 <= len(wav_data) <= MAX_AUDIO):
            raise WorkbenchError("Recording too large or empty")
        stats = inspect_pcm_wav(wav_data)
        max_prompt_seconds = (MAX_DURATION if PROMPT_MAP[prompt_id]["tier"] == "core"
                              else MAX_SHORT_DURATION)
        if stats["duration_seconds"] > max_prompt_seconds:
            raise WorkbenchError(f"Recording exceeds {max_prompt_seconds:g}s limit for this prompt")
        rid = uuid4().hex
        record_dir = self.base / sid / rid
        record_dir.mkdir(mode=0o700)
        try:
            source = record_dir / "source.wav"
            source.write_bytes(wav_data)
            source.chmod(0o600)
            for rate in (16000, 8000):
                derived = record_dir / f"pcm-{rate}.wav"
                convert_audio(source, derived, rate)
                derived.chmod(0o600)
            with self._lock, self._db() as db:
                db.execute(
                    """INSERT INTO recordings
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        rid, sid, prompt_id,
                        prompt_text(PROMPT_MAP[prompt_id], session["callsign"]),
                        notes, "keep", stats["sample_rate"], stats["duration_seconds"],
                        stats["peak_dbfs"], stats["rms_dbfs"], stats["clip_fraction"],
                        stats["sha256"], utc_now(),
                    ),
                )
                db.commit()
        except Exception:
            shutil.rmtree(record_dir, ignore_errors=True)
            raise
        return self.recording(rid)

    def recording(self, rid: str) -> dict:
        validate_id(rid)
        with self._db() as db:
            row = db.execute("SELECT * FROM recordings WHERE id=?", (rid,)).fetchone()
        if row is None:
            raise WorkbenchError("Recording not found", 404)
        return dict(row)

    def set_review(self, rid: str, status: str) -> dict:
        if status not in ("keep", "reject"):
            raise WorkbenchError("Review must be keep or reject")
        self.recording(rid)
        with self._lock, self._db() as db:
            db.execute("UPDATE recordings SET status=? WHERE id=?", (status, rid))
            db.commit()
        return self.recording(rid)

    def audio_path(self, rid: str, fmt: str = "source") -> Path:
        rec = self.recording(rid)
        names = {"source": "source.wav", "16k": "pcm-16000.wav", "8k": "pcm-8000.wav"}
        if fmt not in names:
            raise WorkbenchError("Unknown audio variant")
        path = self.base / rec["session_id"] / rec["id"] / names[fmt]
        if not path.is_file():
            raise WorkbenchError("Audio file missing", 404)
        return path

    def delete_take(self, rid: str) -> dict:
        rec = self.recording(rid)
        with self._lock, self._db() as db:
            db.execute("DELETE FROM recordings WHERE id=?", (rid,))
            db.commit()
        shutil.rmtree(self.base / rec["session_id"] / rid, ignore_errors=True)
        return {"deleted": rid}

    def write_export(self, sid: str, fileobj) -> None:
        session = self.session(sid)
        with zipfile.ZipFile(fileobj, "w", compression=zipfile.ZIP_DEFLATED,
                             compresslevel=5) as zipf:
            zipf.writestr("manifest.json", json.dumps({
                "schema": 1, "exported_utc": utc_now(),
                "session": {k: v for k, v in session.items() if k not in ("recordings", "prompts")},
                "recordings": session["recordings"],
                "enrollment": session["enrollment"],
                "prompt_catalog": [{"id": p["id"], "tier": p["tier"],
                                    "kind": p["kind"]} for p in PROMPTS],
                "codec_identity_note": "Callsign is metadata only; not encoded in acoustic units",
            }, indent=2) + "\n")
            for rec in session["recordings"]:
                for name, tag in (("source", "raw"), ("8k", "8k"), ("16k", "16k")):
                    zipf.write(self.audio_path(rec["id"], name),
                               f"audio/{rec['id']}/{tag}.wav")


class WorkbenchHandler(BaseHTTPRequestHandler):
    server_version = "PhonelinkWorkbench/0.1"

    @property
    def store(self) -> WorkbenchStore:
        return self.server.store  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args):
        # Request targets can contain notes or callsigns. Do not log them.
        print(f"[workbench] {self.address_string()} {self.command} {self.path.split('?')[0]}",
              file=sys.stderr)

    def _headers(self, status: int, mime: str, length: int, extra: dict | None = None):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "connect-src 'self'; media-src 'self' blob:; worker-src 'self'; "
            "img-src 'self' data:; object-src 'none'; base-uri 'none'; form-action 'self'"
        )
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()

    def _raw(self, body: bytes, mime: str, status: int = 200,
             extra: dict | None = None):
        self._headers(status, mime, len(body), extra)
        self.wfile.write(body)

    def _json(self, obj, status=200):
        self._raw(json.dumps(obj, separators=(",", ":")).encode("utf-8"),
                  "application/json; charset=utf-8", status)

    def _body(self, limit: int) -> bytes:
        try:
            length = int(self.headers["Content-Length"])
        except (TypeError, ValueError):
            raise WorkbenchError("Content-Length required", 411)
        if not 0 < length <= limit:
            raise WorkbenchError("Request body exceeds maximum", 413)
        # Avoid oversized request bodies and indefinite chunked encoding.
        if self.headers.get("Transfer-Encoding"):
            raise WorkbenchError("Chunked body unsupported")
        data = self.rfile.read(length)
        if len(data) != length:
            raise WorkbenchError("Truncated request")
        return data

    def _request_json(self):
        data = self._body(MAX_JSON)
        try:
            value = json.loads(data)
        except (ValueError, UnicodeDecodeError):
            raise WorkbenchError("Invalid JSON")
        if not isinstance(value, dict):
            raise WorkbenchError("Expected JSON object")
        return value

    def _origin(self):
        origin = self.headers.get("Origin")
        if origin:
            target = f"http://{self.headers.get('Host', '')}"
            if origin != target:
                raise WorkbenchError("Cross-origin requests are disabled", 403)

    def do_GET(self):
        self._dispatch(self._get)

    def _get(self):
        url = urlparse(self.path)
        path = url.path
        if path in ("/", "/index.html", "/assets/app.js", "/assets/style.css", "/assets/recorder-worklet.js"):
            route = {
                "/": ("index.html", "text/html; charset=utf-8"),
                "/index.html": ("index.html", "text/html; charset=utf-8"),
                "/assets/app.js": ("app.js", "application/javascript; charset=utf-8"),
                "/assets/style.css": ("style.css", "text/css; charset=utf-8"),
                "/assets/recorder-worklet.js": ("recorder-worklet.js", "application/javascript; charset=utf-8"),
            }
            name, mime = route[path]
            raw = files("phonelink").joinpath(f"web/{name}").read_bytes()
            return self._raw(raw, mime)
        if path == "/live-lab":
            from .live_lab import LIVE_LAB_HTML
            return self._raw(LIVE_LAB_HTML.encode("utf-8"), "text/html; charset=utf-8")
        if path == "/assets/live-lab.css":
            from .live_lab import LIVE_LAB_CSS
            return self._raw(LIVE_LAB_CSS.encode("utf-8"), "text/css; charset=utf-8")
        if path == "/assets/live-lab.js":
            from .live_lab import LIVE_LAB_JS
            return self._raw(LIVE_LAB_JS.encode("utf-8"), "application/javascript; charset=utf-8")
        if path == "/api/live-lab/status":
            return self._json(self.server.live_lab.status())
        if path == "/api/health":
            return self._json({"ok": True, "storage": "local", "version": 1})
        if path == "/api/prompts":
            return self._json(PROMPTS)
        if path == "/api/lab/models":
            return self._json(self.server.lab.models())
        if re.fullmatch(r"/api/voice-tts/session/[0-9a-f]{32}",path):
            sid=path.split("/")[-1]
            return self._json(self.server.voice_tts.status(sid))
        if re.fullmatch(r"/api/voice-tts/session/[0-9a-f]{32}/review",path):
            sid=path.split("/")[-2]
            return self._json(self.server.voice_tts.manifest(sid))
        if re.fullmatch(r"/api/voice-tts/jobs/[0-9a-f]{32}",path):
            return self._json(self.server.voice_tts.job(path.rsplit("/",1)[-1]))
        if re.fullmatch(r"/api/voice-tts/session/[0-9a-f]{32}/log",path):
            sid=path.split("/")[-2]
            return self._json({"log":self.server.voice_tts.train_log(sid)})
        if re.fullmatch(r"/api/voice-tts/session/[0-9a-f]{32}/clips/[0-9a-f]{32}\.wav",path):
            parts=path.split("/")
            sid=parts[4];cid=parts[-1][:-4]
            audio=self.server.voice_tts.clip_path(sid,cid)
            self._headers(200,"audio/wav",audio.stat().st_size)
            with audio.open("rb") as fd:shutil.copyfileobj(fd,self.wfile)
            return
        if re.fullmatch(r"/api/voice-tts/session/[0-9a-f]{32}/generated/[0-9a-f]{32}\.wav",path):
            parts=path.split("/")
            sid=parts[4];gid=parts[-1][:-4]
            audio=self.server.voice_tts.generated_path(sid,gid)
            self._headers(200,"audio/wav",audio.stat().st_size)
            with audio.open("rb") as fd:shutil.copyfileobj(fd,self.wfile)
            return
        if re.fullmatch(r"/api/lab/jobs/[0-9a-f]{32}", path):
            return self._json(self.server.lab.job(path.rsplit("/", 1)[-1]))
        if re.fullmatch(r"/api/lab/previews/[0-9a-f]{32}/(?:source|decoded)\.wav", path):
            parts=path.split("/")
            filename=parts[-1]
            preview_id=parts[-2]
            file=self.server.lab.preview_file(preview_id, filename)
            self._headers(200,"audio/wav",file.stat().st_size)
            with file.open("rb") as stream:
                shutil.copyfileobj(stream,self.wfile)
            return
        if path == "/api/sessions":
            call = parse_qs(url.query).get("callsign", [""])[0]
            return self._json(self.store.recent(call))
        if re.fullmatch(r"/api/session/[0-9a-f]{32}", path):
            return self._json(self.store.session(path.rsplit("/", 1)[-1]))
        if re.fullmatch(r"/api/session/[0-9a-f]{32}/export", path):
            sid = path.split("/")[3]
            with tempfile.TemporaryFile() as temp:
                self.store.write_export(sid, temp)
                temp.seek(0, os.SEEK_END)
                n = temp.tell()
                temp.seek(0)
                call = self.store.session(sid)["callsign"].replace("/", "-")
                self._headers(200, "application/zip", n, {
                    "Content-Disposition": f'attachment; filename="phonelink-{call}-{sid[:8]}.zip"'
                })
                shutil.copyfileobj(temp, self.wfile, 1024 * 256)
            return
        if re.fullmatch(r"/api/recordings/[0-9a-f]{32}/audio", path):
            rid = path.split("/")[3]
            kind = parse_qs(url.query).get("variant", ["source"])[0]
            file = self.store.audio_path(rid, kind)
            n = file.stat().st_size
            self._headers(200, "audio/wav", n)
            with file.open("rb") as stream:
                shutil.copyfileobj(stream, self.wfile)
            return
        raise WorkbenchError("Unknown route", 404)

    def do_POST(self):
        self._dispatch(self._post)

    def _post(self):
        self._origin()
        url = urlparse(self.path)
        if re.fullmatch(r"/api/voice-tts/session/[0-9a-f]{32}/setup",url.path):
            sid=url.path.split("/")[4]
            self._request_json()
            return self._json(self.server.voice_tts.setup(sid),202)
        if re.fullmatch(r"/api/voice-tts/session/[0-9a-f]{32}/prepare",url.path):
            sid=url.path.split("/")[4]
            self._request_json() # Require explicit POST from a same-origin UI.
            return self._json(self.server.voice_tts.prepare(sid),202)
        if re.fullmatch(r"/api/voice-tts/session/[0-9a-f]{32}/clips/[0-9a-f]{32}/review",url.path):
            parts=url.path.split("/")
            data=self._request_json()
            return self._json(self.server.voice_tts.review(
                parts[4],parts[6],data.get("transcript",""),
                data.get("reviewed",False),data.get("split","train")))
        if re.fullmatch(r"/api/voice-tts/session/[0-9a-f]{32}/export",url.path):
            sid=url.path.split("/")[4]
            self._request_json()
            return self._json(self.server.voice_tts.export_f5(sid))
        if re.fullmatch(r"/api/voice-tts/session/[0-9a-f]{32}/finetune",url.path):
            sid=url.path.split("/")[4]
            data=self._request_json()
            return self._json(self.server.voice_tts.finetune(
                sid,data.get("epochs",1)),202)
        if re.fullmatch(r"/api/voice-tts/session/[0-9a-f]{32}/speak",url.path):
            sid=url.path.split("/")[4]
            data=self._request_json()
            return self._json(self.server.voice_tts.speak(
                sid,data.get("text",""),data.get("finetuned",False),
                data.get("pronunciation","raw")),202)
        if re.fullmatch(r"/api/voice-tts/session/[0-9a-f]{32}/compare-rfsim",url.path):
            sid=url.path.split("/")[4]
            data=self._request_json()
            return self._json(self.server.voice_tts.compare(
                sid,data.get("text",""),data.get("pronunciation","letters")),202)
        if url.path == "/api/live-lab/run":
            return self._json(self.server.live_lab.run(self._request_json()))
        if url.path == "/api/lab/train":
            payload=self._request_json()
            return self._json(self.server.lab.start_training(
                payload.get("session_id", ""), payload.get("size", 64)), 202)
        if url.path == "/api/lab/tts":
            payload=self._request_json()
            return self._json(self.server.lab.tts(
                payload.get("text", ""), payload.get("voice", "en-us"),
                payload.get("model_id", ""),payload.get("bitrate", 900)), 201)
        if url.path == "/api/lab/audition":
            payload=self._request_json()
            return self._json(self.server.lab.audition_recording(
                payload.get("recording_id", ""), payload.get("model_id", ""),
                payload.get("bitrate", 900)),201)
        if url.path == "/api/sessions":
            data = self._request_json()
            return self._json(self.store.new_session(
                data.get("callsign", ""), data.get("consent", False),
                data.get("notes", "")
            ), 201)
        if re.fullmatch(r"/api/session/[0-9a-f]{32}/recordings", url.path):
            sid = url.path.split("/")[3]
            q = parse_qs(url.query)
            prompt = q.get("prompt_id", [""])[0]
            notes = q.get("notes", [""])[0]
            if not prompt or prompt not in PROMPT_MAP:
                raise WorkbenchError("Unknown prompt")
            if len(notes) > 500:
                raise WorkbenchError("Recording notes too long")
            return self._json(self.store.add_recording(
                sid, prompt, self._body(MAX_AUDIO), notes
            ), 201)
        if re.fullmatch(r"/api/recordings/[0-9a-f]{32}/review", url.path):
            rid = url.path.split("/")[3]
            return self._json(self.store.set_review(
                rid, self._request_json().get("status", "")
            ))
        raise WorkbenchError("Unknown route", 404)

    def do_DELETE(self):
        self._dispatch(self._delete)

    def _delete(self):
        self._origin()
        url = urlparse(self.path)
        if re.fullmatch(r"/api/recordings/[0-9a-f]{32}", url.path):
            return self._json(self.store.delete_take(url.path.split("/")[3]))
        raise WorkbenchError("Unknown route", 404)

    def _dispatch(self, func):
        try:
            func()
        except (WorkbenchError, LabError, TTSLabError) as e:
            self._json({"error": str(e)}, e.status)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:
            # Internal details must not leak into browser responses.
            import traceback
            traceback.print_exc()
            try:
                self._json({"error": "Internal server error"}, 500)
            except OSError:
                pass


def make_server(host: str, port: int, dataset_path: str | Path, *, allow_remote: bool = False) -> ThreadingHTTPServer:
    if not allow_remote and host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("For security, bind only to localhost and use an SSH tunnel for remote access (or pass --allow-remote).")
    server = ThreadingHTTPServer((host, port), WorkbenchHandler)
    server.store = WorkbenchStore(dataset_path)
    server.lab = LabService(server.store)
    server.voice_tts = VoiceTTSService(server.store)
    from .live_lab import LiveLabService
    server.live_lab = LiveLabService()
    server.daemon_threads = True
    return server


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5087)
    p.add_argument("--data-dir", type=Path, default=Path.cwd() / "datasets")
    p.add_argument("--allow-remote", action="store_true", help="Allow binding to a non-localhost interface such as 0.0.0.0")
    args = p.parse_args()
    os.umask(0o077)
    server = make_server(args.host, args.port, args.data_dir, allow_remote=args.allow_remote)
    print(f"Phonelink training workbench: http://{args.host}:{server.server_port}/", flush=True)
    print(f"Private recordings: {server.store.base}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
