"""Persistent warm subprocess workers for Voice-Actor (Whisper TX + KittenTTS RX).

Keeping Whisper-small.en and KittenTTS ONNX loaded in memory avoids a ~1.5-2.0 s
cold start per over and enables responsive ~300-450 ms phrase-level streaming.
Works identically whether Faster-Whisper / KittenTTS live in the main Python
environment or in separate optional virtualenvs (via `phonelink.paths`).
"""
from __future__ import annotations

import base64
import json
import subprocess
import threading
import numpy as np

from .air_proto import TEMPO_LEVELS
from .paths import (
    find_kitten_python,
    find_kitten_repo,
    find_kitten_snapshot,
    find_voice_python,
)

_WHISPER_SERVER_CODE = r"""
import base64, json, os, sys, numpy as np
from faster_whisper import WhisperModel

pref = os.environ.get("PHONELINK_WHISPER_MODEL", "").strip()
cands = [pref] if pref else ["base.en", "small.en"]
model = None
last_err = None
for name in cands:
    try:
        model = WhisperModel(name, device="cpu", compute_type="int8", cpu_threads=4, local_files_only=True)
        break
    except Exception as e:
        last_err = e
if model is None:
    raise RuntimeError(f"Could not load local faster-whisper model ({cands}): {last_err}")
sys.stdout.write(json.dumps({"ready": True}) + "\n")
sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        req = json.loads(line)
        pcm = np.frombuffer(base64.b64decode(req["pcm_b64"]), dtype=np.int16).astype(np.float32) / 32768.0
        dur = len(pcm) / 16000.0
        segs, _ = model.transcribe(
            pcm,
            beam_size=int(req.get("beam_size", 3)),
            initial_prompt=req.get("prompt"),
            word_timestamps=True,
            condition_on_previous_text=False,
            # Silence, hum and clicks otherwise come back as confident text (stock
            # subtitle lines, or words echoed from the prompt) and go on air.
            vad_filter=True,
            # Bound the retries: the default six-step fallback can stall for tens of seconds.
            temperature=[0.0, 0.4],
        )
        segs = [s for s in segs if s.no_speech_prob <= 0.5]
        txt = " ".join(s.text.strip() for s in segs).strip()
        probs = [float(w.probability) for s in segs for w in (s.words or [])]
        resp = {
            "ok": True,
            "text": txt,
            "dur": round(dur, 3),
            "mean_prob": round(float(np.mean(probs)), 3) if probs else 0.0,
            "min_prob": round(float(np.min(probs)), 3) if probs else 0.0,
            "low_conf": sum(1 for p in probs if p < 0.6),
        }
    except Exception as e:
        resp = {"ok": False, "error": str(e)}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"""


def _kitten_server_code(snap_path: str, repo_path: str | None) -> str:
    repo_line = f"sys.path.insert(0, {repo_path!r})\n" if repo_path else ""
    return f"""
import base64, json, os, sys
from pathlib import Path
import numpy as np, onnxruntime as ort
{repo_line}import espeakng_loader, phonemizer
from phonemizer.backend.espeak.wrapper import EspeakWrapper

EspeakWrapper.set_library(espeakng_loader.get_library_path())
os.environ["ESPEAK_DATA_PATH"] = espeakng_loader.get_data_path()
if hasattr(EspeakWrapper, "set_data_path"):
    EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
try:
    from kittenml.kittentts_legacy.onnx_model import TextCleaner, basic_english_tokenize
except ImportError:
    from kittentts.onnx_model import TextCleaner, basic_english_tokenize

phon = phonemizer.backend.EspeakBackend(language="en-us", preserve_punctuation=True, with_stress=True)
cleaner = TextCleaner()
snap = Path({snap_path!r})
cfg = json.loads((snap / "config.json").read_text())
voices = np.load(snap / "voices.npz")
onnx_files = sorted(snap.glob("*.onnx"))
sess = ort.InferenceSession(str(onnx_files[0]), providers=["CPUExecutionProvider"])

sys.stdout.write(json.dumps({{"ready": True}}) + "\\n")
sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        req = json.loads(line)
        op = req["op"]
        if op == "phonemize":
            t = req.get("text", "")
            p = phon.phonemize([t if t.strip() else "."])[0]
            ids = cleaner(" ".join(basic_english_tokenize(p)))
            resp = {{"ok": True, "ids": ids}}
        elif op == "synthesize":
            toks = req["ids"]
            vk = req["voice"]
            inp = np.array([[0] + toks + [10, 0]], dtype=np.int64)
            ref_id = min(len(toks), voices[vk].shape[0] - 1)
            style = voices[vk][ref_id:ref_id + 1].astype(np.float32)
            sp = float(cfg["speed_priors"].get(vk, 1.0)) * float(req["speed"])
            audio = sess.run(None, {{"input_ids": inp, "style": style, "speed": np.array([sp], dtype=np.float32)}})[0]
            audio = audio[..., :-800] if len(audio) > 2400 else audio
            audio = np.concatenate([audio, np.zeros(2400, dtype=audio.dtype)])  # 100 ms tail pad so players don't clip
            audio = audio / max(float(np.max(np.abs(audio))), 1e-9) * 0.85
            pcm = np.clip(np.round(audio * 32767.0), -32768, 32767).astype(np.int16)
            resp = {{"ok": True, "sr": 24000, "pcm_b64": base64.b64encode(pcm.tobytes()).decode("ascii")}}
        else:
            resp = {{"ok": False, "error": f"unknown op {{op!r}}"}}
    except Exception as e:
        resp = {{"ok": False, "error": str(e)}}
    sys.stdout.write(json.dumps(resp) + "\\n")
    sys.stdout.flush()
"""


class _JsonLineWorker:
    """Thread-safe persistent JSON-line subprocess worker with automatic restart."""

    def __init__(self, name: str, build_cmd):
        self.name = name
        self._build_cmd = build_cmd
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None

    def _ensure_started_unlocked(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        cmd = self._build_cmd()
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        assert self._proc.stdout is not None
        ready_line = self._proc.stdout.readline()
        if not ready_line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            self._close_unlocked()
            raise RuntimeError(f"{self.name} worker failed to start: {err.strip()}")
        msg = json.loads(ready_line)
        if not msg.get("ready"):
            self._close_unlocked()
            raise RuntimeError(f"{self.name} worker unexpected startup: {ready_line.strip()}")

    def warmup(self) -> None:
        with self._lock:
            self._ensure_started_unlocked()

    def call(self, payload: dict) -> dict:
        with self._lock:
            self._ensure_started_unlocked()
            assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
            try:
                self._proc.stdin.write(json.dumps(payload) + "\n")
                self._proc.stdin.flush()
                line = self._proc.stdout.readline()
            except OSError:
                line = ""
            if not line:
                # One clean auto-restart attempt
                self._close_unlocked()
                self._ensure_started_unlocked()
                assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
                self._proc.stdin.write(json.dumps(payload) + "\n")
                self._proc.stdin.flush()
                line = self._proc.stdout.readline()
                if not line:
                    err = self._proc.stderr.read() if self._proc.stderr else ""
                    raise RuntimeError(f"{self.name} worker exited unexpectedly: {err.strip()}")
            resp = json.loads(line)
            if not resp.get("ok"):
                raise RuntimeError(resp.get("error", f"{self.name} worker error"))
            return resp

    def _close_unlocked(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.terminate()
                self._proc.wait(timeout=2)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None

    def close(self) -> None:
        with self._lock:
            self._close_unlocked()


class WarmVoiceActorPool:
    """Manages persistent warm Whisper TX and KittenTTS RX workers."""

    def __init__(self):
        self._whisper = _JsonLineWorker("whisper-tx", self._whisper_cmd)
        self._kitten = _JsonLineWorker("kitten-rx", self._kitten_cmd)

    @staticmethod
    def _whisper_cmd() -> list[str]:
        py = find_voice_python()
        if not py:
            raise RuntimeError("Voice-Actor TX requires faster-whisper (set PHONELINK_VOICE_PYTHON or install faster-whisper)")
        return [py, "-u", "-c", _WHISPER_SERVER_CODE]

    @staticmethod
    def _kitten_cmd() -> list[str]:
        py = find_kitten_python()
        snap = find_kitten_snapshot()
        if not py or not snap:
            raise RuntimeError("Voice-Actor requires onnxruntime + local KittenTTS snapshot (set PHONELINK_KITTEN_MODEL_DIR)")
        repo = find_kitten_repo()
        return [py, "-u", "-c", _kitten_server_code(str(snap), str(repo) if repo else None)]

    def warmup_async(self) -> None:
        def _bg():
            for w in (self._kitten, self._whisper):
                try:
                    w.warmup()
                except Exception:
                    pass
        threading.Thread(target=_bg, daemon=True).start()

    def transcribe_pcm16(self, pcm_16k: np.ndarray, *, prompt: str | None = None, beam_size: int = 3) -> dict:
        arr = np.asarray(pcm_16k, dtype=np.int16).reshape(-1)
        return self._whisper.call({
            "pcm_b64": base64.b64encode(arr.tobytes()).decode("ascii"),
            "prompt": prompt,
            "beam_size": int(beam_size),
        })

    def phonemize(self, text: str) -> list[int]:
        resp = self._kitten.call({"op": "phonemize", "text": text})
        return [int(x) for x in resp["ids"]]

    def synthesize_pcm24k(self, ipa_ids: list[int], voice_key: str, tempo_code: int) -> tuple[np.ndarray, int]:
        speed_mult = TEMPO_LEVELS[tempo_code & 3]
        resp = self._kitten.call({"op": "synthesize", "ids": list(ipa_ids), "voice": voice_key, "speed": speed_mult})
        pcm = np.frombuffer(base64.b64decode(resp["pcm_b64"]), dtype=np.int16).copy()
        return pcm, int(resp["sr"])

    def close(self) -> None:
        self._whisper.close()
        self._kitten.close()
