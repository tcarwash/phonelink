"""Generic, portable model & optional-dependency discovery for Phonelink.

Avoids hardcoded developer paths so the repository can be cloned and run on any
Linux, macOS, or Windows machine. Everything can be overridden via environment
variables or placed inside `./models/`.

Environment variables (all optional):
- `PHONELINK_MODELS_DIR`: Directory containing codec & prior `.pt` files.
- `DATA2G_ROOT`: Path to an unmodified Data2G checkout (for optional Soft-RX Turbo Tap).
- `PHONELINK_VOICE_PYTHON`: Python executable with `faster_whisper` (for optional Voice-Actor TX).
- `PHONELINK_KITTEN_PYTHON`: Python executable with `onnxruntime` + `phonemizer` (for Voice-Actor).
- `PHONELINK_KITTEN_MODEL_DIR`: Local KittenTTS ONNX snapshot dir (`config.json`, `voices.npz`, `*.onnx`).
- `KITTENTTS_ROOT`: Path to KittenTTS Python source if not pip-installed.
"""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent


def _search_roots() -> list[Path]:
    roots: list[Path] = []
    env_dir = os.environ.get("PHONELINK_MODELS_DIR", "").strip()
    if env_dir:
        roots.append(Path(env_dir).expanduser())
    roots.append(REPO_ROOT / "models")
    roots.append(REPO_ROOT / "demo/ccodec/runs")
    return roots


def _first_existing(rel_candidates: list[str]) -> Path | None:
    for base in _search_roots():
        for rel in rel_candidates:
            p = base / rel
            if p.is_file():
                return p
    return None


def find_codec_checkpoints() -> dict[str, Path]:
    """Discover available streaming acoustic codec checkpoints (`r8_225`, `r9_150`)."""
    specs = {
        "r8_225": [
            "r8-stream-225.pt",
            "r8-stream-225-s8-whisper.pt",
            "r8-stream-225-s8-whisper/best.pt",
        ],
        "r9_150": [
            "r9-stream-150.pt",
            "r9-stream-150-s8-whisper.pt",
            "r9-stream-150-s8-whisper/best.pt",
        ],
    }
    found: dict[str, Path] = {}
    for key, cands in specs.items():
        p = _first_existing(cands)
        if p is not None:
            found[key] = p
    return found


def find_prior_checkpoints() -> dict[int, Path]:
    """Discover available Turbo-JSCD MultiDimTokenPriorNet checkpoints keyed by FSQ dims."""
    specs = {
        6: [
            "r8-stream-225-prior.pt",
            "r8-stream-225-prior/best.pt",
        ],
        4: [
            "r9-stream-150-prior.pt",
            "r9-stream-150-prior/best.pt",
        ],
    }
    found: dict[int, Path] = {}
    for dims, cands in specs.items():
        p = _first_existing(cands)
        if p is not None:
            found[dims] = p
    return found


def find_ipa_ctc_checkpoint() -> Path | None:
    """Discover optional direct causal CTC phoneme encoder checkpoint (prefers v2 Whisper-distilled)."""
    return _first_existing([
        "ipa-ctc-stream-v2-whisper.pt",
        "ipa-ctc-stream-v2-whisper/best.pt",
        "ipa-ctc-stream-v1.pt",
        "ipa-ctc-stream-v1/best.pt",
    ])


def find_data2g_root() -> Path | None:
    """Locate an unmodified Data2G Python tree if present (for optional Soft-RX tap)."""
    env_p = os.environ.get("DATA2G_ROOT", "").strip()
    if env_p:
        p = Path(env_p).expanduser()
        if (p / "data2g").is_dir():
            return p
    # Check sibling directories (`../Data2G`, `../data2g`)
    for name in ("Data2G", "data2g"):
        sib = REPO_ROOT.parent / name
        if (sib / "data2g").is_dir():
            return sib
    return None


def _venv_python(venv_dir: Path) -> Path | None:
    for rel in ("bin/python", "Scripts/python.exe"):
        p = venv_dir / rel
        if p.is_file():
            return p
    return None


def find_voice_python() -> str | None:
    """Python executable that can import `faster_whisper` (for optional Voice-Actor TX)."""
    env_py = os.environ.get("PHONELINK_VOICE_PYTHON", "").strip()
    if env_py and Path(env_py).expanduser().is_file():
        return str(Path(env_py).expanduser())
    vp = _venv_python(REPO_ROOT / ".voice-venv")
    if vp is not None:
        return str(vp)
    if importlib.util.find_spec("faster_whisper") is not None:
        return sys.executable
    return None


def find_kitten_python() -> str | None:
    """Python executable that can run KittenTTS ONNX + phonemizer (optional Voice-Actor)."""
    env_py = os.environ.get("PHONELINK_KITTEN_PYTHON", "").strip()
    if env_py and Path(env_py).expanduser().is_file():
        return str(Path(env_py).expanduser())
    kp = _venv_python(REPO_ROOT / ".cantus-tts-venv")
    if kp is not None:
        return str(kp)
    if importlib.util.find_spec("onnxruntime") is not None:
        return sys.executable
    return None


def find_kitten_repo() -> Path | None:
    """Locate optional KittenTTS source checkout if not pip-installed."""
    env_p = os.environ.get("KITTENTTS_ROOT", "").strip()
    if env_p:
        p = Path(env_p).expanduser()
        if p.is_dir():
            return p
    for name in ("KittenTTS", "kittentts"):
        sib = REPO_ROOT.parent / name
        if sib.is_dir():
            return sib
    return None


def find_kitten_snapshot() -> Path | None:
    """Locate local KittenTTS ONNX snapshot (`config.json`, `voices.npz`, `*.onnx`)."""
    env_d = os.environ.get("PHONELINK_KITTEN_MODEL_DIR", "").strip()
    if env_d:
        p = Path(env_d).expanduser()
        if (p / "voices.npz").is_file():
            return p
    for base in _search_roots():
        cand = base / "kitten-tts-nano"
        if (cand / "voices.npz").is_file():
            return cand
    hf_cache = Path.home() / ".cache/huggingface/hub/models--KittenML--kitten-tts-nano-0.8-int8/snapshots"
    if hf_cache.is_dir():
        snaps = sorted([d for d in hf_cache.iterdir() if (d / "voices.npz").is_file()])
        if snaps:
            return snaps[-1]
    return None
