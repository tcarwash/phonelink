"""FARGAN feature extraction and synthesis via RADE's built lpcnet_demo.

Feature frames are 10 ms; lpcnet_demo writes 36 float32 per frame, of which
FARGAN uses the first 20 (18 cepstral bands, pitch, pitch correlation).
We keep those 20. Synthesis pads back to 36 with zeros, as RADE does.
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LPCNET_DEMO = ROOT / "build" / "radae" / "build" / "src" / "lpcnet_demo"
NB_TOTAL = 36
NB_USED = 20
FRAME_S = 0.01


def extract(audio: Path) -> np.ndarray:
    """Any audio file sox can read -> (frames, 20) float32 features."""
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "in.s16"
        feats = Path(tmp) / "f.f32"
        subprocess.run(["sox", str(audio), "-r", "16000", "-c", "1", "-b", "16", "-e", "signed-integer",
                        "-t", "raw", str(raw)], check=True, capture_output=True)
        subprocess.run([str(LPCNET_DEMO), "-features", str(raw), str(feats)], check=True,
                       capture_output=True)
        f = np.fromfile(feats, dtype=np.float32)
    return f.reshape(-1, NB_TOTAL)[:, :NB_USED].copy()


def synthesize(features: np.ndarray, out_wav: Path) -> None:
    """(frames, 20) features -> 16 kHz WAV via FARGAN."""
    f = np.asarray(features, dtype=np.float32)
    if f.ndim != 2 or f.shape[1] != NB_USED:
        raise ValueError("features must be (frames, 20)")
    full = np.zeros((len(f), NB_TOTAL), dtype=np.float32)
    full[:, :NB_USED] = f
    with tempfile.TemporaryDirectory() as tmp:
        fin = Path(tmp) / "f.f32"
        pcm = Path(tmp) / "out.s16"
        full.tofile(fin)
        subprocess.run([str(LPCNET_DEMO), "-fargan-synthesis", str(fin), str(pcm)], check=True,
                       capture_output=True)
        subprocess.run(["sox", "-t", "raw", "-r", "16000", "-c", "1", "-b", "16", "-e", "signed-integer",
                        str(pcm), str(Path(out_wav).resolve())], check=True, capture_output=True)
