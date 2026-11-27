"""Convert RFsim's float WAV to browser PCM without masking FM overload spikes.

Run with RFsim's NumPy/SciPy virtualenv; used only for offline local
playback. Percentile scaling avoids clipping 9% of a challenging FM
channel while preserving transient near-zero-fade discriminator clicks.
This gain stage is a *playback scaling*, not RF receiver AGC calibration.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import wavfile


def convert(source: Path, destination: Path) -> dict:
    fs, data = wavfile.read(source)
    y = np.asarray(data, dtype=np.float64)
    if y.ndim != 1 or y.size == 0 or not np.all(np.isfinite(y)):
        raise ValueError("RFsim output must be nonempty finite mono WAV")
    peak = float(np.max(np.abs(y)))
    percentile = float(np.percentile(np.abs(y), 99.9))
    gain = min(1.0, 0.90 / max(percentile, 1e-12))
    scaled = y * gain
    clipped_fraction = float(np.mean(np.abs(scaled) > 0.98))
    pcm = np.rint(np.clip(scaled, -0.98, 0.98) * 32767).astype(np.int16)
    destination.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(destination, int(fs), pcm)
    return {
        "sample_rate": int(fs),
        "duration_s": round(len(y) / fs, 4),
        "unscaled_peak": round(peak, 4),
        "unscaled_rms": round(float(np.sqrt(np.mean(y*y))), 5),
        "playback_gain": round(gain, 6),
        "clipped_fraction": round(clipped_fraction, 6),
        "playback_level": "99.9th percentile <= 0.90, hard cap 0.98",
    }


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: tts_rfsim_to_pcm.py input_float.wav output_pcm16.wav")
    print(json.dumps(convert(Path(sys.argv[1]), Path(sys.argv[2]))))
