"""Proof-of-concept LPC acoustic-unit tokenizer (audio in, audio out).

This is intentionally a non-neural *acoustic* codec. It does not parse words,
so fillers, unusual pronunciations and speech prosody are never normalized by
an ASR language model. Quality is experimental, not comparable to Mimi/LPCNet.

Wire data: 3 bytes per 20 ms (=1200 source bits/s), plus a 12-byte file
header, excluding RF frame and FEC overhead. One byte codebook index, one
pitch period in samples (zero = unvoiced), one log-energy byte.

The vector quantizer is trained on local WAV data. Decoder needs a shared
codebook file distributed out-of-band. This is a computer baseline, *not* a
working K6 encoder/decoder and *not* a speaker-disentangled representation.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import struct
import wave

import numpy as np
from scipy import signal

RATE = 8000
FRAME = 160
ORDER = 10
HEADER = struct.Struct(">4s4sI")
MAGIC = b"PAU1"
SOURCE_BPS = 1200


def read_wav(path: str | Path) -> np.ndarray:
    """Load PCM 16-bit mono/stereo WAV; resample to 8kHz."""
    with wave.open(str(path), "rb") as f:
        channels = f.getnchannels()
        rate = f.getframerate()
        width = f.getsampwidth()
        if width != 2 or channels not in (1, 2) or rate <= 0:
            raise ValueError("16-bit mono/stereo PCM WAV required")
        raw = f.readframes(f.getnframes())
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float64)
    samples = samples.reshape(-1, channels).mean(axis=1) / 32768.0
    if rate != RATE:
        from math import gcd
        g = gcd(rate, RATE)
        samples = signal.resample_poly(samples, RATE // g, rate // g)
    return samples


def save_wav(path: str | Path, samples: np.ndarray) -> None:
    samples = np.asarray(samples, dtype=np.float64)
    samples = np.nan_to_num(samples, nan=0, posinf=0, neginf=0)
    pcm = (np.clip(samples, -1.0, 0.9999) * 32768).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(pcm.tobytes())


def _autocorr(x: np.ndarray, order: int) -> np.ndarray:
    return np.array([np.dot(x[:len(x)-lag], x[lag:]) for lag in range(order+1)])


def _reflection_coefficients(x: np.ndarray) -> np.ndarray:
    """Levinson-Durbin LPC reflection coefficients, bounded for stability."""
    r = _autocorr(x * np.hamming(len(x)), ORDER)
    if r[0] < 1e-7:
        return np.zeros(ORDER)
    a = np.array([1.])
    error = float(r[0]) + 1e-8
    reflection = np.empty(ORDER)
    for i in range(1, ORDER + 1):
        cross = float(r[i] + np.dot(a[1:], r[1:i][::-1]))
        k = float(np.clip(-cross / max(error, 1e-8), -0.95, 0.95))
        reflection[i-1] = k
        a = np.r_[a, 0.] + np.r_[0., a[::-1]] * k
        error *= max(1. - k*k, 1e-4)
    return reflection


def _coefficients_from_reflection(k: np.ndarray) -> np.ndarray:
    a = np.array([1.])
    for v in k:
        a = np.r_[a, 0.] + np.r_[0., a[::-1]] * float(v)
    return a


@dataclass(frozen=True)
class Features:
    spectrum: np.ndarray
    pitch_period: np.ndarray
    energy: np.ndarray

    @property
    def frames(self):
        return len(self.energy)


def analyze(samples: np.ndarray) -> Features:
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 1 or not len(samples) or not np.all(np.isfinite(samples)):
        raise ValueError("nonempty finite mono PCM required")
    padding = (-len(samples)) % FRAME
    frames = np.pad(samples, (0, padding)).reshape(-1, FRAME)
    spectrum = np.empty((len(frames), ORDER), dtype=np.float32)
    pitch = np.zeros(len(frames), dtype=np.uint8)
    level = np.zeros(len(frames), dtype=np.uint8)
    for i, frame in enumerate(frames):
        rms = float(np.sqrt(np.mean(frame**2)))
        if rms < 1e-4:
            spectrum[i] = 0
            continue
        spectrum[i] = _reflection_coefficients(frame)
        # Nonlinear dB quantization. 0 means silence, 1..255 spans -72..0 dBFS.
        level[i] = int(np.clip(np.rint(1 + 254 * (20*np.log10(rms) + 72) / 72), 1, 255))
        best = (0., 0)
        x = frame - np.mean(frame)
        for lag in range(24, 161):
            a, b = x[:-lag], x[lag:]
            den = np.sqrt(np.dot(a, a)*np.dot(b, b)) + 1e-9
            score = float(np.dot(a, b)/den)
            if score > best[0]:
                best = (score, lag)
        if best[0] >= .55:
            pitch[i] = best[1]
    return Features(spectrum, pitch, level)


@dataclass(frozen=True)
class Codebook:
    centers: np.ndarray

    def __post_init__(self):
        centers = np.asarray(self.centers, dtype=np.float32)
        if centers.ndim != 2 or centers.shape[1] != ORDER or not 1 <= len(centers) <= 256:
            raise ValueError("codebook must be N x 10 with 1..256 entries")
        if not np.all(np.isfinite(centers)) or np.any(abs(centers) > .95):
            raise ValueError("invalid LPC reflection coefficients")
        object.__setattr__(self, "centers", centers)

    @property
    def tag(self) -> bytes:
        return sha256(self.centers.astype("<f4").tobytes()).digest()[:4]

    def save(self, path: str | Path):
        np.savez_compressed(path, centers=self.centers, version=np.array([1], dtype=np.uint8))

    @staticmethod
    def load(path: str | Path) -> "Codebook":
        with np.load(path, allow_pickle=False) as data:
            if data["version"].tolist() != [1]:
                raise ValueError("unsupported codebook version")
            return Codebook(data["centers"])


def train(features: Features, *, size: int = 64, seed: int = 1, iterations: int = 30) -> Codebook:
    if not 1 <= size <= 256:
        raise ValueError("size must be in 1..256")
    x = features.spectrum
    rng = np.random.default_rng(seed)
    # Include zero/silence as an explicit centroid if training data contains it.
    non_silent = x[features.energy > 0]
    if len(non_silent) < size:
        raise ValueError("not enough voiced/non-silent training frames")
    choose = rng.choice(len(non_silent), size=size, replace=False)
    centers = non_silent[choose].astype(np.float32)
    for _ in range(iterations):
        dist = ((non_silent[:, None, :] - centers[None, :, :])**2).sum(axis=2)
        labels = np.argmin(dist, axis=1)
        next_centers = centers.copy()
        for i in range(size):
            members = non_silent[labels == i]
            if len(members):
                next_centers[i] = np.mean(members, axis=0)
        if np.allclose(centers, next_centers, atol=1e-5):
            break
        centers = next_centers
    return Codebook(np.clip(centers, -.95, .95))


def encode(features: Features, model: Codebook) -> bytes:
    distances = ((features.spectrum[:, None, :] - model.centers[None, :, :])**2).sum(axis=2)
    labels = np.argmin(distances, axis=1).astype(np.uint8)
    frames = np.column_stack((labels, features.pitch_period, features.energy)).astype(np.uint8)
    return HEADER.pack(MAGIC, model.tag, features.frames) + frames.tobytes()


def unpack(payload: bytes, model: Codebook) -> np.ndarray:
    if len(payload) < HEADER.size:
        raise ValueError("truncated acoustic header")
    magic, tag, frames = HEADER.unpack_from(payload)
    if magic != MAGIC:
        raise ValueError("bad acoustic magic")
    if tag != model.tag:
        raise ValueError("incompatible acoustic dictionary")
    if len(payload) != HEADER.size + 3 * frames:
        raise ValueError("wrong acoustic unit length")
    units = np.frombuffer(payload, dtype=np.uint8, offset=HEADER.size).reshape(-1, 3)
    if len(units) and (np.any(units[:, 0] >= len(model.centers)) or
                       np.any((units[:,1] != 0) & (units[:,1] < 24))):
        raise ValueError("out-of-range acoustic unit")
    return units


def synthesize(payload: bytes, model: Codebook, *, seed: int = 1) -> np.ndarray:
    units = unpack(payload, model)
    rng = np.random.default_rng(seed)
    out = np.zeros(len(units) * FRAME, dtype=np.float64)
    elapsed = 0
    previous_period = 80
    for index, pitch, level in units:
        off = elapsed
        elapsed += FRAME
        if level == 0:
            continue
        # LPC synthesis with mixed excitation (source-filter speech model).
        period = int(pitch)
        if period:
            previous_period = period
            pulse = ((np.arange(FRAME) + off) % period == 0).astype(float)
            excitation = pulse + 0.06*rng.standard_normal(FRAME)
        else:
            excitation = rng.standard_normal(FRAME)
        coeff = _coefficients_from_reflection(model.centers[int(index)])
        frame = signal.lfilter([1.0], coeff, excitation)
        target_db = -72.0 + 72.0*(int(level)-1)/254.0
        target_rms = 10 ** (target_db/20.0)
        present_rms = float(np.sqrt(np.mean(frame**2)))
        if present_rms > 1e-10:
            frame *= target_rms / present_rms
        out[off:off+FRAME] = frame
    # Gentle 5ms smoothing of frame-edge discontinuities.
    kernel = np.ones(40)/40.
    out = signal.fftconvolve(out, kernel, mode="same")
    return np.clip(out, -1, 1)


def measure(payload: bytes, frames: int, model: Codebook) -> dict:
    return {
        "frames": frames,
        "duration_s": round(frames * FRAME / RATE, 3),
        "source_bitrate_bps": SOURCE_BPS,
        "payload_bytes": len(payload) - HEADER.size,
        "container_bytes": len(payload),
        "codebook_entries": len(model.centers),
        "codebook_file_approx_bytes": len(model.centers)*ORDER*4,
        "codebook_tag": model.tag.hex(),
        "note": "Not RF bitrate; no modem/FEC/framing. Voice quality unvalidated.",
    }
