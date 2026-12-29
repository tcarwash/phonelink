"""Sing the channel: prosody-only contour codec (side project).

A 40 ms speech frame becomes one byte: voiced bit + 2-bit energy +
5-bit pitch (semitones from 50 Hz), 200 bps before silence compression.
Full-silence spans collapse to a 2-byte run marker (talkspurt DTX).

Two receivers: a human ear (the sung render below -- a slow, loud,
followable pitch contour that survives noise a human is already good at
hearing through) and, later, a speech model that turns the contour plus a
constrained vocabulary back into words. The sung layer is the graceful
floor: when the neural codec has nothing, the teacher still mumbles on.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from . import acoustic as a

HOP_MS = 40
BASE_HZ = 50.0
STEPS = 32
SILENCE_LEVEL = 40  # matches PAV2-F's floor: 8-bit level ~ -61 dBFS
RUN_MARKER = 0x00


@dataclass(frozen=True)
class Unit:
    voiced: bool
    semitone: int   # 0..31 from BASE_HZ
    energy: int     # voiced 0..3, unvoiced 1..3


def _hz(period: int) -> float:
    return a.RATE / period if period else 0.0


def _semitone(period: int) -> int:
    if not period:
        return 0
    return int(np.clip(round(12 * math.log2(_hz(period) / BASE_HZ)), 0, STEPS - 1))


def analyze(samples: np.ndarray) -> list[Unit]:
    """8 kHz mono PCM -> one Unit per 40 ms."""
    f = a.analyze(np.asarray(samples, dtype=np.float64))
    units = []
    for i in range(0, f.frames - 1, 2):
        periods = [int(p) for p in f.pitch_period[i:i + 2] if p]
        level = int(max(f.energy[i], f.energy[i + 1]))
        if level <= SILENCE_LEVEL:
            units.append(None)  # silence span; run-coded on pack
            continue
        if periods:
            st = _semitone(int(round(sum(periods) / len(periods))))
            units.append(Unit(True, st, min(3, level * 4 // 256)))
        else:
            units.append(Unit(False, 0, min(3, 1 + level * 2 // 255)))
    return units


def pack(units: list) -> bytes:
    """Units (None = silence frame) -> bytes with run-length DTX."""
    out = bytearray()
    run = 0

    def flush():
        nonlocal run
        while run:
            n = min(run, 255)
            out += bytes([RUN_MARKER, n])
            run -= n

    for u in units:
        if u is None:
            run += 1
            continue
        flush()
        out.append(0x80 | (u.energy << 5) | u.semitone if u.voiced
                   else (u.energy << 5))
    flush()
    return bytes(out)


def unpack(blob: bytes) -> list:
    """Bytes -> units (None = silence frame)."""
    units = []
    i = 0
    while i < len(blob):
        b = blob[i]
        i += 1
        if b == RUN_MARKER:
            units += [None] * blob[i]
            i += 1
            continue
        if b & 0x80:
            units.append(Unit(True, b & 0x1F, (b >> 5) & 0x03))
        else:
            units.append(Unit(False, 0, max(1, (b >> 5) & 0x03)))
    return units


def _amp(energy: int) -> float:
    return 0.03 * (2.5 ** energy)


def render_sung(units: list, *, slow: float = 1.0, seed: int = 7) -> np.ndarray:
    """Contour -> 8 kHz mono PCM: sung sine (+2nd harmonic) for voiced
    frames, breathy noise for unvoiced, silence for gaps. `slow` stretches
    time for ear-decoding practice."""
    rng = np.random.default_rng(seed)
    unit_n = int(a.RATE * HOP_MS / 1000 * slow)
    pcm = np.zeros(len(units) * unit_n)
    phase = 0.0
    for i, u in enumerate(units):
        seg = np.zeros(unit_n)
        if u is not None:
            if u.voiced:
                f0 = BASE_HZ * (2 ** (u.semitone / 12))
                t = np.arange(unit_n) / a.RATE
                seg = (_amp(u.energy) * np.sin(2 * np.pi * f0 * t + phase)
                       + 0.3 * _amp(u.energy) * np.sin(4 * np.pi * f0 * t + phase))
                phase = (phase + 2 * np.pi * f0 * unit_n / a.RATE) % (2 * np.pi)
            else:
                noise = rng.standard_normal(unit_n)
                alpha = 0.15
                for n in range(1, unit_n):  # breathy one-pole lowpass
                    noise[n] += (1 - alpha) * noise[n - 1]
                seg = 0.2 * _amp(u.energy) * noise / (np.abs(noise).max() + 1e-6)
        # 5 ms raised-cosine crossfade against the running track
        fade = min(int(a.RATE * 0.005), unit_n)
        w = 0.5 - 0.5 * np.cos(np.pi * np.arange(fade) / fade)
        seg[:fade] *= w
        pcm[i * unit_n:(i + 1) * unit_n] += seg
        if i:
            pcm[i * unit_n:i * unit_n + fade] *= 1.0  # overlap adds, no double dip
    return np.clip(pcm, -1.0, 1.0)


def measure(blob: bytes, *, speech_seconds: float) -> dict:
    return {"bytes": len(blob),
            "bps": round(len(blob) * 8 / speech_seconds, 1) if speech_seconds else None,
            "speech_seconds": round(speech_seconds, 3)}
