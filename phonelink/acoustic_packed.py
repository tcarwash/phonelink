"""Experimental 18-bit packed acoustic tokens, 20/40ms frame hops.

6 bits LPC-unit ID, 7 bits pitch and 5 bits energy. Versioned,
codebook-tagged offline file. Every 40ms token sacrifices fast phonetic
changes; fidelity must be listener-evaluated before calling it usable.
No network framing, CRC, FEC, or RF modem on this format.
"""
from __future__ import annotations

import struct
import numpy as np
from . import acoustic as a

MAGIC = b"PAV2"
HEAD = struct.Struct(">4s4sIB")
BITS = 18


def _reshape(features: a.Features, hop: int) -> a.Features:
    if hop not in (1, 2):
        raise ValueError("hop must be 1 (20ms) or 2 (40ms)")
    if hop == 1:
        return features
    n = (features.frames + hop - 1) // hop
    spectrum = np.zeros((n, a.ORDER), dtype=np.float32)
    pitch = np.zeros(n, dtype=np.uint8)
    energy = np.zeros(n, dtype=np.uint8)
    for i in range(n):
        segment = slice(i*hop, min((i+1)*hop, features.frames))
        spectrum[i] = np.mean(features.spectrum[segment], axis=0)
        levels = features.energy[segment].astype(np.float64)
        energy[i] = int(np.rint(np.mean(levels)))
        nonzero = features.pitch_period[segment]
        nonzero = nonzero[nonzero > 0]
        pitch[i] = int(np.rint(np.median(nonzero))) if len(nonzero) else 0
    return a.Features(spectrum, pitch, energy)


def encode(features: a.Features, model: a.Codebook, *, hop: int = 1) -> bytes:
    if len(model.centers) > 64:
        raise ValueError("packed codec only supports up to 64 codebook entries")
    f = _reshape(features, hop)
    dists = ((f.spectrum[:, None, :] - model.centers[None, :, :])**2).sum(axis=2)
    indices = np.argmin(dists, axis=1)
    bits = []
    for index, period, volume in zip(indices, f.pitch_period, f.energy):
        period = int(period)
        # 0 = unvoiced; 1..127 spans periods 24..160 (~50..333 Hz).
        pcode = 0 if period == 0 else 1 + int(np.clip(
            np.rint((period-24)*126/136), 0, 126))
        energy5 = int(np.rint(int(volume) * 31/255))
        word = (int(index) << 12) | (pcode << 5) | energy5
        bits.extend((word >> shift) & 1 for shift in range(17, -1, -1))
    packed = np.packbits(np.array(bits, dtype=np.uint8)).tobytes()
    return HEAD.pack(MAGIC, model.tag, f.frames, hop) + packed


def unpack(payload: bytes, model: a.Codebook):
    if len(payload) < HEAD.size:
        raise ValueError("truncated packed header")
    magic, tag, frames, hop = HEAD.unpack_from(payload)
    if magic != MAGIC or hop not in (1, 2):
        raise ValueError("unsupported packed acoustic format")
    if tag != model.tag:
        raise ValueError("incompatible packed codebook")
    if frames > 10_000_000:
        raise ValueError("unreasonable frame count")
    expected = (frames*BITS + 7)//8
    if len(payload) != HEAD.size+expected:
        raise ValueError("wrong bitstream length")
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8, offset=HEAD.size))
    units = np.zeros((frames*hop, 3), dtype=np.uint8)
    for i in range(frames):
        word = 0
        for bit in bits[i*BITS:(i+1)*BITS]:
            word = (word << 1) | int(bit)
        index = (word >> 12) & 0x3f
        p = (word >> 5) & 0x7f
        volume = word & 0x1f
        if index >= len(model.centers):
            raise ValueError("invalid unit ID")
        period = 0 if p == 0 else 24 + round((p-1)*136/126)
        for j in range(hop):
            units[i*hop+j] = (index, period, round(volume*255/31))
    return units, hop


def synthesize(payload: bytes, model: a.Codebook, *, seed: int = 1) -> np.ndarray:
    units, hop = unpack(payload, model)
    # Reuse the exact LPC synthesis of the initial acoustic benchmark.
    baseline = a.HEADER.pack(a.MAGIC, model.tag, len(units)) + units.tobytes()
    return a.synthesize(baseline, model, seed=seed)


def measure(payload: bytes, model: a.Codebook) -> dict:
    units, hop = unpack(payload, model)
    seconds = len(units)*a.FRAME/a.RATE
    return {
        "duration_s": round(seconds, 3),
        "hop_ms": hop*20, "units": len(units)//hop,
        "source_bps": 900/hop,
        "data_bytes": len(payload)-HEAD.size,
        "file_bytes": len(payload),
        "codebook_tag": model.tag.hex(),
        "note": "Offline acoustic tokens only; quality and HF performance unvalidated.",
    }
