"""Optional textbook (7,4) Hamming code for waveform experiments.

It corrects *one bit per seven-bit codeword*, with no soft decisions or
interleaving. This is intentionally not a production HF FEC recommendation.
"""
from __future__ import annotations
import numpy as np


def encode(packet: bytes) -> tuple[bytes, int]:
    bits = np.unpackbits(np.frombuffer(packet, dtype=np.uint8))
    symbols = []
    for k in range(0, len(bits), 4):
        d1, d2, d3, d4 = (int(x) for x in bits[k:k+4])
        c = [d1 ^ d2 ^ d4, d1 ^ d3 ^ d4, d1, d2 ^ d3 ^ d4, d2, d3, d4]
        symbols.extend(c)
    return np.packbits(np.asarray(symbols, dtype=np.uint8)).tobytes(), len(symbols)


def decode(coded: bytes, original_bytes: int) -> tuple[bytes, int]:
    bits = np.unpackbits(np.frombuffer(coded, dtype=np.uint8))
    needed = original_bytes * 14
    if len(bits) < needed:
        raise ValueError("truncated FEC codewords")
    decoded: list[int] = []
    corrected = 0
    for start in range(0, needed, 7):
        c = [int(x) for x in bits[start:start+7]]
        s1 = c[0] ^ c[2] ^ c[4] ^ c[6]
        s2 = c[1] ^ c[2] ^ c[5] ^ c[6]
        s4 = c[3] ^ c[4] ^ c[5] ^ c[6]
        pos = s1 + (s2 << 1) + (s4 << 2)
        if pos:
            c[pos-1] ^= 1
            corrected += 1
        decoded.extend([c[2], c[4], c[5], c[6]])
    return np.packbits(np.asarray(decoded, dtype=np.uint8)).tobytes(), corrected
