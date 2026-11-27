"""Reproducible frame loss / bit corruption simulator (not an HF waveform model)."""
from __future__ import annotations
from dataclasses import dataclass
import random


@dataclass(frozen=True)
class ChannelResult:
    data: bytes
    sent: int
    dropped: int
    corrupted: int
    burst_dropped: int


def impair(packets: list[bytes], *, loss: float = 0, ber: float = 0,
           burst_start: float = 0, burst_continue: float = 0.8,
           seed: int = 1) -> ChannelResult:
    for v in (loss, ber, burst_start, burst_continue):
        if not 0 <= v <= 1:
            raise ValueError("probabilities must be between 0 and 1")
    rng = random.Random(seed)
    output = bytearray()
    dropped = corrupted = burst_dropped = 0
    bad = False
    for pkt in packets:
        if bad:
            bad = rng.random() < burst_continue
        elif rng.random() < burst_start:
            bad = True
        if bad or rng.random() < loss:
            dropped += 1
            if bad:
                burst_dropped += 1
            continue
        result = bytearray(pkt)
        bit_flips = 0
        for i, byte in enumerate(result):
            mask = 0
            for bit in range(8):
                if rng.random() < ber:
                    mask |= (1 << bit)
            if mask:
                result[i] = byte ^ mask
                bit_flips += mask.bit_count()
        if bit_flips:
            corrupted += 1
        output.extend(result)
    return ChannelResult(bytes(output), len(packets), dropped, corrupted, burst_dropped)
