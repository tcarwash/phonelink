"""PAV2-F: packed 18-bit LPC acoustic units in PL4 packets (contender B).

Word layout matches PAV2 (acoustic_packed): 6-bit unit index, 7-bit pitch
code, 5-bit energy. Unit index 63 is reserved as a silence run:
``[63][12-bit count]`` = that many silent codec frames (DTX). Codebooks on
this path therefore use at most 63 entries; a 64-entry codebook's last
center is never chosen.

The decoder reports which 20 ms frames were lost on the channel (``gap``)
separately from intentional silence. Gap frames are rendered silent here;
concealment is a later decoder's job.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from . import acoustic as a
from . import acoustic_packed as p
from . import pl4

CODEC_20MS = 1
CODEC_40MS = 2
BITS = 18
SILENCE_INDEX = 63
MAX_RUN = 0xFFF
DEFAULT_SILENCE_LEVEL = 40   # 8-bit level 40 ~ -61 dBFS


def codebook_tag16(model: a.Codebook) -> int:
    return int.from_bytes(model.tag[:2], "big")


def _pitch_code(period: int) -> int:
    if period == 0:
        return 0
    return 1 + int(np.clip(np.rint((period - 24) * 126 / 136), 0, 126))


def _period(code: int) -> int:
    return 0 if code == 0 else 24 + round((code - 1) * 136 / 126)


def tokenize(features: a.Features, model: a.Codebook, *, hop: int = 1,
             silence_level: int = DEFAULT_SILENCE_LEVEL) -> list[pl4.Unit]:
    if len(model.centers) > 64:
        raise ValueError("PAV2-F supports at most 64 codebook entries (63 usable)")
    if not 0 <= silence_level <= 255:
        raise ValueError("silence_level must be 0..255")
    f = p._reshape(features, hop)
    usable = model.centers[:SILENCE_INDEX]
    dists = ((f.spectrum[:, None, :] - usable[None, :, :]) ** 2).sum(axis=2)
    indices = np.argmin(dists, axis=1)
    units: list[pl4.Unit] = []
    run = 0
    for index, period, level in zip(indices, f.pitch_period, f.energy):
        if int(level) <= silence_level:
            run += 1
            continue
        while run:
            n = min(run, MAX_RUN)
            units.append(pl4.Unit((SILENCE_INDEX << 12) | n, n))
            run -= n
        energy5 = int(np.rint(int(level) * 31 / 255))
        word = (int(index) << 12) | (_pitch_code(int(period)) << 5) | energy5
        units.append(pl4.Unit(word, 1))
    while run:
        n = min(run, MAX_RUN)
        units.append(pl4.Unit((SILENCE_INDEX << 12) | n, n))
        run -= n
    return units


def encode_packets(features: a.Features, model: a.Codebook, *, hop: int = 1,
                   utterance: int = 1, mtu: int = 64, parity: int = 0,
                   silence_level: int = DEFAULT_SILENCE_LEVEL) -> list[bytes]:
    units = tokenize(features, model, hop=hop, silence_level=silence_level)
    return pl4.packetize(units, bits=BITS,
                         codec_id=CODEC_20MS if hop == 1 else CODEC_40MS,
                         codebook_tag=codebook_tag16(model), utterance=utterance,
                         mtu=mtu, parity=parity)


@dataclass(frozen=True)
class Decoded:
    units: np.ndarray      # (frames_20ms, 3) uint8: index, pitch period, level
    gap: np.ndarray        # bool per 20 ms frame: lost on the channel
    hop: int
    utterance: pl4.Utterance

    @property
    def gap_fraction(self) -> float:
        return float(self.gap.mean()) if len(self.gap) else 1.0


def decode_packets(packets: Iterable[bytes], model: a.Codebook, *,
                   utterance: int | None = None, hop: int | None = None) -> Decoded:
    u = pl4.reassemble(packets, bits=BITS, utterance=utterance)
    if u.descriptor is not None:
        if u.descriptor.codec_id not in (CODEC_20MS, CODEC_40MS):
            raise ValueError("not a PAV2-F utterance")
        if u.descriptor.codebook_tag != codebook_tag16(model):
            raise ValueError("incompatible PAV2-F codebook")
        hop = 1 if u.descriptor.codec_id == CODEC_20MS else 2
    elif hop not in (1, 2):
        raise ValueError("descriptor lost; pass hop=1 or hop=2")

    expanded: list[tuple[int, list[tuple[int, int, int] | None]]] = []
    end = 0
    for seg in u.segments:
        rows: list[tuple[int, int, int] | None] = []
        for word in seg.words:
            index = word >> 12
            if index == SILENCE_INDEX:
                n = word & MAX_RUN
                if n == 0:
                    raise ValueError("zero-length silence run")
                rows.extend([(0, 0, 0)] * n)
                continue
            if index >= min(len(model.centers), SILENCE_INDEX):
                raise ValueError("invalid unit ID")
            period = _period((word >> 5) & 0x7F)
            level = round((word & 0x1F) * 255 / 31)
            rows.append((index, period, level))
        expanded.append((seg.start_frame, rows))
        end = max(end, seg.start_frame + len(rows))
    total = u.descriptor.frames if u.descriptor is not None else end
    units = np.zeros((total, 3), dtype=np.uint8)
    gap = np.ones(total, dtype=bool)
    for start, rows in expanded:
        for offset, row in enumerate(rows):
            at = start + offset
            if at >= total:
                break
            units[at] = row
            gap[at] = False
    return Decoded(np.repeat(units, hop, axis=0), np.repeat(gap, hop), hop, u)


def synthesize(decoded: Decoded, model: a.Codebook, *, seed: int = 1) -> np.ndarray:
    payload = a.HEADER.pack(a.MAGIC, model.tag, len(decoded.units)) + decoded.units.tobytes()
    return a.synthesize(payload, model, seed=seed)


def measure(packets: list[bytes], *, speech_seconds: float) -> dict:
    heads = [pl4.parse(pkt)[0] for pkt in packets]
    data = sum(1 for h in heads if not h.flags & pl4.PARITY)
    total = sum(len(pkt) for pkt in packets)
    return {
        "packets": len(packets),
        "data_packets": data,
        "parity_packets": len(packets) - data,
        "total_bytes": total,
        "pl4_header_bytes": len(packets) * pl4.HEAD.size,
        "speech_seconds": round(speech_seconds, 3),
        "bytes_per_speech_second": round(total / speech_seconds, 1) if speech_seconds else None,
        "note": "Excludes Data2G framing, FEC and airtime; see loss-trace harness.",
    }
