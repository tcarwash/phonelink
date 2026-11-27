"""Opt-in Phonelink v3: compact, explicit radio word-unit events.

V1 (eSpeak ASCII) and V2 (individual phones) are unchanged. V3 has the same
3-byte event width as V2, but the first byte 0xC0..0xE4 explicitly selects one
of 37 fixed NATO/digit/stroke speech units. A receiver MUST NOT infer such a
word from a vague phoneme sequence. Those word IDs have no speaker identity.
"""
from __future__ import annotations

import binascii
import hashlib
import struct
from dataclasses import dataclass
from typing import Iterable

from . import symbolic as v2

# Stable canonical order, NOT upstream word-table iteration order.
WORDS = (
    "alfa", "bravo", "charlie", "delta", "echo", "foxtrot", "golf",
    "hotel", "india", "juliett", "kilo", "lima", "mike", "november",
    "oscar", "papa", "quebec", "romeo", "sierra", "tango", "uniform",
    "victor", "whiskey", "xray", "yankee", "zulu",
    "zero", "one", "two", "three", "four", "five", "six", "seven",
    "eight", "nine", "stroke",
)
WORD_IDS = {word: i for i, word in enumerate(WORDS)}
VERSION = 3
PHONE_TAG = int.from_bytes(hashlib.sha256(
    ("v3:" + ",".join(v2.PHONES) + "|" + ",".join(WORDS)).encode("ascii")
).digest()[:2], "big")
HEAD = v2.HEAD
OVERHEAD = v2.OVERHEAD
MIN_MTU = v2.MIN_MTU
START, END = v2.START, v2.END


@dataclass(frozen=True)
class WordEvent:
    word: str
    pitch: int = 0

    def __post_init__(self) -> None:
        if self.word not in WORD_IDS:
            raise ValueError(f"unknown radio word unit: {self.word}")
        if not 0 <= self.pitch <= 255:
            raise ValueError("pitch code must fit in a byte")


Event = v2.Event | WordEvent


def to_bytes(events: Iterable[Event]) -> bytes:
    out = bytearray()
    for ev in events:
        if isinstance(ev, WordEvent):
            # Kind=3 top bits; 6-bit word ID; 0 means native recorded duration.
            out.extend((0xC0 | WORD_IDS[ev.word], 0, ev.pitch))
        elif isinstance(ev, v2.Event):
            out.extend((v2.PHONE_IDS[ev.phone] | (ev.stress << 6),
                        ev.duration_ticks, ev.pitch))
        else:
            raise TypeError("only phoneme and explicit radio word events allowed")
    return bytes(out)


def from_bytes(payload: bytes) -> tuple[Event, ...]:
    if len(payload) % 3:
        raise ValueError("truncated v3 event")
    events = []
    for at in range(0, len(payload), 3):
        mark, dur, pitch = payload[at:at+3]
        if mark >> 6 == 3:
            word_idx = mark & 0x3F
            if word_idx >= len(WORDS) or dur:
                raise ValueError("invalid radio word index or reserved duration")
            events.append(WordEvent(WORDS[word_idx], pitch))
        else:
            events.extend(v2.from_bytes(payload[at:at + 3]))
    return tuple(events)


@dataclass(frozen=True)
class Frame:
    seq: int
    utterance: int
    flags: int
    payload: bytes

    def to_bytes(self) -> bytes:
        if not (0 <= self.seq <= 0xFFFF and 0 <= self.utterance <= 0xFFFF):
            raise ValueError("sequence or utterance overflow")
        if self.flags & ~(START | END):
            raise ValueError("invalid flags")
        if not self.payload or len(self.payload) > 255 or len(self.payload) % 3:
            raise ValueError("payload must have complete 3-byte events")
        from_bytes(self.payload)
        head = HEAD.pack(v2.MAGIC, VERSION, self.flags, self.seq, self.utterance,
                         len(self.payload), PHONE_TAG)
        blob = head + self.payload
        return blob + struct.pack(">H", binascii.crc_hqx(blob, 0xFFFF))


def packetize(events: Iterable[Event], *, mtu: int = 64, utterance: int = 1) -> list[bytes]:
    if not MIN_MTU <= mtu <= 255 + OVERHEAD:
        raise ValueError("MTU out of range")
    raw = to_bytes(events)
    if not raw:
        raise ValueError("empty v3 utterance")
    capacity = min(255, mtu - OVERHEAD) // 3 * 3
    chunks = [raw[i:i + capacity] for i in range(0, len(raw), capacity)]
    if len(chunks) > 65536:
        raise ValueError("too many frames")
    return [Frame(i, utterance,
                  (START if i == 0 else 0) | (END if i == len(chunks) - 1 else 0),
                  chunk).to_bytes() for i, chunk in enumerate(chunks)]


@dataclass(frozen=True)
class Scan:
    frames: tuple[Frame, ...]
    crc_rejects: int = 0
    version_rejects: int = 0
    dictionary_rejects: int = 0
    malformed_rejects: int = 0
    truncated: int = 0


def scan_stream(data: bytes) -> Scan:
    valid = []
    crc_bad = version_bad = book_bad = malformed = truncated = 0
    at = 0
    while at < len(data):
        start = data.find(v2.MAGIC, at)
        if start < 0:
            break
        if len(data) - start < OVERHEAD:
            truncated += 1
            break
        _, version, flags, seq, utterance, length, tag = HEAD.unpack_from(data, start)
        end = start + HEAD.size + length + 2
        if version != VERSION:
            version_bad += 1
            at = start + 1
            continue
        if end > len(data):
            truncated += 1
            at = start + 1
            continue
        blob = data[start:end-2]
        crc = struct.unpack_from(">H", data, end - 2)[0]
        if binascii.crc_hqx(blob, 0xFFFF) != crc:
            crc_bad += 1
            at = start + 1
            continue
        if tag != PHONE_TAG:
            book_bad += 1
            at = end
            continue
        payload = data[start + HEAD.size:end-2]
        try:
            if flags & ~(START | END) or not payload:
                raise ValueError("invalid payload or flags")
            from_bytes(payload)
        except ValueError:
            malformed += 1
            at = end
            continue
        valid.append(Frame(seq, utterance, flags, payload))
        at = end
    return Scan(tuple(valid), crc_bad, version_bad, book_bad, malformed, truncated)


@dataclass(frozen=True)
class Recovered:
    events: tuple[Event, ...]
    complete: bool
    good_frames: int
    missing_frames: int
    duplicate_frames: int
    utterance: int


def recover(frames: Iterable[Frame], *, utterance: int | None = None) -> Recovered:
    frames = tuple(frames)
    if not frames:
        return Recovered((), False, 0, 0, 0, utterance or 0)
    if utterance is None:
        utterance = frames[0].utterance
    selected = [f for f in frames if f.utterance == utterance]
    by_seq = {}
    for frame in selected:
        by_seq.setdefault(frame.seq, frame)
    if not by_seq:
        return Recovered((), False, 0, 0, 0, utterance)
    last = max(by_seq)
    missed = 0
    events = []
    for seq in range(last + 1):
        frame = by_seq.get(seq)
        if frame is None:
            missed += 1
            events.append(v2.Event("PAU", 20))
        else:
            events.extend(from_bytes(frame.payload))
    complete = (0 in by_seq and bool(by_seq[0].flags & START)
                and bool(by_seq[last].flags & END) and missed == 0)
    return Recovered(tuple(events), complete, len(by_seq), missed,
                     len(selected) - len(by_seq), utterance)
