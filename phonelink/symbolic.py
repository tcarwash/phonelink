"""Experimental phoneme-event wire format, independent of Sotto's acoustic frames.

V2 is intentionally incompatible with Phonelink's frozen v1 eSpeak dictionary.
Each event is three bytes: (phone ID + stress), duration (10 ms ticks),
and optional pitch ratio relative to the receiver's voice (0 means unspecified).

The phone table is frozen for v2; it matches Sotto-TTS's 42-phone inventory,
but packet encoding and decoding never import Sotto or any speech model.
No text, speaker identity or microphone recording is embedded in the stream.
"""
from __future__ import annotations

import binascii
import hashlib
import struct
from dataclasses import dataclass
from typing import Iterable

PHONES = (
    "PAU", "AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH",
    "IY", "OW", "OY", "UH", "UW", "AX", "AXR", "B", "CH", "D", "DH",
    "F", "G", "HH", "JH", "K", "L", "M", "N", "NG", "P", "R", "S",
    "SH", "T", "TH", "V", "W", "Y", "Z", "ZH",
)
PHONE_IDS = {name: idx for idx, name in enumerate(PHONES)}
PHONE_TAG = int.from_bytes(hashlib.sha256(
    ",".join(PHONES).encode("ascii")).digest()[:2], "big")

MAGIC = b"PL"
VERSION = 2
START, END = 1, 2
HEAD = struct.Struct(">2sBBHHBH")
OVERHEAD = HEAD.size + 2
MIN_MTU = OVERHEAD + 3


@dataclass(frozen=True)
class Event:
    phone: str
    duration_ticks: int
    stress: int = 0
    pitch: int = 0

    def __post_init__(self) -> None:
        if self.phone not in PHONE_IDS:
            raise ValueError(f"unknown phone: {self.phone}")
        if not 1 <= self.duration_ticks <= 255:
            raise ValueError("duration must be 1..255 ticks of 10 ms")
        if not 0 <= self.stress <= 2:
            raise ValueError("stress must be 0..2")
        if not 0 <= self.pitch <= 255:
            raise ValueError("pitch byte must be 0..255")
        if self.phone == "PAU" and (self.stress or self.pitch):
            raise ValueError("pause cannot carry stress or pitch")

    @property
    def seconds(self) -> float:
        return self.duration_ticks * 0.01


def pitch_to_byte(ratio: float | None) -> int:
    """Quantize receiver-relative pitch, from 0.5 to 2 times its base F0."""
    import math
    if ratio is None:
        return 0
    if not math.isfinite(ratio) or ratio < 0.5 or ratio > 2.0:
        raise ValueError("pitch ratio must be finite and within 0.5..2")
    return max(1, min(255, int(round(128 + 127 * math.log2(ratio)))))


def byte_to_pitch(code: int) -> float | None:
    if not 0 <= code <= 255:
        raise ValueError("pitch must fit in a byte")
    return None if code == 0 else 2 ** ((code - 128) / 127)


def to_bytes(events: Iterable[Event]) -> bytes:
    out = bytearray()
    for event in events:
        out.extend((PHONE_IDS[event.phone] | (event.stress << 6),
                    event.duration_ticks, event.pitch))
    return bytes(out)


def from_bytes(payload: bytes) -> tuple[Event, ...]:
    if len(payload) % 3:
        raise ValueError("truncated phoneme event")
    events = []
    for at in range(0, len(payload), 3):
        mark, duration, pitch = payload[at:at+3]
        index = mark & 0x3F
        stress = mark >> 6
        if index >= len(PHONES):
            raise ValueError("invalid phone id")
        events.append(Event(PHONES[index], duration, stress, pitch))
    return tuple(events)


@dataclass(frozen=True)
class Frame:
    seq: int
    utterance: int
    flags: int
    payload: bytes

    def to_bytes(self) -> bytes:
        if not (0 <= self.seq <= 0xFFFF and 0 <= self.utterance <= 0xFFFF):
            raise ValueError("sequence/utterance overflow")
        if self.flags & ~(START | END):
            raise ValueError("unknown flags")
        if len(self.payload) == 0 or len(self.payload) > 255 or len(self.payload) % 3:
            raise ValueError("payload must contain complete 3-byte events")
        from_bytes(self.payload)  # refuse to emit structurally invalid data
        head = HEAD.pack(MAGIC, VERSION, self.flags, self.seq, self.utterance,
                         len(self.payload), PHONE_TAG)
        blob = head + self.payload
        return blob + struct.pack(">H", binascii.crc_hqx(blob, 0xFFFF))


def packetize(events: Iterable[Event], *, mtu: int = 64, utterance: int = 1) -> list[bytes]:
    if not MIN_MTU <= mtu <= 255 + OVERHEAD:
        raise ValueError(f"MTU must be {MIN_MTU}..{255 + OVERHEAD}")
    raw = to_bytes(events)
    if not raw:
        raise ValueError("empty phoneme-event stream")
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
        pos = data.find(MAGIC, at)
        if pos < 0:
            break
        if len(data) - pos < OVERHEAD:
            truncated += 1
            break
        _, version, flags, seq, utterance, length, tag = HEAD.unpack_from(data, pos)
        end = pos + HEAD.size + length + 2
        if version != VERSION:
            version_bad += 1
            at = pos + 1
            continue
        if end > len(data):
            truncated += 1
            at = pos + 1
            continue
        blob = data[pos:end-2]
        if binascii.crc_hqx(blob, 0xFFFF) != struct.unpack_from(">H", data, end - 2)[0]:
            crc_bad += 1
            at = pos + 1
            continue
        if tag != PHONE_TAG:
            book_bad += 1
            at = end
            continue
        payload = data[pos + HEAD.size:end-2]
        try:
            if flags & ~(START | END) or not payload:
                raise ValueError("bad flags or empty payload")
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
    unique = {}
    for f in selected:
        unique.setdefault(f.seq, f)
    if not unique:
        return Recovered((), False, 0, 0, 0, utterance)
    last = max(unique)
    out = []
    missing = 0
    for seq in range(last + 1):
        if seq not in unique:
            missing += 1
            out.append(Event("PAU", 20))  # gap marker, not reconstruction of lost audio
        else:
            out.extend(from_bytes(unique[seq].payload))
    complete = (0 in unique and bool(unique[0].flags & START)
                and bool(unique[last].flags & END) and missing == 0)
    return Recovered(tuple(out), complete, len(unique), missing,
                     len(selected) - len(unique), utterance)
