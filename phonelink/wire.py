"""Transport-independent packet framing, CRC, and packet-loss recovery.

Each frame fits into an arbitrary byte-oriented modem transport. The transport
MUST provide byte framing / synchronization; this module can recover from
corrupt frames in a concatenated byte stream but is not an RF modem or FEC.
"""
from __future__ import annotations
import binascii
from dataclasses import dataclass
import struct
from . import codebook

MAGIC = b"PL"
VERSION = 1
START = 1
END = 2
HEAD = struct.Struct(">2sBBHHBH")
OVERHEAD = HEAD.size + 2
MIN_MTU = OVERHEAD + 1


@dataclass(frozen=True)
class Frame:
    seq: int
    utterance: int
    flags: int
    payload: bytes

    def to_bytes(self) -> bytes:
        if len(self.payload) > 255:
            raise ValueError("frame payload exceeds 255 bytes")
        if not 0 <= self.seq <= 0xFFFF or not 0 <= self.utterance <= 0xFFFF:
            raise ValueError("sequence/utterance overflow")
        header = HEAD.pack(MAGIC, VERSION, self.flags, self.seq, self.utterance,
                           len(self.payload), codebook.codebook_tag())
        blob = header + self.payload
        return blob + struct.pack(">H", binascii.crc_hqx(blob, 0xFFFF))


@dataclass(frozen=True)
class Scan:
    frames: tuple[Frame, ...]
    crc_rejects: int
    version_rejects: int
    codebook_rejects: int
    truncated: int


def packetize(phones: str, *, mtu: int = 64, utterance: int = 1) -> list[bytes]:
    if not MIN_MTU <= mtu <= 255 + OVERHEAD:
        raise ValueError(f"MTU must be {MIN_MTU}..{255 + OVERHEAD}")
    data = codebook.encode(phones)
    if not data:
        raise ValueError("empty phoneme utterance")
    capacity = mtu - OVERHEAD
    # Escaped literal bytes consist of 0 + raw ASCII; never split an escape
    # over two frames or the receiver loses both halves at a packet boundary.
    chunks: list[bytes] = []
    chunk = bytearray()
    at = 0
    while at < len(data):
        size = 2 if data[at] == 0 else 1
        if size > capacity:
            raise ValueError("MTU too small for escaped ASCII character")
        if len(chunk) + size > capacity:
            chunks.append(bytes(chunk))
            chunk = bytearray()
        chunk.extend(data[at:at+size])
        at += size
    if chunk:
        chunks.append(bytes(chunk))
    if len(chunks) > 65536:
        raise ValueError("utterance too long for uint16 sequence")
    packets = []
    for i, payload in enumerate(chunks):
        flags = (START if i == 0 else 0) | (END if i == len(chunks) - 1 else 0)
        packets.append(Frame(i, utterance, flags, payload).to_bytes())
    return packets


def scan_stream(data: bytes) -> Scan:
    valid: list[Frame] = []
    crc_bad = version_bad = book_bad = truncated = 0
    at = 0
    while at < len(data):
        start = data.find(MAGIC, at)
        if start < 0:
            break
        if len(data) - start < OVERHEAD:
            truncated += 1
            break
        magic, version, flags, seq, utterance, length, tag = HEAD.unpack_from(data, start)
        frame_end = start + HEAD.size + length + 2
        if version != VERSION:
            version_bad += 1
            at = start + 1
            continue
        if frame_end > len(data):
            truncated += 1
            at = start + 1
            continue
        blob = data[start : frame_end - 2]
        expected = struct.unpack_from(">H", data, frame_end - 2)[0]
        if binascii.crc_hqx(blob, 0xFFFF) != expected:
            crc_bad += 1
            at = start + 1
            continue
        if tag != codebook.codebook_tag():
            book_bad += 1
            at = frame_end
            continue
        valid.append(Frame(seq, utterance, flags, bytes(data[start + HEAD.size : frame_end - 2])))
        at = frame_end
    return Scan(tuple(valid), crc_bad, version_bad, book_bad, truncated)


@dataclass(frozen=True)
class Recovered:
    phonemes: str
    good_frames: int
    missing_frames: int
    complete: bool
    duplicate_frames: int
    utterance: int


def recover(frames: tuple[Frame, ...], *, utterance: int | None = None) -> Recovered:
    if not frames:
        return Recovered("", 0, 0, False, 0, utterance or 0)
    if utterance is None:
        utterance = frames[0].utterance
    selected = [f for f in frames if f.utterance == utterance]
    by_seq: dict[int, Frame] = {}
    for f in selected:
        by_seq.setdefault(f.seq, f)
    duplicates = len(selected) - len(by_seq)
    if not by_seq:
        return Recovered("", 0, 0, False, duplicates, utterance)
    last = max(by_seq)
    missing = 0
    chunks: list[str] = []
    for seq in range(last + 1):
        frame = by_seq.get(seq)
        if frame is None:
            missing += 1
            chunks.append(" ")  # do not silently join adjacent phonemes
        else:
            try:
                chunks.append(codebook.decode(frame.payload))
            except ValueError:
                missing += 1
                chunks.append(" ")
    starts = 0 in by_seq and bool(by_seq[0].flags & START)
    ends = bool(by_seq[last].flags & END)
    return Recovered("".join(chunks), len(by_seq), missing, starts and ends and not missing,
                     duplicates, utterance)
