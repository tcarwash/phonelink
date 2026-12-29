"""PL4: utterance-scoped, buffered packet framing for speech-token codecs.

Experimental (branch exp/pl4, docs/pl4-experiment.md). Intended to ride
inside Data2G broadcast frames, which already provide synchronization and
a per-codeword CRC, so PL4 has no magic and no CRC of its own. Lost
packets are erasures; there is no bit-error handling here.

Packet = 4-byte header + payload.

Header: [ver(2) START END PARITY rsv(3)] [utterance] [index] [k]

Data payload (index < k):
    [content length] [start frame, uint16] [descriptor if index is 0 or k-1]
    [codec words, bit packed, MSB first]
Parity payload (index >= k): Reed-Solomon parity over the zero-padded data
payloads (see rs_erasure).

The descriptor appears in the first and the last data packet so one loss
can't hide it; parity can also restore it.
"""
from __future__ import annotations

from dataclasses import dataclass
import struct
from typing import Iterable

from . import rs_erasure as rs

VERSION = 1
START = 0x20
END = 0x10
PARITY = 0x08
STRIDED = 0x04  # packet content is every k-th latent from start_frame, not contiguous
RESERVED = 0x03
HEAD = struct.Struct(">BBBB")   # version/flags, utterance, index, k
DESC = struct.Struct(">BHBH")   # codec id, codebook tag, parity count, codec frames
START_FRAME = struct.Struct(">H")
MAX_CONTENT = 255


@dataclass(frozen=True)
class Descriptor:
    codec_id: int
    codebook_tag: int
    parity: int
    frames: int


@dataclass(frozen=True)
class Unit:
    """One codec word and how many codec frames it covers."""
    word: int
    frames: int


@dataclass(frozen=True)
class Header:
    flags: int
    utterance: int
    index: int
    k: int


@dataclass(frozen=True)
class Segment:
    index: int
    start_frame: int
    words: tuple[int, ...]
    recovered: bool
    stride: int = 1  # latent step between consecutive words (k when STRIDED)


@dataclass(frozen=True)
class Utterance:
    utterance: int
    k: int
    descriptor: Descriptor | None
    segments: tuple[Segment, ...]
    missing: tuple[int, ...]
    received_packets: int
    parity_used: bool
    rejected: int
    duplicates: int

    @property
    def complete(self) -> bool:
        return not self.missing and self.descriptor is not None


def _nbytes(words: int, bits: int) -> int:
    return (words * bits + 7) // 8


def pack_words(words: Iterable[int], bits: int) -> bytes:
    acc = 0
    count = 0
    for w in words:
        if not 0 <= w < (1 << bits):
            raise ValueError("word does not fit in bit width")
        acc = (acc << bits) | w
        count += 1
    total = count * bits
    pad = (-total) % 8
    return (acc << pad).to_bytes((total + pad) // 8, "big") if count else b""


def unpack_words(body: bytes, bits: int) -> list[int]:
    count = len(body) * 8 // bits
    acc = int.from_bytes(body, "big") >> (len(body) * 8 - count * bits)
    mask = (1 << bits) - 1
    return [(acc >> (bits * (count - 1 - i))) & mask for i in range(count)]


def _split(units: list[Unit], bits: int, cap_first: int, cap_rest: int,
           cap_last: int) -> list[list[Unit]]:
    groups: list[list[Unit]] = []
    current: list[Unit] = []
    for unit in units:
        cap = cap_first if not groups else cap_rest
        if current and _nbytes(len(current) + 1, bits) > cap:
            groups.append(current)
            current = []
        current.append(unit)
    groups.append(current)
    # The last packet also carries the descriptor; if its words don't fit,
    # move the trailing words that do fit into a new final packet.
    if len(groups) > 1 and _nbytes(len(groups[-1]), bits) > cap_last:
        last = groups[-1]
        fit = cap_last * 8 // bits
        groups.append(last[-fit:])
        del last[-fit:]
    return groups


def packetize(units: list[Unit], *, bits: int, codec_id: int, codebook_tag: int,
              utterance: int, mtu: int = 64, parity: int = 0,
              interleave: bool = False) -> list[bytes]:
    """Frame one utterance. Returns data packets then parity packets.

    With `interleave`, unit ``t`` rides in packet ``t % k`` (stride layout,
    STRIDED flag set) so one lost codeword costs scattered single latents
    instead of a contiguous hole; the descriptor also goes into packet
    ``k//2``. Without it the layout is contiguous as before.
    """
    if not 8 <= bits <= 32:
        raise ValueError("bits must be 8..32")
    if not units:
        raise ValueError("empty utterance")
    if not 0 <= utterance <= 255 or not 0 <= codec_id <= 255 or not 0 <= codebook_tag <= 0xFFFF:
        raise ValueError("utterance/codec id/tag out of range")
    overhead = HEAD.size + 1 + START_FRAME.size
    if not overhead + DESC.size + _nbytes(1, bits) <= mtu <= HEAD.size + 1 + MAX_CONTENT:
        raise ValueError("MTU too small or too large")
    cap_rest = mtu - overhead
    cap_desc = cap_rest - DESC.size
    units = list(units)
    if not interleave:
        groups = _split(units, bits, cap_desc, cap_rest, cap_desc)
        desc_at = {0, len(groups) - 1}
        strided = False
        starts: list[int] | None = None
    else:
        k = len(_split(units, bits, cap_desc, cap_rest, cap_desc))
        k = min(max(k, 1), len(units))
        while True:
            shares: list[list[Unit]] = [[] for _ in range(k)]
            for i, u in enumerate(units):
                shares[i % k].append(u)
            desc_at = set([0, k // 2, k - 1])
            ok = True
            for g, share in enumerate(shares):
                if _nbytes(len(share), bits) > (cap_desc if g in desc_at else cap_rest):
                    ok = False
                    break
            if ok:
                break
            k += 1
        groups = shares
        strided = True
        prefix, starts = 0, []
        for i, u in enumerate(units):
            if i % k == len(starts):
                starts.append(prefix)
            prefix += u.frames
    k = len(groups)
    if k > 255 or k + parity > rs.MAX_PACKETS:
        raise ValueError("utterance too long for one PL4 burst; split it")
    total_frames = sum(u.frames for u in units)
    if total_frames > 0xFFFF:
        raise ValueError("too many codec frames")
    desc = DESC.pack(codec_id, codebook_tag, parity, total_frames)
    payloads = []
    start = 0
    for i, group in enumerate(groups):
        if starts is not None:
            start = starts[i]
        content = START_FRAME.pack(start)
        if i in desc_at:
            content += desc
        content += pack_words((u.word for u in group), bits)
        payloads.append(bytes([len(content)]) + content)
        if starts is None:
            start += sum(u.frames for u in group)
    packets = []
    for i, payload in enumerate(payloads):
        flags = (START if i == 0 else 0) | (END if i == k - 1 else 0)
        if strided:
            flags |= STRIDED
        packets.append(HEAD.pack((VERSION << 6) | flags, utterance, i, k) + payload)
    for j, row in enumerate(rs.encode(payloads, parity)):
        packets.append(HEAD.pack((VERSION << 6) | PARITY, utterance, k + j, k) + row)
    return packets


def parse(packet: bytes) -> tuple[Header, bytes]:
    if len(packet) < HEAD.size + 1:
        raise ValueError("truncated PL4 packet")
    b0, utterance, index, k = HEAD.unpack_from(packet)
    if b0 >> 6 != VERSION:
        raise ValueError("unsupported PL4 version")
    if b0 & RESERVED:
        raise ValueError("reserved PL4 flag bits set")
    if k == 0:
        raise ValueError("k must be nonzero")
    is_parity = bool(b0 & PARITY)
    if is_parity != (index >= k):
        raise ValueError("PARITY flag disagrees with packet index")
    return Header(b0 & 0x3C, utterance, index, k), bytes(packet[HEAD.size:])


def reassemble(packets: Iterable[bytes], *, bits: int,
               utterance: int | None = None) -> Utterance:
    """Collect one utterance's packets, use parity if needed, decode segments."""
    rejected = duplicates = 0
    chosen_k: int | None = None
    by_index: dict[int, bytes] = {}
    sflags: dict[int, int] = {}
    for raw in packets:
        try:
            head, payload = parse(raw)
        except ValueError:
            rejected += 1
            continue
        if utterance is None:
            utterance = head.utterance
        if head.utterance != utterance:
            continue
        if chosen_k is None:
            chosen_k = head.k
        elif head.k != chosen_k:
            rejected += 1
            continue
        if head.index in by_index:
            duplicates += 1
            continue
        by_index[head.index] = payload
        sflags[head.index] = head.flags
    if chosen_k is None:
        return Utterance(utterance or 0, 0, None, (), (), 0, False, rejected, duplicates)
    k = chosen_k
    received = len(by_index)
    data = {i: by_index[i] for i in range(k) if i in by_index}
    recovered: set[int] = set()
    parity_used = False
    if len(data) < k and received >= k:
        try:
            rows = rs.recover(k, by_index)
        except ValueError:
            rows = None
        if rows is not None:
            recovered = set(range(k)) - set(data)
            data = dict(enumerate(rows))
            parity_used = True
    strided_mode = any(f & STRIDED for f in sflags.values())
    desc_positions = {0, k // 2, k - 1} if strided_mode else {0, k - 1}
    descriptor = None
    segments = []
    missing = [i for i in range(k) if i not in data]
    for i in sorted(data):
        payload = data[i]
        n = payload[0]
        content = payload[1:1 + n]
        has_desc = i in desc_positions
        need = START_FRAME.size + (DESC.size if has_desc else 0)
        if len(content) != n or n < need:
            missing.append(i)
            rejected += 1
            continue
        (start,) = START_FRAME.unpack_from(content)
        at = START_FRAME.size
        if has_desc:
            if descriptor is None:
                descriptor = Descriptor(*DESC.unpack_from(content, at))
            at += DESC.size
        seg_stride = k if (sflags.get(i, STRIDED if strided_mode else 0)
                           & STRIDED) else 1
        segments.append(Segment(i, start, tuple(unpack_words(content[at:], bits)),
                                i in recovered, seg_stride))
    return Utterance(utterance, k, descriptor, tuple(segments), tuple(sorted(missing)),
                     received, parity_used, rejected, duplicates)
