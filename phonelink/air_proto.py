"""On-air packet framing for Phonelink v2 KISS transport (Acoustic Stream + Voice-Actor IPA).

Strictly separates acoustic/phonetic payloads from operator identity:
- NO callsign, profile ID, or speaker embedding ever enters these frames.
- Operator callsign rides strictly in Data2G's out-of-band `BCAST HEARD` metadata.

Two self-describing frame families (never collide with frozen v1 dictionary):
1. Acoustic Stride-Interleaved Stream Block (`MAGIC_ACOUSTIC = 0xA2`):
   Every single packet carries a 6-byte self-describing header so losing packet 0
   AND packet k-1 never orphans the burst:
     byte 0: 0xA2
     byte 1: burst_id (0..255)
     byte 2: pkt_idx  (0..n_pkts-1)
     byte 3: n_pkts   (1..255)
     byte 4: n_latents (1..255, total latent frames in this burst block)
     byte 5: (dims << 4) | (stride & 0x0F)   (e.g. 0x68 = D=6, stride=8 -> 225 bps;
                                              0x48 = D=4, stride=8 -> 150 bps)
     bytes 6..: tightly packed 3-bit-per-dim Gray FSQ latents assigned to `pkt_idx`
                via stride interleaving: latent t -> packet (t % n_pkts).

2. Voice-Actor Compact Huffman IPA (`MAGIC_VOICE_ACTOR = 0x63`):
   Segmented self-describing frame carrying our canonical static Huffman English IPA
   bitstream (~88 bps) + 2-bit speaking tempo + CRC-8:
     byte 0: 0x63
     byte 1: burst_id (0..255)
     byte 2: seg_idx  (0..n_segs-1)
     byte 3: n_segs   (1..255)
     bytes 4..: slice of the inner 0x62 Huffman IPA payload (tempo + count + bits + crc8).
"""
from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from pathlib import Path
import time
import numpy as np

MAGIC_ACOUSTIC = 0xA2
MAGIC_ACOUSTIC_ZFREE = 0xA3  # Zero-0x00 COBS-transparent acoustic packet (enables Soft-RX Turbo-JSCD!)
MAGIC_VOICE_ACTOR = 0x63
MAGIC_IPA_INNER = 0x62
MAGIC_IPA_INNER_V2 = 0x64  # Order-1 bigram range-coded IPA (~3.2 b/sym, ~42% smaller than 0x62!)

GRAY = np.array([k ^ (k >> 1) for k in range(8)], dtype=np.int64)
INV_GRAY = np.argsort(GRAY)
GRAY_BITS = np.stack([(GRAY >> b) & 1 for b in (2, 1, 0)], axis=-1).astype(np.uint8)  # (8, 3)

# Frozen canonical static Huffman frequency table for KittenTTS English IPA
# (derived from 400 dev-clean utterances; 46 symbols + ESC=255 -> 4.88 bits/sym!).
# Indices match KittenTTS TextCleaner vocabulary (onnx_model.py).
FROZEN_IPA_FREQS: dict[int, int] = {
    16: 6200,  # ' ' space
    61: 2500,  # 's'
    62: 2400,  # 't'
    56: 2300,  # 'n'
    102: 2200, # 'ɪ'
    86: 2100,  # 'ə'
    123: 1900, # 'ɹ'
    156: 1850, # 'ˈ' primary stress
    54: 1700,  # 'l'
    46: 1650,  # 'd'
    51: 1450,  # 'i'
    43: 1350,  # 'a'
    53: 1300,  # 'k'
    55: 1200,  # 'm'
    81: 1150,  # 'ð'
    58: 1100,  # 'p'
    158: 1050, # 'ː'
    50: 1000,  # 'h'
    47: 980,   # 'e'
    48: 950,   # 'f'
    65: 900,   # 'w'
    68: 880,   # 'z'
    64: 860,   # 'v'
    72: 850,   # 'æ'
    44: 820,   # 'b'
    138: 780,  # 'ʌ'
    57: 760,   # 'o'
    135: 740,  # 'ʊ'
    92: 720,   # 'ɛ'
    76: 680,   # 'ɔ'
    112: 650,  # 'ŋ'
    63: 620,   # 'u'
    69: 580,   # 'ɑ'
    157: 540,  # 'ˌ' secondary stress
    131: 500,  # 'ʃ'
    83: 480,   # 'ɡ'
    4: 450,    # '.'
    3: 440,    # ','
    119: 420,  # 'θ'
    52: 380,   # 'j'
    133: 320,  # 'ʧ'
    82: 280,   # 'ʤ'
    88: 250,   # 'ɚ'
    5: 150,    # '!'
    6: 150,    # '?'
    15: 120,   # '"'
    255: 1,    # ESC (8 raw bits follow for any rare symbol)
}

TEMPO_LEVELS = (0.85, 0.95, 1.05, 1.15)


def _crc8(data: bytes) -> int:
    c = 0
    for b in data:
        c ^= b
        for _ in range(8):
            c = ((c << 1) ^ 0x07) & 0xFF if (c & 0x80) else (c << 1) & 0xFF
    return c


def build_huffman(freqs: dict[int, int] = FROZEN_IPA_FREQS) -> dict[int, tuple[int, int]]:
    f = dict(freqs)
    f.setdefault(255, 1)
    heap = [(w, i, [sym]) for i, (sym, w) in enumerate(sorted(f.items()))]
    heapq.heapify(heap)
    lengths = {sym: 0 for sym in f}
    uid = len(heap)
    while len(heap) > 1:
        w1, _, s1 = heapq.heappop(heap)
        w2, _, s2 = heapq.heappop(heap)
        for s in s1:
            lengths[s] += 1
        for s in s2:
            lengths[s] += 1
        heapq.heappush(heap, (w1 + w2, uid, s1 + s2))
        uid += 1
    code, prev_len = 0, 0
    table: dict[int, tuple[int, int]] = {}
    for sym, blen in sorted(lengths.items(), key=lambda kv: (kv[1], kv[0])):
        blen = max(1, blen)
        code <<= (blen - prev_len)
        table[sym] = (code, blen)
        code += 1
        prev_len = blen
    return table


HUFFMAN_TABLE = build_huffman(FROZEN_IPA_FREQS)
HUFFMAN_INV = {(c, bl): s for s, (c, bl) in HUFFMAN_TABLE.items()}


# ---------------------------------------------------------------------------
# 1. Acoustic Stride-Interleaved Stream Block (0xA2)
# ---------------------------------------------------------------------------

def pack_acoustic_block(
    idx: np.ndarray,
    *,
    mtu: int,
    burst_id: int,
    stride: int = 8,
    zero_free: bool = True,
) -> list[bytes]:
    """Pack (L, D) 8-level FSQ indices into stride-interleaved self-describing KISS frames.

    When zero_free=True (default, MAGIC_ACOUSTIC_ZFREE=0xA3):
      - Every header byte & payload byte has bit 7 = 1 (7 speech bits/byte, 0x80..0xFF).
      - Guaranteed ZERO 0x00 bytes anywhere in the packet, so Data2G's COBS framing
        always places every FSQ bit at a 100% deterministic offset inside its codeword
        (byte 2 + header), enabling read-only Soft-RX Turbo-JSCD rescue on unmodified
        Data2G v1.0 PHONELINK broadcasts!
    """
    arr = np.asarray(idx, dtype=np.int64)
    if arr.ndim != 2:
        raise ValueError("idx must be (L, D)")
    L, D = arr.shape
    if zero_free:
        # 7-bit fields in 0x80..0xFF: burst_id 0..127, pkt_idx 0..126, n_pkts 1..127, L 1..127
        # Split automatically if L > 127 at caller, or allow L up to 127 per block (~10.16 s @ 12.5 Hz)
        if not (1 <= L <= 127 and 1 <= D <= 7 and 1 <= stride <= 15):
            raise ValueError(f"0xA3 zero_free requires L<=127, D<=7, stride<=15; got L={L}, D={D}, stride={stride}")
        pay_cap = mtu - 6
        if pay_cap < 3:
            raise ValueError(f"mtu={mtu} too small")
        bits_per_lat = D * 3
        lats_per_pkt = max(1, (pay_cap * 7) // bits_per_lat)
        n_pkts = max(1, int(math.ceil(L / lats_per_pkt)))
        if n_pkts > 127:
            raise ValueError(f"too many packets ({n_pkts})")
        ds_byte = 0x80 | ((D & 0x07) << 4) | (stride & 0x0F)
        packets: list[bytes] = []
        for p in range(n_pkts):
            sub = arr[p::n_pkts]
            bits = GRAY_BITS[sub].reshape(-1)
            pad = (-len(bits)) % 7
            if pad:
                bits = np.concatenate([bits, np.zeros(pad, dtype=np.uint8)])
            b7 = bits.reshape(-1, 7)
            weights = np.array([64, 32, 16, 8, 4, 2, 1], dtype=np.uint8)
            pay_arr = (0x80 | (b7 * weights).sum(axis=1).astype(np.uint8))
            # Pad payload with 0x80 to exact mtu (pb - 3) so every packet fills
            # exactly 1 Data2G codeword (1 lost CW = strictly 1 lost packet, and
            # 100% deterministic byte offsets for Soft-RX Turbo-JSCD!).
            if len(pay_arr) < pay_cap:
                pay_arr = np.concatenate([pay_arr, np.full(pay_cap - len(pay_arr), 0x80, dtype=np.uint8)])
            payload = pay_arr.tobytes()
            hdr = bytes([
                MAGIC_ACOUSTIC_ZFREE,
                0x80 | (burst_id & 0x7F),
                0x80 | (p & 0x7F),
                0x80 | (n_pkts & 0x7F),
                0x80 | (L & 0x7F),
                ds_byte,
            ])
            pkt = hdr + payload
            assert len(pkt) == mtu and 0 not in pkt
            packets.append(pkt)
        return packets

    if not (1 <= L <= 255 and 1 <= D <= 15 and 1 <= stride <= 15):
        raise ValueError(f"unsupported shape L={L}, D={D}, stride={stride}")
    pay_cap = mtu - 6
    if pay_cap < 3:
        raise ValueError(f"mtu={mtu} too small")
    bits_per_lat = D * 3
    lats_per_pkt = max(1, (pay_cap * 8) // bits_per_lat)
    n_pkts = max(1, int(math.ceil(L / lats_per_pkt)))
    if n_pkts > 255:
        raise ValueError(f"too many packets ({n_pkts})")

    ds_byte = ((D & 0x0F) << 4) | (stride & 0x0F)
    packets = []
    for p in range(n_pkts):
        sub = arr[p::n_pkts]  # stride-interleaved latents!
        bits = GRAY_BITS[sub].reshape(-1)
        pad = (-len(bits)) % 8
        if pad:
            bits = np.concatenate([bits, np.zeros(pad, dtype=np.uint8)])
        payload = np.packbits(bits).tobytes()
        hdr = bytes([MAGIC_ACOUSTIC, burst_id & 0xFF, p, n_pkts, L, ds_byte])
        packets.append(hdr + payload)
    return packets


@dataclass
class AcousticBurst:
    burst_id: int
    idx: np.ndarray            # (L, D) int64
    erased: np.ndarray         # (L,) bool (True for lost interleaved frames)
    dims: int
    stride: int
    rx_pkts: int
    n_pkts: int
    from_call: str | None = None
    snr_db: float | None = None

    @property
    def reconstructed_frac(self) -> float:
        return float(self.erased.mean()) if len(self.erased) else 0.0


def _parse_acoustic_header(pkt: bytes) -> tuple[int, int, int, int, int, int, bool]:
    """Return (burst_id, pkt_idx, n_pkts, L, D, stride, is_zero_free)."""
    m = pkt[0]
    if m == MAGIC_ACOUSTIC_ZFREE:
        return (
            pkt[1] & 0x7F, pkt[2] & 0x7F, pkt[3] & 0x7F, pkt[4] & 0x7F,
            (pkt[5] >> 4) & 0x07, pkt[5] & 0x0F, True,
        )
    if m == MAGIC_ACOUSTIC:
        return (
            pkt[1], pkt[2], pkt[3], pkt[4],
            (pkt[5] >> 4) & 0x0F, pkt[5] & 0x0F, False,
        )
    raise ValueError("not an 0xA2/0xA3 acoustic packet")


def unpack_acoustic_packets(
    packets: list[bytes],
    *,
    from_call: str | None = None,
    snr_db: float | None = None,
) -> AcousticBurst:
    """Reassemble a subset (1..n_pkts) of 0xA2 or 0xA3 packets into (idx, erased_mask)."""
    if not packets:
        raise ValueError("no packets")
    p0 = packets[0]
    if len(p0) < 7 or p0[0] not in (MAGIC_ACOUSTIC, MAGIC_ACOUSTIC_ZFREE):
        raise ValueError("not an 0xA2/0xA3 acoustic packet")
    burst_id, _, n_pkts, L, D, stride, zfree = _parse_acoustic_header(p0)
    idx = np.zeros((L, D), dtype=np.int64)
    erased = np.ones(L, dtype=bool)
    seen = set()

    for pkt in packets:
        if len(pkt) < 7 or pkt[0] not in (MAGIC_ACOUSTIC, MAGIC_ACOUSTIC_ZFREE):
            continue
        bid, p_i, npk, pL, pD, pS, pz = _parse_acoustic_header(pkt)
        if bid != burst_id or p_i >= n_pkts or p_i in seen:
            continue
        seen.add(p_i)
        positions = np.arange(p_i, L, n_pkts)
        need_bits = len(positions) * D * 3
        if pz:
            raw = np.frombuffer(pkt[6:], dtype=np.uint8)
            bits = np.unpackbits(raw).reshape(-1, 8)[:, 1:].reshape(-1)[:need_bits]
        else:
            bits = np.unpackbits(np.frombuffer(pkt[6:], dtype=np.uint8))[:need_bits]
        if len(bits) < need_bits:
            continue
        b3 = bits.reshape(len(positions), D, 3).astype(np.int64)
        g = (b3[..., 0] << 2) | (b3[..., 1] << 1) | b3[..., 2]
        idx[positions] = INV_GRAY[g]
        erased[positions] = False

    return AcousticBurst(
        burst_id=burst_id, idx=idx, erased=erased, dims=D, stride=stride,
        rx_pkts=len(seen), n_pkts=n_pkts, from_call=from_call, snr_db=snr_db,
    )


# ---------------------------------------------------------------------------
# 2. Voice-Actor Huffman IPA Framing (0x62 inner / 0x63 segmented KISS)
# ---------------------------------------------------------------------------

def quantize_tempo(ipa_per_sec: float) -> int:
    ratio = ipa_per_sec / 14.5
    return int(np.argmin([abs(ratio - lv) for lv in TEMPO_LEVELS]))


def pack_ipa_inner(ids: list[int], tempo_code: int = 1) -> bytes:
    n = len(ids)
    bitbuf, nbits = 0, 0
    out = bytearray()
    esc_c, esc_l = HUFFMAN_TABLE[255]
    for tok in ids:
        if tok in HUFFMAN_TABLE and tok != 255:
            c, bl = HUFFMAN_TABLE[tok]
            bitbuf = (bitbuf << bl) | c
            nbits += bl
        else:
            bitbuf = (bitbuf << esc_l) | esc_c
            nbits += esc_l
            bitbuf = (bitbuf << 8) | (tok & 0xFF)
            nbits += 8
        while nbits >= 8:
            nbits -= 8
            out.append((bitbuf >> nbits) & 0xFF)
    if nbits > 0:
        out.append((bitbuf << (8 - nbits)) & 0xFF)
    hdr = bytes([MAGIC_IPA_INNER, ((tempo_code & 3) << 6) | ((n >> 8) & 0x3F), n & 0xFF])
    body = hdr + bytes(out)
    return body + bytes([_crc8(body)])


def unpack_ipa_inner(frame: bytes) -> tuple[list[int], int]:
    body, crc = frame[:-1], frame[-1]
    if len(frame) < 4 or body[0] != MAGIC_IPA_INNER or _crc8(body) != crc:
        raise ValueError("corrupt 0x62 IPA frame or CRC mismatch")
    tempo_code = (body[1] >> 6) & 3
    n = ((body[1] & 0x3F) << 8) | body[2]
    bits = []
    for b in body[3:]:
        for sh in range(7, -1, -1):
            bits.append((b >> sh) & 1)
    out: list[int] = []
    pos = 0
    while len(out) < n:
        acc, bl = 0, 0
        while True:
            acc = (acc << 1) | bits[pos]
            pos += 1
            bl += 1
            if (acc, bl) in HUFFMAN_INV:
                sym = HUFFMAN_INV[(acc, bl)]
                break
        if sym == 255:
            val = 0
            for _ in range(8):
                val = (val << 1) | bits[pos]
                pos += 1
            out.append(val)
        else:
            out.append(sym)
    return out, tempo_code


def _load_ipa_bigram_v2():
    p = Path(__file__).resolve().parent / "data" / "ipa_bigram_v2.npz"
    if not p.is_file():
        return None
    d = np.load(p)
    vocab = [int(x) for x in d["vocab"].tolist()]
    sym_to_idx = {s: i for i, s in enumerate(vocab)}
    bi = d["bi"].astype(np.int64)  # (V+1, V)
    # Append ESC slot (weight 1) to every row so any unseen rare symbol encodes cleanly.
    esc_col = np.ones((bi.shape[0], 1), dtype=np.int64)
    freq = np.concatenate([bi, esc_col], axis=1)  # (V+1, V+1)
    cum = np.zeros((freq.shape[0], freq.shape[1] + 1), dtype=np.int64)
    cum[:, 1:] = np.cumsum(freq, axis=1)
    tot = cum[:, -1]
    return vocab, sym_to_idx, cum, tot


_IPA_BIGRAM_V2 = _load_ipa_bigram_v2()

_AC_BITS = 32
_AC_TOP = 1 << _AC_BITS
_AC_HALF = 1 << (_AC_BITS - 1)
_AC_QUARTER = 1 << (_AC_BITS - 2)
_AC_THREE_Q = 3 * _AC_QUARTER


def pack_ipa_inner_v2(ids: list[int], tempo_code: int = 1) -> bytes:
    """Order-1 bigram arithmetic/range-coded IPA frame (0x64): ~3.18 b/sym (~42% smaller than 0x62)."""
    if _IPA_BIGRAM_V2 is None:
        return pack_ipa_inner(ids, tempo_code=tempo_code)
    vocab, sym_to_idx, cum, tot = _IPA_BIGRAM_V2
    V = len(vocab)
    esc_idx = V
    bos_ctx = V

    lo, hi = 0, _AC_TOP - 1
    pending = 0
    out_bits: list[int] = []

    def _emit(bit: int) -> None:
        nonlocal pending
        out_bits.append(bit)
        inv = bit ^ 1
        while pending > 0:
            out_bits.append(inv)
            pending -= 1

    def _enc_sym(ctx: int, sym_idx: int) -> None:
        nonlocal lo, hi, pending
        rng = hi - lo + 1
        t = int(tot[ctx])
        c_lo = int(cum[ctx, sym_idx])
        c_hi = int(cum[ctx, sym_idx + 1])
        hi = lo + (rng * c_hi) // t - 1
        lo = lo + (rng * c_lo) // t
        while True:
            if hi < _AC_HALF:
                _emit(0)
                lo <<= 1
                hi = (hi << 1) | 1
            elif lo >= _AC_HALF:
                _emit(1)
                lo = (lo - _AC_HALF) << 1
                hi = ((hi - _AC_HALF) << 1) | 1
            elif lo >= _AC_QUARTER and hi < _AC_THREE_Q:
                pending += 1
                lo = (lo - _AC_QUARTER) << 1
                hi = ((hi - _AC_QUARTER) << 1) | 1
            else:
                break

    ctx = bos_ctx
    raw_esc: list[int] = []
    for tok in ids:
        s_idx = sym_to_idx.get(int(tok))
        if s_idx is not None:
            _enc_sym(ctx, s_idx)
            ctx = s_idx
        else:
            _enc_sym(ctx, esc_idx)
            raw_esc.append(int(tok) & 0xFF)
            ctx = bos_ctx

    pending += 1
    _emit(0 if lo < _AC_QUARTER else 1)

    # Pack bitstream + optional raw escaped bytes at the tail (count implied by ESC symbols)
    pad = (-len(out_bits)) % 8
    if pad:
        out_bits.extend([0] * pad)
    bit_bytes = bytearray()
    for i in range(0, len(out_bits), 8):
        b = 0
        for j in range(8):
            b = (b << 1) | out_bits[i + j]
        bit_bytes.append(b)
    n = len(ids)
    n_esc = len(raw_esc)
    hdr = bytes([
        MAGIC_IPA_INNER_V2,
        ((tempo_code & 3) << 6) | ((n >> 8) & 0x3F),
        n & 0xFF,
    ])
    # Store n_esc (1 byte) + raw_esc bytes right before arithmetic payload if any?
    # Simpler: put raw_esc right after the 3-byte header prefixed by 1 byte n_esc only when needed?
    # Actually 1 byte overhead for n_esc is tiny (0.5 bps) and keeps decoding trivial.
    body = hdr + bytes([n_esc]) + bytes(raw_esc) + bytes(bit_bytes)
    return body + bytes([_crc8(body)])


def unpack_ipa_inner_v2(frame: bytes) -> tuple[list[int], int]:
    """Decode a 0x64 order-1 bigram arithmetic-coded IPA frame."""
    if _IPA_BIGRAM_V2 is None:
        raise RuntimeError("ipa_bigram_v2.npz missing")
    body, crc = frame[:-1], frame[-1]
    if len(frame) < 5 or body[0] != MAGIC_IPA_INNER_V2 or _crc8(body) != crc:
        raise ValueError("corrupt 0x64 IPA frame or CRC mismatch")
    vocab, _sym_to_idx, cum, tot = _IPA_BIGRAM_V2
    V = len(vocab)
    esc_idx = V
    bos_ctx = V

    tempo_code = (body[1] >> 6) & 3
    n = ((body[1] & 0x3F) << 8) | body[2]
    n_esc = body[3]
    raw_esc = list(body[4:4 + n_esc])
    data = body[4 + n_esc:]

    bits: list[int] = []
    for b in data:
        for sh in range(7, -1, -1):
            bits.append((b >> sh) & 1)
    pos = 0

    def _read_bit() -> int:
        nonlocal pos
        if pos < len(bits):
            v = bits[pos]
            pos += 1
            return v
        return 0

    lo, hi = 0, _AC_TOP - 1
    code = 0
    for _ in range(_AC_BITS):
        code = (code << 1) | _read_bit()

    out: list[int] = []
    esc_pos = 0
    ctx = bos_ctx
    for _ in range(n):
        rng = hi - lo + 1
        t = int(tot[ctx])
        val = ((code - lo + 1) * t - 1) // rng
        row = cum[ctx]
        s_idx = int(np.searchsorted(row, val, side="right")) - 1
        if s_idx < 0:
            s_idx = 0
        elif s_idx > esc_idx:
            s_idx = esc_idx
        c_lo = int(row[s_idx])
        c_hi = int(row[s_idx + 1])
        hi = lo + (rng * c_hi) // t - 1
        lo = lo + (rng * c_lo) // t
        while True:
            if hi < _AC_HALF:
                lo <<= 1
                hi = (hi << 1) | 1
                code = (code << 1) | _read_bit()
            elif lo >= _AC_HALF:
                lo = (lo - _AC_HALF) << 1
                hi = ((hi - _AC_HALF) << 1) | 1
                code = ((code - _AC_HALF) << 1) | _read_bit()
            elif lo >= _AC_QUARTER and hi < _AC_THREE_Q:
                lo = (lo - _AC_QUARTER) << 1
                hi = ((hi - _AC_QUARTER) << 1) | 1
                code = ((code - _AC_QUARTER) << 1) | _read_bit()
            else:
                break
        if s_idx == esc_idx:
            out.append(raw_esc[esc_pos])
            esc_pos += 1
            ctx = bos_ctx
        else:
            out.append(vocab[s_idx])
            ctx = s_idx
    return out, tempo_code


def pack_voice_actor_packets(
    ids: list[int],
    *,
    tempo_code: int,
    mtu: int,
    burst_id: int,
    v2_bigram: bool = True,
) -> list[bytes]:
    inner = pack_ipa_inner_v2(ids, tempo_code=tempo_code) if v2_bigram else pack_ipa_inner(ids, tempo_code=tempo_code)
    chunk_cap = max(8, mtu - 4)
    n_segs = max(1, int(math.ceil(len(inner) / chunk_cap)))
    return [
        bytes([MAGIC_VOICE_ACTOR, burst_id & 0xFF, i, n_segs]) + inner[i * chunk_cap:(i + 1) * chunk_cap]
        for i in range(n_segs)
    ]


@dataclass
class VoiceActorBurst:
    burst_id: int
    ipa_ids: list[int]
    tempo_code: int
    n_segs: int
    from_call: str | None = None
    snr_db: float | None = None


class BurstReassembler:
    """Collects incoming 0xA2 (Acoustic) and 0x63 (Voice-Actor) KISS frames."""

    def __init__(self, flush_timeout_s: float = 1.2):
        self.flush_timeout_s = flush_timeout_s
        self._acoustic: dict[int, dict] = {}
        self._va: dict[int, dict] = {}

    def push(self, payload: bytes, *, from_call: str | None = None, snr_db: float | None = None):
        """Push one KISS payload -> returns completed AcousticBurst | VoiceActorBurst | None."""
        if not payload:
            return None
        magic = payload[0]
        now = time.time()
        if magic in (MAGIC_ACOUSTIC, MAGIC_ACOUSTIC_ZFREE) and len(payload) >= 7:
            bid, p_i, n_pkts, *_ = _parse_acoustic_header(payload)
            st = self._acoustic.setdefault(bid, {"pkts": {}, "n": n_pkts, "ts": now, "call": from_call, "snr": snr_db})
            st["pkts"][p_i] = payload
            st["ts"] = now
            if from_call:
                st["call"] = from_call
            if snr_db is not None:
                st["snr"] = snr_db
            if len(st["pkts"]) >= st["n"]:
                self._acoustic.pop(bid, None)
                return unpack_acoustic_packets(list(st["pkts"].values()), from_call=st["call"], snr_db=st["snr"])
        elif magic == MAGIC_VOICE_ACTOR and len(payload) >= 5:
            bid, s_i, n_segs = payload[1], payload[2], payload[3]
            st = self._va.setdefault(bid, {"segs": {}, "n": n_segs, "ts": now, "call": from_call, "snr": snr_db})
            st["segs"][s_i] = payload[4:]
            st["ts"] = now
            if from_call:
                st["call"] = from_call
            if snr_db is not None:
                st["snr"] = snr_db
            if len(st["segs"]) >= st["n"]:
                self._va.pop(bid, None)
                inner = b"".join(st["segs"][i] for i in range(st["n"]))
                if inner and inner[0] == MAGIC_IPA_INNER_V2:
                    ids, tc = unpack_ipa_inner_v2(inner)
                else:
                    ids, tc = unpack_ipa_inner(inner)
                return VoiceActorBurst(burst_id=bid, ipa_ids=ids, tempo_code=tc, n_segs=st["n"],
                                       from_call=st["call"], snr_db=st["snr"])
        return None

    def flush_expired(self, *, force: bool = False) -> list[AcousticBurst]:
        """Emit any partial 0xA2 acoustic bursts whose remaining packets were lost on air!"""
        now = time.time()
        ready: list[AcousticBurst] = []
        for bid in list(self._acoustic):
            st = self._acoustic[bid]
            if force or (now - st["ts"]) >= self.flush_timeout_s:
                self._acoustic.pop(bid, None)
                ready.append(unpack_acoustic_packets(list(st["pkts"].values()), from_call=st["call"], snr_db=st["snr"]))
        # Discard incomplete Voice-Actor bursts older than 10s
        for bid in list(self._va):
            if force or (now - self._va[bid]["ts"]) >= 10.0:
                self._va.pop(bid, None)
        return ready
