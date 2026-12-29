"""Text-mode fallback packetizer: phoneme IDs + quantized durations.

Kept strictly separate from the core acoustic codec (phonelink.ccodec).
Intended for channels too poor for 450 bps parametric speech (~100-300 bps).
Identity (callsign, profile ID, speaker embedding) never enters this payload.

Wire format (version 1):
    byte 0:      magic/version = 0x54 ('T') | (VERSION << 0) -> 0x51
    byte 1:      unit count N (0..255)
    bytes 2..:   packed N units, each 12 bits:
                   - 7-bit phoneme symbol ID (0..127)
                   - 5-bit duration code (0..31), representing (code + 1) * 20 ms (20..640 ms)
                 (total ceil(N * 12 / 8) bytes)
    last byte:   CRC-8 over header + payload
"""
from __future__ import annotations

from dataclasses import dataclass

MAGIC_VERSION = 0x51  # high nibble 0x5 ('text fallback'), low nibble version 1
DUR_STEP_MS = 20
MAX_PHONEME_ID = 127
MAX_DUR_CODE = 31
MAX_UNITS = 255


@dataclass(frozen=True)
class PhonemeUnit:
    phoneme_id: int
    duration_ms: int


def _crc8(data: bytes) -> int:
    crc = 0
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if (crc & 0x80) else (crc << 1) & 0xFF
    return crc


def quantize_duration_ms(duration_ms: int) -> int:
    """Quantize duration in ms to a 5-bit code (0..31) in 20 ms steps."""
    code = round(duration_ms / DUR_STEP_MS) - 1
    return max(0, min(MAX_DUR_CODE, int(code)))


def dequantize_duration_ms(code: int) -> int:
    return (int(code) + 1) * DUR_STEP_MS


def encode_units(units: list[PhonemeUnit]) -> bytes:
    """Pack phoneme ID + duration pairs into a versioned CRC-protected frame."""
    if len(units) > MAX_UNITS:
        raise ValueError(f"too many units ({len(units)} > {MAX_UNITS})")
    words = []
    for u in units:
        if not (0 <= u.phoneme_id <= MAX_PHONEME_ID):
            raise ValueError(f"phoneme_id out of range: {u.phoneme_id}")
        dcode = quantize_duration_ms(u.duration_ms)
        words.append((u.phoneme_id << 5) | dcode)

    payload = bytearray()
    i = 0
    while i < len(words):
        w0 = words[i]
        if i + 1 < len(words):
            w1 = words[i + 1]
            payload.append((w0 >> 4) & 0xFF)
            payload.append(((w0 & 0x0F) << 4) | ((w1 >> 8) & 0x0F))
            payload.append(w1 & 0xFF)
            i += 2
        else:
            payload.append((w0 >> 4) & 0xFF)
            payload.append((w0 & 0x0F) << 4)
            i += 1

    body = bytes([MAGIC_VERSION, len(units)]) + bytes(payload)
    return body + bytes([_crc8(body)])


def decode_units(frame: bytes) -> list[PhonemeUnit]:
    """Unpack and verify a text-mode fallback frame."""
    if len(frame) < 3:
        raise ValueError("frame too short")
    body, crc = frame[:-1], frame[-1]
    if _crc8(body) != crc:
        raise ValueError("CRC mismatch")
    if body[0] != MAGIC_VERSION:
        raise ValueError(f"unsupported magic/version: 0x{body[0]:02x}")
    count = body[1]
    payload = body[2:]
    expected_len = (count * 12 + 7) // 8
    if len(payload) != expected_len:
        raise ValueError(f"length mismatch: got {len(payload)}, expected {expected_len}")

    units: list[PhonemeUnit] = []
    pos = 0
    for i in range(0, count, 2):
        if i + 1 < count:
            b0, b1, b2 = payload[pos], payload[pos + 1], payload[pos + 2]
            w0 = (b0 << 4) | (b1 >> 4)
            w1 = ((b1 & 0x0F) << 8) | b2
            units.append(PhonemeUnit(w0 >> 5, dequantize_duration_ms(w0 & 0x1F)))
            units.append(PhonemeUnit(w1 >> 5, dequantize_duration_ms(w1 & 0x1F)))
            pos += 3
        else:
            b0, b1 = payload[pos], payload[pos + 1]
            w0 = (b0 << 4) | (b1 >> 4)
            units.append(PhonemeUnit(w0 >> 5, dequantize_duration_ms(w0 & 0x1F)))
            pos += 2
    return units


def estimate_bitrate_bps(units: list[PhonemeUnit]) -> float:
    """Return actual encoded bitrate (including header and CRC) in bps."""
    if not units:
        return 0.0
    total_ms = sum(dequantize_duration_ms(quantize_duration_ms(u.duration_ms)) for u in units)
    if total_ms <= 0:
        return 0.0
    frame = encode_units(units)
    return (len(frame) * 8) / (total_ms / 1000.0)
