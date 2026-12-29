"""Standalone non-coherent orthogonal 16-FSK / 64-FSK Deep-DV modem for Phonelink.

Phonelink-only experimental PHY (leaves Data2G 100% untouched).
Carries compact `0x65` TinyIPALM (~37 bps) Voice-Actor frames below Data2G's
preamble-sync floor (-12 to -18 dB @ 2500 Hz SNR reference) with zero carrier
phase lock and optional non-coherent Chase energy combining across repeats.
"""
from __future__ import annotations

import math
import numpy as np

FS = 12000.0
BW_REF = 2500.0


def _crc8(data: bytes) -> int:
    c = 0
    for b in data:
        c ^= b
        for _ in range(8):
            c = ((c << 1) ^ 0x07) & 0xFF if (c & 0x80) else (c << 1) & 0xFF
    return c


def frame_payload(payload: bytes) -> bytes:
    """Wrap raw payload bytes as [len_hi][len_lo][payload][crc8]."""
    n = len(payload)
    body = bytes([(n >> 8) & 0xFF, n & 0xFF]) + bytes(payload)
    return body + bytes([_crc8(body)])


def unframe_payload(frame: bytes) -> tuple[bytes, bool]:
    """Validate CRC-8 and length header; returns (payload, ok)."""
    if len(frame) < 3:
        return b"", False
    n = (frame[0] << 8) | frame[1]
    if 2 + n + 1 > len(frame):
        return b"", False
    body = frame[:2 + n]
    crc = frame[2 + n]
    if _crc8(body) != crc:
        return b"", False
    return body[2:], True


def _apply_2500hz_awgn(x: np.ndarray, snr_db_2500: float, rng: np.random.Generator) -> np.ndarray:
    sig_p = float(np.mean(x * x)) + 1e-12
    snr_lin = 10.0 ** (float(snr_db_2500) / 10.0)
    noise_var = (sig_p / snr_lin) * ((FS / 2.0) / BW_REF)
    return x + rng.normal(0.0, math.sqrt(noise_var), size=x.shape).astype(np.float64)


def tx_rx_mfsk(
    payload: bytes,
    *,
    M: int = 64,
    sym_dur_s: float = 0.150,
    f0_hz: float = 1000.0,
    snr_db_2500: float = -14.0,
    repeats: int = 1,
    seed: int = 42,
) -> dict:
    """Modulate, pass through 2500 Hz-referenced AWGN, and non-coherently demodulate M-FSK.

    Returns dict with exact demodulated `ok`, `payload`, `ber`, `airtime_s`, `bw_hz`.
    """
    framed = frame_payload(payload)
    tx_bits = np.unpackbits(np.frombuffer(framed, dtype=np.uint8))
    bpsym = int(round(math.log2(M)))
    pad = (-len(tx_bits)) % bpsym
    bits = np.concatenate([tx_bits, np.zeros(pad, dtype=np.uint8)]) if pad else tx_bits
    n_syms = len(bits) // bpsym
    weights = (1 << np.arange(bpsym - 1, -1, -1)).astype(np.int64)
    syms = (bits.reshape(n_syms, bpsym) * weights).sum(axis=1)

    nsamp = int(round(sym_dur_s * FS))
    df = 1.0 / sym_dur_s
    t = np.arange(nsamp, dtype=np.float64) / FS
    freqs = f0_hz + np.arange(M, dtype=np.float64) * df
    basis = np.exp(-2j * np.pi * freqs[:, None] * t[None, :])

    rng = np.random.default_rng(int(seed))
    energy_acc = np.zeros((n_syms, M), dtype=np.float64)
    for _ in range(max(1, int(repeats))):
        wave = np.empty(n_syms * nsamp, dtype=np.float64)
        for i, s in enumerate(syms):
            phase = rng.uniform(0.0, 2.0 * np.pi)
            wave[i * nsamp:(i + 1) * nsamp] = math.sqrt(2.0) * np.cos(2.0 * np.pi * freqs[s] * t + phase)
        rx = _apply_2500hz_awgn(wave, snr_db_2500, rng)
        corr = rx.reshape(n_syms, nsamp) @ basis.T
        energy_acc += np.abs(corr) ** 2

    rx_syms = energy_acc.argmax(axis=1)
    rx_bits = ((rx_syms[:, None] >> np.arange(bpsym - 1, -1, -1)) & 1).reshape(-1)[:len(tx_bits)].astype(np.uint8)
    ber = float(np.mean(rx_bits != tx_bits))
    rx_bytes = np.packbits(rx_bits).tobytes()
    got_pay, crc_ok = unframe_payload(rx_bytes)
    ok = bool(crc_ok and got_pay == payload)
    airtime_s = float(n_syms * sym_dur_s * max(1, int(repeats)))
    return {
        "ok": ok,
        "crc_ok": crc_ok,
        "payload": got_pay if ok else b"",
        "ber": round(ber, 5),
        "airtime_s": round(airtime_s, 2),
        "bw_hz": round(M / sym_dur_s, 1),
        "M": M,
        "sym_dur_s": sym_dur_s,
        "repeats": max(1, int(repeats)),
        "snr_db": snr_db_2500,
    }
