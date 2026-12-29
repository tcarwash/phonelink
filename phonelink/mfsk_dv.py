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


# Rate-1/2, K=5 (16-state) convolutional FEC: octal generators (23, 35) -> 0o23=19, 0o35=29
_CONV_K = 5
_CONV_STATES = 1 << (_CONV_K - 1)  # 16
_G0, _G1 = 0o23, 0o35


def _parity(x: int) -> int:
    return bin(x).count("1") & 1


def conv_encode(bits: np.ndarray) -> np.ndarray:
    """Rate-1/2 K=5 convolutional encoder with tail-biting/zero-flush termination."""
    b = np.asarray(bits, dtype=np.uint8).reshape(-1)
    padded = np.concatenate([b, np.zeros(_CONV_K - 1, dtype=np.uint8)])
    out = np.empty(len(padded) * 2, dtype=np.uint8)
    reg = 0
    for i, bit in enumerate(padded):
        reg = ((reg << 1) | int(bit)) & ((1 << _CONV_K) - 1)
        out[2 * i] = _parity(reg & _G0)
        out[2 * i + 1] = _parity(reg & _G1)
    return out


def conv_viterbi_soft(llrs: np.ndarray, n_info_bits: int) -> np.ndarray:
    """Soft-input Viterbi decoder. Positive LLR => bit 0 more likely; negative => bit 1."""
    n_steps = len(llrs) // 2
    INF = -1e18
    pm = np.full(_CONV_STATES, INF, dtype=np.float64)
    pm[0] = 0.0
    prev_state = np.zeros((n_steps, _CONV_STATES), dtype=np.int16)
    prev_bit = np.zeros((n_steps, _CONV_STATES), dtype=np.uint8)

    # Precompute branch outputs
    out0 = np.zeros((_CONV_STATES, 2), dtype=np.int8)
    out1 = np.zeros((_CONV_STATES, 2), dtype=np.int8)
    nxt = np.zeros((_CONV_STATES, 2), dtype=np.int16)
    for s in range(_CONV_STATES):
        for bit in (0, 1):
            reg = ((s << 1) | bit) & ((1 << _CONV_K) - 1)
            nxt[s, bit] = reg & (_CONV_STATES - 1)
            out0[s, bit] = 1 - 2 * _parity(reg & _G0)  # +1 for 0, -1 for 1
            out1[s, bit] = 1 - 2 * _parity(reg & _G1)

    for t in range(n_steps):
        l0 = float(llrs[2 * t])
        l1 = float(llrs[2 * t + 1])
        new_pm = np.full(_CONV_STATES, INF, dtype=np.float64)
        for s in range(_CONV_STATES):
            p = pm[s]
            if p <= INF * 0.5:
                continue
            for bit in (0, 1):
                ns = int(nxt[s, bit])
                bm = l0 * out0[s, bit] + l1 * out1[s, bit]
                cand = p + bm
                if cand > new_pm[ns]:
                    new_pm[ns] = cand
                    prev_state[t, ns] = s
                    prev_bit[t, ns] = bit
        pm = new_pm

    # Traceback from zero-terminated state 0 (or best state if high noise)
    s = 0 if pm[0] > INF * 0.5 else int(np.argmax(pm))
    dec = np.zeros(n_steps, dtype=np.uint8)
    for t in range(n_steps - 1, -1, -1):
        dec[t] = prev_bit[t, s]
        s = int(prev_state[t, s])
    return dec[:n_info_bits]


def _energies_to_bit_llrs(energy_acc: np.ndarray, bpsym: int) -> np.ndarray:
    """Max-log-MAP per-bit LLRs from accumulated non-coherent M-FSK tone energies."""
    n_syms, M = energy_acc.shape
    llrs = np.empty((n_syms, bpsym), dtype=np.float64)
    idx = np.arange(M)
    for b in range(bpsym):
        shift = bpsym - 1 - b
        m0 = ((idx >> shift) & 1) == 0
        e0 = energy_acc[:, m0].max(axis=1)
        e1 = energy_acc[:, ~m0].max(axis=1)
        llrs[:, b] = e0 - e1  # >0 => bit 0 more likely
    return llrs.reshape(-1)


def tx_rx_mfsk(
    payload: bytes,
    *,
    M: int = 64,
    sym_dur_s: float = 0.150,
    f0_hz: float = 1000.0,
    snr_db_2500: float = -14.0,
    repeats: int = 1,
    fec: bool = False,
    seed: int = 42,
) -> dict:
    """Modulate, pass through 2500 Hz-referenced AWGN, and non-coherently demodulate M-FSK.

    When `fec=True`, applies rate-1/2 K=5 convolutional FEC with soft Viterbi decoding
    using max-log-MAP per-bit LLRs from the accumulated tone energies.
    """
    framed = frame_payload(payload)
    info_bits = np.unpackbits(np.frombuffer(framed, dtype=np.uint8))
    tx_bits = conv_encode(info_bits) if fec else info_bits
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

    if fec:
        llrs = _energies_to_bit_llrs(energy_acc, bpsym)[:len(tx_bits)]
        rx_bits = conv_viterbi_soft(llrs, len(info_bits))
    else:
        rx_syms = energy_acc.argmax(axis=1)
        rx_bits = ((rx_syms[:, None] >> np.arange(bpsym - 1, -1, -1)) & 1).reshape(-1)[:len(info_bits)].astype(np.uint8)
    ber = float(np.mean(rx_bits != info_bits))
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
        "fec": bool(fec),
        "snr_db": snr_db_2500,
    }
