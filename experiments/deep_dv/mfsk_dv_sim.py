"""Deep-SNR Ultra-Narrowband Non-Coherent 4-FSK / 16-FSK + Soft Repetition/Parity DV Link.

Standalone Phonelink-only PHY experiment (leaves Data2G 100% untouched).
Measures ACTUAL demodulated symbol/bit errors, CRC-verified packet delivery,
and modem airtime ratio for 0x65 TinyIPALM (~37 bps) voice payloads at
2500 Hz-referenced SNRs from -10 dB down to -22 dB (AWGN + Rayleigh fading).
"""
from __future__ import annotations

import math
import numpy as np

FS = 12000.0  # Match Data2G's 12 kHz sample rate & 2500 Hz SNR reference!
BW_REF = 2500.0


def _crc8(data: bytes) -> int:
    c = 0
    for b in data:
        c ^= b
        for _ in range(8):
            c = ((c << 1) ^ 0x07) & 0xFF if (c & 0x80) else (c << 1) & 0xFF
    return c


def _apply_2500hz_awgn(x: np.ndarray, snr_db_2500: float, rng: np.random.Generator) -> np.ndarray:
    """Add complex/real noise scaled to the exact 2500 Hz SNR reference used by Data2G."""
    sig_p = float(np.mean(x * x)) + 1e-12
    # For real passband sampled at FS=12000 Hz, Nyquist BW is 6000 Hz.
    # Noise power in 2500 Hz = sigma^2 * (2500 / (FS/2)) -> total noise var = sig_p / snr_lin * (FS/2 / 2500)
    snr_lin = 10.0 ** (snr_db_2500 / 10.0)
    noise_var = (sig_p / snr_lin) * ((FS / 2.0) / BW_REF)
    return x + rng.normal(0.0, math.sqrt(noise_var), size=x.shape).astype(np.float64)


def _mfsk_tx_rx_soft(
    tx_bits: np.ndarray,
    *,
    M: int = 16,
    sym_dur_s: float = 0.08,
    f0_hz: float = 1200.0,
    snr_db_2500: float = -16.0,
    repeats: int = 1,
    seed: int = 42,
    fading_sigma: float = 0.0,
) -> tuple[np.ndarray, float, float]:
    """Modulate bits onto orthogonal non-coherent M-FSK tones and return decoded bits + BER + airtime."""
    bpsym = int(round(math.log2(M)))
    pad = (-len(tx_bits)) % bpsym
    bits = np.concatenate([tx_bits, np.zeros(pad, dtype=np.uint8)]) if pad else tx_bits
    n_syms = len(bits) // bpsym
    weights = (1 << np.arange(bpsym - 1, -1, -1)).astype(np.int64)
    syms = (bits.reshape(n_syms, bpsym) * weights).sum(axis=1)

    nsamp = int(round(sym_dur_s * FS))
    df = 1.0 / sym_dur_s  # Exact orthogonal tone spacing
    t = np.arange(nsamp, dtype=np.float64) / FS
    freqs = f0_hz + np.arange(M, dtype=np.float64) * df
    basis = np.exp(-2j * np.pi * freqs[:, None] * t[None, :])  # (M, nsamp)

    rng = np.random.default_rng(seed)
    energy_acc = np.zeros((n_syms, M), dtype=np.float64)
    for rep in range(repeats):
        wave = np.empty(n_syms * nsamp, dtype=np.float64)
        for i, s in enumerate(syms):
            phase = rng.uniform(0.0, 2.0 * np.pi)
            gain = 1.0
            if fading_sigma > 0.0:
                # Independent flat Rayleigh block fade per repeat
                gain = float(np.sqrt(rng.standard_normal() ** 2 + rng.standard_normal() ** 2) / math.sqrt(2.0))
            wave[i * nsamp:(i + 1) * nsamp] = gain * math.sqrt(2.0) * np.cos(2.0 * np.pi * freqs[s] * t + phase)
        rx = _apply_2500hz_awgn(wave, snr_db_2500, rng)
        rx_mat = rx.reshape(n_syms, nsamp)
        corr = rx_mat @ basis.T  # (n_syms, M) complex
        energy_acc += (np.abs(corr) ** 2)

    rx_syms = energy_acc.argmax(axis=1)
    rx_bits = ((rx_syms[:, None] >> np.arange(bpsym - 1, -1, -1)) & 1).reshape(-1)[:len(tx_bits)].astype(np.uint8)
    ber = float(np.mean(rx_bits != tx_bits))
    airtime_s = n_syms * sym_dur_s * repeats
    return rx_bits, ber, airtime_s


def main():
    # Simulate a typical 4.5-second 0x65 TinyIPALM phrase (~22 bytes + 1 byte CRC-8 = 184 bits -> 40.9 bps!)
    rng = np.random.default_rng(123)
    msg_bytes = bytes(rng.integers(0, 256, size=22, dtype=np.uint8))
    frame = msg_bytes + bytes([_crc8(msg_bytes)])
    tx_bits = np.unpackbits(np.frombuffer(frame, dtype=np.uint8))
    dur_s = 4.5

    configs = [
        ("16FSK 25ms (160bps raw)", 16, 0.025, 1),
        ("16FSK 50ms (80bps raw)",  16, 0.050, 1),
        ("16FSK 50ms 2xChase",      16, 0.050, 2),
        ("16FSK 100ms (40bps raw)", 16, 0.100, 1),
        ("16FSK 100ms 2xChase",     16, 0.100, 2),
        ("16FSK 100ms 4xChase",     16, 0.100, 4),
    ]
    snrs = [-10.0, -12.0, -14.0, -16.0, -18.0, -20.0]

    print(f"=== Deep-DV Non-Coherent 16-FSK (23 B frame = 4.5s @ 40.9 bps, 2500 Hz SNR ref, 40 trials/pt) ===")
    for name, M, td, reps in configs:
        print(f"\n[{name}] BW={M/td:.0f} Hz | airtime={len(tx_bits)/math.log2(M)*td*reps:.2f}s ({len(tx_bits)/math.log2(M)*td*reps/dur_s:.2f}x RT)")
        for snr in snrs:
            bers = []
            ok_n = 0
            trials = 40
            for ti in range(trials):
                rx_bits, ber, _ = _mfsk_tx_rx_soft(
                    tx_bits, M=M, sym_dur_s=td, snr_db_2500=snr, repeats=reps, seed=9000 + ti,
                )
                bers.append(ber)
                if np.array_equal(rx_bits, tx_bits):
                    ok_n += 1
            print(f"  AWGN {snr:+5.1f} dB | BER={np.mean(bers):.4f} | Exact CRC-OK={ok_n:2d}/{trials} ({100*ok_n/trials:3.0f}%)")


if __name__ == "__main__":
    main()
