"""DBPSK waveform smoke-test through the user's independent RFSim IQ model.

**Not a deployable modem.** Symbol and packet timing are supplied perfectly;
there is no detection, clock recovery, carrier acquisition, spectral shaping,
interleaver, coding, or RF hardware. BER/PER are *actual* demodulated bits for
this limited waveform, not RFSim's waveform-error proxy.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np

from .wire import scan_stream
from . import fec


@dataclass(frozen=True)
class Case:
    profile: str
    baud: float
    snr_db: float
    seed: int
    frames: int
    good_frames: int
    bit_errors: int
    total_bits: int
    crc_rejects: int
    version_rejects: int
    codebook_rejects: int
    channel_seconds: float
    ideal_symbol_sync: bool = True
    fec_mode: str = "none"
    coded_bit_errors: int = 0
    coded_bits: int = 0
    fec_corrections: int = 0

    @property
    def ber(self) -> float:
        return self.bit_errors / self.total_bits if self.total_bits else 0.0

    @property
    def per(self) -> float:
        return (self.frames - self.good_frames) / self.frames if self.frames else 0.0


def modulate(packet: bytes, *, sps: int = 128) -> np.ndarray:
    if sps < 8:
        raise ValueError("at least eight IQ samples per symbol required")
    bits = np.unpackbits(np.frombuffer(packet, dtype=np.uint8))
    # +1 pilot symbol enables differential detection of first bit.
    phase = np.concatenate(([1], np.cumprod(1 - 2*bits.astype(np.int8))))
    return np.repeat(phase.astype(np.complex128), sps)


def demodulate(iq: np.ndarray, *, sps: int = 128) -> bytes:
    if len(iq) % sps:
        raise ValueError("input needs whole symbols with idealized known timing")
    # Ignore the early part of each symbol to reduce edge transients.
    symbols = np.asarray(iq).reshape(-1, sps)[:, sps//4:].mean(axis=1)
    d = symbols[1:]*np.conjugate(symbols[:-1])
    bits = (d.real < 0).astype(np.uint8)
    return np.packbits(bits).tobytes()


def simulate(packets: list[bytes], *, profile: str = "mpp", baud: float = 62.5,
             snr_db: float = 10, seed: int = 1, sample_rate: int = 8000,
             fec_mode: str = "none") -> Case:
    try:
        from rfsim import apply_iq
    except ImportError as e:
        raise RuntimeError("RFSim not importable: set PYTHONPATH=/storage5/dev/rfsim") from e
    if baud <= 0 or sample_rate <= 0 or sample_rate/baud < 8:
        raise ValueError("invalid baud/sample_rate")
    sps = round(sample_rate / baud)
    if abs(sps * baud / sample_rate - 1) > 1e-8:
        raise ValueError("baud must divide sample rate (e.g. 31.25, 62.5, 125)")
    if fec_mode not in ("none", "hamming"):
        raise ValueError("fec_mode must be none or hamming")
    good, bit_errors, total, crc, ver, book, seconds = 0, 0, 0, 0, 0, 0, 0.0
    coded_errors = coded_total = corrections = 0
    for i, packet in enumerate(packets):
        coded, relevant_bits = (fec.encode(packet) if fec_mode == "hamming"
                                else (packet, len(packet)*8))
        tx = modulate(coded, sps=sps)
        # One RFSim propagation instance per frame. Continuous slow fading
        # across multiple frames would require ChannelSession.
        rx = apply_iq(tx, sample_rate, profile, snr_db=snr_db,
                      noise_bw_hz=min(sample_rate, max(baud*2, 200)),
                      seed=seed+i)
        demod = demodulate(rx, sps=sps)
        txbits = np.unpackbits(np.frombuffer(coded, dtype=np.uint8))[:relevant_bits]
        rxbits = np.unpackbits(np.frombuffer(demod, dtype=np.uint8))[:relevant_bits]
        coded_errors += int(np.count_nonzero(txbits != rxbits))
        coded_total += relevant_bits
        if fec_mode == "hamming":
            recovered, fixed = fec.decode(demod, len(packet))
            corrections += fixed
        else:
            recovered = demod
        target_bits = np.unpackbits(np.frombuffer(packet, dtype=np.uint8))
        received_bits = np.unpackbits(np.frombuffer(recovered, dtype=np.uint8))
        bit_errors += int(np.count_nonzero(target_bits != received_bits))
        total += len(target_bits)
        check = scan_stream(recovered)
        crc += check.crc_rejects
        ver += check.version_rejects
        book += check.codebook_rejects
        if len(check.frames) == 1 and check.frames[0].to_bytes() == packet:
            good += 1
        seconds += len(tx)/sample_rate
    return Case(profile, baud, snr_db, seed, len(packets), good,
                bit_errors, total, crc, ver, book, seconds,
                fec_mode=fec_mode, coded_bit_errors=coded_errors,
                coded_bits=coded_total, fec_corrections=corrections)
