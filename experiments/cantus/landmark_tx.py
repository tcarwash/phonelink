"""Noise-like constant-envelope polyphase landmark bursts for Cantus.

Alternative to linear FM sweeps (chirp_event.py) using the exact same
label-free acoustic event detector and power-switched TX architecture.
Replaces sweeping chirps with band-shaped, constant-envelope polyphase
bursts (low/high band x short transient / sustained fricative feel) so
the burst sounds more like a crisp consonant cue than a tonal glide,
while keeping matched-filter processing gain and low PAPR.

Also includes LoRa-style 8-ary / 16-ary cyclic-shift chirp codebook
helpers for future high-information-density side-channel experiments.
"""
import numpy as np
from scipy import signal
from ab import FS, band, build
from chirp_event import (
    N, HOP, T, TAPER, OFFSETS, RX_FILTER,
    events as chirp_events,
    CODEBOOK as CHIRP_CODEBOOK,
    BANK as CHIRP_BANK,
    evidence as chirp_evidence,
    batch_evidence as chirp_batch_evidence,
)

# Four band-shaped, constant-envelope polyphase/Golay-like bursts.
# Class 0: low-transient  (400-1500 Hz, short 32 ms energy profile)
# Class 1: low-sustained  (400-1500 Hz, full 64 ms)
# Class 2: high-transient (1500-2650 Hz, short 32 ms energy profile)
# Class 3: high-sustained (1500-2650 Hz, full 64 ms)
SHORT_N = round(0.032 * FS)
SHORT_TAPER = np.zeros(N)
SHORT_TAPER[:SHORT_N] = signal.windows.tukey(SHORT_N, 0.35)


def _make_polyphase(seed: int, f_lo: float, f_hi: float, taper: np.ndarray) -> np.ndarray:
    """Create a near-constant-envelope, spectrally-shaped pseudo-noise burst.

    Uses iterative Gerchberg-Saxton / phase-projection: alternate between
    bandpass projection in frequency and unit-modulus projection in time.
    """
    rng = np.random.default_rng(seed)
    z = np.exp(1j * rng.uniform(-np.pi, np.pi, N))
    freqs = np.fft.fftfreq(N, 1.0 / FS)
    mask = (freqs >= f_lo) & (freqs <= f_hi)
    for _ in range(18):
        Z = np.fft.fft(z)
        Z[~mask] = 0.0
        w = np.fft.ifft(Z)
        z = w / np.maximum(np.abs(w), 1e-12)
    return taper * z


POLY_CODEBOOK = np.array([
    _make_polyphase(9001, 400.0, 1500.0, SHORT_TAPER),
    _make_polyphase(9002, 400.0, 1500.0, TAPER),
    _make_polyphase(9003, 1500.0, 2650.0, SHORT_TAPER),
    _make_polyphase(9004, 1500.0, 2650.0, TAPER),
])

POLY64_CODEBOOK = np.array([
    _make_polyphase(9001, 400.0, 1500.0, TAPER),
    _make_polyphase(9002, 400.0, 1500.0, TAPER),
    _make_polyphase(9003, 1500.0, 2650.0, TAPER),
    _make_polyphase(9004, 1500.0, 2650.0, TAPER),
])

POLY_MODES = {
    "f12_poly55": 0.55,
    "f12_poly75": 0.75,
    "f12_poly_soft": 0.55,
    "f12_poly64": 0.75,
}


def components_poly(x, features, budget: float = 0.75, full64: bool = False):
    raw, _ = build(x, "f12_eq", features)
    c = raw / max(float(np.max(np.abs(band(raw)))), 1e-9)
    k = np.zeros_like(c)
    ev = chirp_events(x)
    cb = POLY64_CODEBOOK if full64 else POLY_CODEBOOK
    for start, label in ev:
        sl = slice(start, start + N)
        taper = TAPER if (full64 or label not in (0, 2)) else SHORT_TAPER
        c[sl] *= (1.0 - budget * taper)
        k[sl] += budget * cb[label]
    return c, k, ev


def render_poly(x, mode: str, features):
    c, k, _ = components_poly(x, features, POLY_MODES[mode], full64=(mode == "f12_poly64"))
    return c + k, []


def _build_bank(codebook, offsets=OFFSETS):
    bank = []
    for b in codebook:
        for off in offsets:
            z = b * np.exp(2j * np.pi * off * T)
            a = np.pad(z, (320, 320))
            f = signal.sosfilt(RX_FILTER, band(band(a)))[320:320 + N]
            bank.append(f / np.sqrt(np.sum(np.abs(f) ** 2)))
    return np.array(bank)


POLY_BANK = _build_bank(POLY_CODEBOOK, OFFSETS)
POLY64_BANK = _build_bank(POLY64_CODEBOOK, OFFSETS)


def _evidence_with_bank(z, bank):
    if len(z) < N:
        return np.empty((0, 4)), np.empty(0)
    p = np.r_[0.0, np.cumsum(np.abs(z) ** 2)]
    den = np.sqrt(np.maximum(p[N:] - p[:-N], 1e-12))
    a = np.stack([np.abs(signal.fftconvolve(z, b[::-1].conj(), mode="valid")) for b in bank], axis=-1)
    a = a.reshape(len(a), 4, len(OFFSETS)).max(axis=-1)
    return a / den[:, None] * np.sqrt(2.0), a.max(axis=1)


def poly_evidence(z):
    return _evidence_with_bank(z, POLY_BANK)


def poly64_evidence(z):
    return _evidence_with_bank(z, POLY64_BANK)


def poly_batch_evidence(audio):
    return poly_evidence(signal.sosfilt(RX_FILTER, np.asarray(audio, float)))


def poly64_batch_evidence(audio):
    return poly64_evidence(signal.sosfilt(RX_FILTER, np.asarray(audio, float)))


def poly_candidates(audio):
    sc, amp = poly_batch_evidence(audio)
    if not len(amp):
        return []
    inds = signal.find_peaks(amp, distance=round(0.075 * FS))[0]
    return [
        dict(
            start=int(i),
            label=int(np.argmax(sc[i])),
            score=float(sc[i].max()),
            evidence=sc[i].tolist(),
            amplitude=float(amp[i]),
        )
        for i in inds
    ]


def eval_detector(ev, audio, kind: str = "chirp", threshold: float = 0.42, tolerance: int = round(0.014 * FS)):
    if kind == "chirp":
        sc, amp = chirp_batch_evidence(audio)
    elif kind == "poly64":
        sc, amp = poly64_batch_evidence(audio)
    else:
        sc, amp = poly_batch_evidence(audio)
    if not len(amp):
        return dict(sent=len(ev), accepted=0, correct=0)
    inds = signal.find_peaks(amp, distance=round(0.075 * FS))[0]
    ds = [
        dict(start=int(i), label=int(np.argmax(sc[i])), score=float(sc[i].max()))
        for i in inds
        if float(sc[i].max()) >= threshold
    ]
    used = set()
    ok = 0
    for d in sorted(ds, key=lambda v: v["score"], reverse=True):
        near = [
            (abs(t - d["start"]), i)
            for i, (t, label) in enumerate(ev)
            if i not in used and label == d["label"] and abs(t - d["start"]) <= tolerance
        ]
        if near:
            used.add(min(near)[1])
            ok += 1
    return dict(sent=len(ev), accepted=len(ds), correct=ok)
