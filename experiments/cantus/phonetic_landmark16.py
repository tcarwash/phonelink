"""Phonetic 16-ary landmark + negative-space (dead-air) TX for Cantus.

Implements two ideas together (purely acoustic, no transcript/text needed):
1. Negative-space cueing: temporarily ducks/mutes the F1/F2 carriers to
   create natural dead air (receiver static) for aspirates (/h/-like) and
   pre-release stop closures (/p, t, k/-like). Costs ZERO RF power and
   directly signals consonant boundaries to both the ear and the receiver.
2. 4 manner x 4 spectral-band = 16 acoustic-landmark classes (4 bits/event)
   using the verified 64 ms constant-envelope polyphase codebook.
"""
import numpy as np
from scipy import signal
from ab import FS, band, build
from chirp_event import N, HOP, TAPER
from landmark_tx import _make_polyphase

# 4 spectral-centroid bands matching place-of-articulation regions (Hz)
PLACE_BANDS = (
    (400.0, 1200.0),   # bilabial / low
    (700.0, 1700.0),   # low-mid
    (1200.0, 2200.0),  # alveolar / mid-high
    (1600.0, 2650.0),  # sibilant / high
)
MANNERS = ("aspirate_gap", "stop_closure_burst", "fricative_soft", "sibilant_high")

POLY16_PHON = np.array([
    _make_polyphase(26000 + m * 100 + p, f_lo, f_hi, TAPER)
    for m in range(4)
    for p, (f_lo, f_hi) in enumerate(PLACE_BANDS)
])

CLOSURE_N = round(0.032 * FS)  # 32 ms dead-air closure before a burst


def extract_phonetic_events(x):
    """Label-free 16-class acoustic landmark detector.

    Returns list of (start_sample, manner_id, place_id, label16).
    """
    pad_n = 320
    xp = np.pad(x, (pad_n, pad_n))
    times = np.arange(0, len(x), HOP)
    hz = np.fft.rfftfreq(640, 1.0 / FS)
    w = np.hanning(640)
    feats = []
    for t in times:
        a = xp[t:t + 640]
        er = float(np.sqrt(np.mean(a * a)))
        z = (a - a.mean()) * w
        ac = signal.correlate(z, z, mode="full", method="fft")[639:]
        voicing = float(ac[40:201].max() / (ac[0] + 1e-12))
        spec = np.abs(np.fft.rfft(z)) ** 2
        b_e = [float(spec[(hz >= lo) & (hz < hi)].sum()) for lo, hi in PLACE_BANDS]
        hi_ratio = (b_e[2] + b_e[3]) / (sum(b_e) + 1e-12)
        place = int(np.argmax(b_e))
        feats.append((er, voicing, hi_ratio, place))

    er = np.array([f[0] for f in feats])
    v = np.array([f[1] for f in feats])
    hi = np.array([f[2] for f in feats])
    pl = np.array([f[3] for f in feats], dtype=int)
    er /= er.max() + 1e-9

    # Candidate unvoiced/weakly-voiced regions
    unvoiced = ((v < 0.30) & (er > 0.04)) | ((v < 0.46) & (hi > 0.65) & (er > 0.03))
    out = []
    last = -100
    for i in range(1, len(times) - 7):
        if not unvoiced[i] or i - last < 9:
            continue
        sl = slice(i, min(i + 4, len(times)))
        prev_e = float(er[max(0, i - 2):i].mean())
        now_e = float(er[sl].max())
        now_hi = float(np.average(hi[sl], weights=er[sl] + 1e-5))
        place = int(np.bincount(pl[sl], minlength=4).argmax())

        # Manner classification (heuristic, no transcript)
        if now_e < 0.14 and now_hi < 0.55:
            manner = 0  # aspirate / weak breathy (/h/, soft /th/) -> dead-air gap
        elif now_e > 1.65 * (prev_e + 0.015) or unvoiced[sl].sum() < 3:
            manner = 1  # stop / transient -> 32 ms dead-air closure + burst
        elif now_hi >= 0.62:
            manner = 3  # high sibilant (/s, z/) -> sustained high polyphase burst
        else:
            manner = 2  # softer fricative (/f, th, sh/) -> sustained polyphase burst

        start = int(times[i])
        if start + N <= len(x):
            out.append((start, manner, place, manner * 4 + place))
            last = i
    return out


def render_phonetic_neg(x, features, budget: float = 0.75, use_neg_space: bool = True):
    """Render F1/F2 + 16-class phonetic landmarks with optional negative-space gaps."""
    raw, _ = build(x, "f12_eq", features)
    c = raw / max(float(np.max(np.abs(band(raw)))), 1e-9)
    k = np.zeros_like(c)
    ev = extract_phonetic_events(x)
    for start, manner, place, label16 in ev:
        sl = slice(start, start + N)
        if use_neg_space and manner == 0:
            # Pure negative space (dead air / channel static) for /h/-like aspirates
            c[sl] *= (1.0 - 0.92 * TAPER)
        elif use_neg_space and manner == 1:
            # 32 ms dead-air closure before the release burst (classic stop cue!)
            c_start = max(0, start - CLOSURE_N)
            gap_n = start - c_start
            if gap_n > 0:
                c[c_start:start] *= (1.0 - 0.92 * signal.windows.tukey(gap_n, 0.35))
            c[sl] *= (1.0 - budget * TAPER)
            k[sl] += budget * POLY16_PHON[label16]
        else:
            c[sl] *= (1.0 - budget * TAPER)
            k[sl] += budget * POLY16_PHON[label16]
    return c + k, ev
