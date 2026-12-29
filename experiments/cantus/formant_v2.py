"""Improved formant tracker (v2) eliminating rigid peaks[:3] freezes.

Leaves ab.py completely untouched (preserving all historical DSP signatures).
Key improvements:
- Selects each formant (F1, F2, F3) independently by closest match to the
  previous estimate inside physiological bounds (instead of requiring peaks[:3]
  to all simultaneously pass a rigid gate).
- Allows F1 and F2 to update even when F3 is absent/out-of-range.
- Slightly raises F2 ceiling (2950 Hz) for female / higher-F0 voices.
"""
import numpy as np
from scipy import signal, ndimage, linalg
from ab import FS, HOP, rms


def _pick_formant(peaks, lo, hi, prior_val):
    cand = peaks[(peaks > lo) & (peaks < hi)]
    if not len(cand):
        return None
    return float(cand[np.argmin(np.abs(cand - prior_val))])


def extract_v2(x):
    """Drop-in replacement for ab.extract(x) returning (times, formants, env, active, fric, cls)."""
    x8 = signal.resample_poly(x, 1, 2)
    win = 240
    half = win // 2
    xp = np.pad(x8, (half, half))
    times = np.arange(0, len(x), HOP) + HOP // 2
    tracks, energy, centroid, voiced = [], [], [], []
    prior = np.array([550.0, 1550.0, 2500.0])

    for t in times:
        fr = xp[t // 2:t // 2 + win]
        if len(fr) < win:
            fr = np.pad(fr, (0, win - len(fr)))
        energy.append(rms(fr))
        z = fr - np.mean(fr)
        autoc = signal.correlate(z, z, mode="full", method="fft")[win - 1:]
        corr = autoc[24:116] / (autoc[0] + 1e-12)
        voiced.append(np.max(corr) > 0.42)
        spec = np.abs(np.fft.rfft(z * np.hanning(win), 512)) ** 2
        hz = np.fft.rfftfreq(512, 1 / 8000)
        centroid.append(float(np.sum(hz * spec) / (np.sum(spec) + 1e-12)))

        pre = signal.lfilter([1, -0.95], [1], z) * np.hamming(win)
        ac = signal.correlate(pre, pre, mode="full", method="fft")[win - 1:win + 12]
        try:
            coef = linalg.solve_toeplitz(
                ac[:12] + np.r_[max(ac[0] * 1e-5, 1e-10), np.zeros(11)],
                -ac[1:13],
            )
            roots = np.roots(np.r_[1, coef])
            roots = roots[np.imag(roots) > 0]
            freqs = np.angle(roots) * 8000 / (2 * np.pi)
            bws = -8000 / np.pi * np.log(np.maximum(np.abs(roots), 1e-12))
            peaks = np.sort(freqs[(freqs > 200) & (freqs < 3800) & (bws > 0) & (bws < 900)])
        except (ValueError, linalg.LinAlgError):
            peaks = np.array([])

        if len(peaks):
            f1 = _pick_formant(peaks, 230.0, 1250.0, prior[0])
            f2_lo = max(700.0, (f1 + 150.0) if f1 is not None else 700.0)
            f2 = _pick_formant(peaks, f2_lo, 2950.0, prior[1])
            f3_lo = max(1800.0, (f2 + 200.0) if f2 is not None else 1800.0)
            f3 = _pick_formant(peaks, f3_lo, 3800.0, prior[2])
            if f1 is not None:
                prior[0] = 0.25 * prior[0] + 0.75 * f1
            if f2 is not None:
                prior[1] = 0.25 * prior[1] + 0.75 * f2
            if f3 is not None:
                prior[2] = 0.25 * prior[2] + 0.75 * f3

        tracks.append(prior.copy())

    e = np.asarray(energy)
    active = e > max(e.max() * 0.035, 1e-6)
    formants = ndimage.median_filter(np.array(tracks), size=(3, 1), mode="nearest")
    formants = np.clip(formants, [330, 700, 1650], [1150, 2550, 2650])
    centroid = np.asarray(centroid)
    fric = active & (~np.asarray(voiced)) & (centroid > 1400)
    cls = np.clip(np.floor((centroid - 1400) / 650), 0, 3).astype(int)
    env = np.where(active, (e / (e.max() + 1e-10)) ** 0.55, 0.0)
    return times, formants, env, active, fric, cls
