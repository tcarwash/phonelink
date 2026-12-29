"""F2-weighted & joint-locked smoothed variants of f12_phon16.

Tests the relational formant hypothesis: F1 carries further at lower frequency,
so tilting carrier power toward F2 (30/70 or 20/80) balances perceived F1/F2
loudness, while keeping F1 and F2 strictly joint-locked (never decoupled).
"""
import numpy as np
from scipy import signal, ndimage, linalg
from ab import FS, HOP, rms, interp, osc, band
from chirp_event import N, TAPER
from phonetic_landmark16 import POLY16_PHON, extract_phonetic_events


def extract_joint_smooth(x):
    """Joint-locked F1+F2+F3 tracker (same all-or-nothing rule as ab.extract)
    with slightly wider F2 range for female voices and stronger temporal smoothing.
    """
    x8 = signal.resample_poly(x, 1, 2)
    win = 240
    half = win // 2
    xp = np.pad(x8, (half, half))
    times = np.arange(0, len(x), HOP) + HOP // 2
    tracks, energy, centroid, voiced = [], [], [], []
    prior = np.array([550.0, 1550.0, 2480.0])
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
            peaks = np.sort(freqs[(freqs > 200) & (freqs < 3750) & (bws > 0) & (bws < 850)])
        except (ValueError, linalg.LinAlgError):
            peaks = np.array([])
        if len(peaks) >= 3:
            guess = peaks[:3]
            if 230 < guess[0] < 1200 and 650 < guess[1] < 2850 and 1600 < guess[2] < 3750:
                prior = 0.35 * prior + 0.65 * guess
        tracks.append(prior.copy())
    e = np.asarray(energy)
    active = e > max(e.max() * 0.035, 1e-6)
    formants = ndimage.median_filter(np.array(tracks), size=(5, 1), mode="nearest")
    formants = np.clip(formants, [330, 700, 1650], [1150, 2550, 2650])
    centroid = np.asarray(centroid)
    fric = active & (~np.asarray(voiced)) & (centroid > 1400)
    cls = np.clip(np.floor((centroid - 1400) / 650), 0, 3).astype(int)
    env = np.where(active, (e / (e.max() + 1e-10)) ** 0.55, 0.0)
    return times, formants, env, active, fric, cls


def render_phon16_weighted(x, features, w1: float = 0.30, w2: float = 0.70, budget: float = 0.75):
    t, f, e, active, fric, cls = features
    n = len(x)
    amp = interp(t, e, n)
    f1 = interp(t, f[:, 0], n)
    f2 = interp(t, f[:, 1], n)
    raw = amp * (np.sqrt(w1) * osc(f1) + np.sqrt(w2) * osc(f2))
    c = raw / max(float(np.max(np.abs(band(raw)))), 1e-9)
    k = np.zeros_like(c)
    ev = extract_phonetic_events(x)
    for start, manner, place, label16 in ev:
        sl = slice(start, start + N)
        c[sl] *= (1.0 - budget * TAPER)
        k[sl] += budget * POLY16_PHON[label16]
    return c + k, ev
