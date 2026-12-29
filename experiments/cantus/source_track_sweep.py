"""Test 1: Alternative source tracks vs SSB-level & F1/F2 through AWGN.

Compares on 216 isolated NATO words (36 words x 6 voices, cross-voice
leave-one-voice-out template matching, chance ~2.8%):
- ssb_level: compressed/soft-limited SSB baseline
- f12_eq: current LPC F1/F2 equal power
- peaks2: two strongest STFT spectral peaks (>=200 Hz apart) + envelope
- bands3_tone: 3 coarse band envelopes modulating 3 fixed carriers (600, 1300, 2150 Hz)
- bands3_noise: 3 coarse band envelopes modulating 3 band-shaped noise carriers

Evaluates both equal PEAK power and equal AVERAGE power across clean, 10, 5, 0, -3 dB.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy import signal

from ab import FS, BW, HOP, band, build, extract, interp, osc, read_wav
from copy_channel import apply_iq

BANDS3 = ((300.0, 900.0), (900.0, 1700.0), (1700.0, 2700.0))
CARRIERS3 = (600.0, 1300.0, 2150.0)
SNRS = (None, 10, 5, 0, -3)
MODES = ("ssb_level", "f12_eq", "peaks2", "bands3_tone", "bands3_noise")

# Precompute 3 bandpass filters for bands3
SOS3 = [signal.butter(4, (lo, hi), fs=FS, btype="bandpass", output="sos") for lo, hi in BANDS3]


def _stft_mag(audio):
    f, t, Z = signal.stft(audio, fs=FS, nperseg=512, noverlap=512 - HOP, boundary="zeros")
    return f, t, np.abs(Z)


def render_tx(x, mode, f_v1=None, seed=0):
    n = len(x)
    if mode == "ssb_level":
        z = signal.hilbert(x)
        mag = np.abs(z)
        s = np.tanh(2.5 * mag / max(float(np.percentile(mag, 95)), 1e-9))
        z = z * (s / np.maximum(mag, 1e-9))
    elif mode == "f12_eq":
        if f_v1 is None:
            f_v1 = extract(x)
        z, _ = build(x, "f12_eq", f_v1)
    elif mode == "peaks2":
        freqs, times, M = _stft_mag(x)
        valid = (freqs >= 300.0) & (freqs <= 2700.0)
        fv = freqs[valid]
        Mv = M[valid]
        f1 = np.zeros(len(times))
        f2 = np.zeros(len(times))
        env = np.zeros(len(times))
        for i in range(len(times)):
            col = Mv[:, i]
            env[i] = float(np.sqrt(np.mean(col ** 2)))
            p1 = int(np.argmax(col))
            col2 = col.copy()
            col2[np.abs(fv - fv[p1]) < 220.0] = 0.0
            p2 = int(np.argmax(col2))
            a, b = sorted((float(fv[p1]), float(fv[p2])))
            f1[i], f2[i] = a, b
        env = env / max(float(env.max()), 1e-9)
        env = np.where(env > 0.04, env ** 0.55, 0.0)
        ts = times * FS
        amp = interp(ts, env, n)
        z = amp * (np.sqrt(0.30) * osc(interp(ts, f1, n)) + np.sqrt(0.70) * osc(interp(ts, f2, n)))
    elif mode in ("bands3_tone", "bands3_noise"):
        rng = np.random.default_rng(seed)
        t_axis = np.arange(n) / FS
        z = np.zeros(n, dtype=np.complex128)
        for j, sos in enumerate(SOS3):
            bx = signal.sosfiltfilt(sos, x)
            env = np.sqrt(np.maximum(signal.sosfiltfilt(signal.butter(2, 25.0, fs=FS, output="sos"), bx * bx), 0.0))
            if mode == "bands3_tone":
                carrier = np.exp(2j * np.pi * CARRIERS3[j] * t_axis)
            else:
                noise = rng.standard_normal(n)
                carrier = signal.hilbert(signal.sosfiltfilt(sos, noise))
                carrier = carrier / max(float(np.sqrt(np.mean(np.abs(carrier) ** 2))), 1e-9)
            z += env * carrier
    else:
        raise ValueError(mode)
    return band(z)


def feat_vec(audio, n_bins=12):
    """Compact fixed-length time-frequency log-energy descriptor for cross-voice matching."""
    f, _, Z = signal.stft(audio, fs=FS, nperseg=512, noverlap=256, boundary="zeros")
    M = np.abs(Z[(f >= 300.0) & (f <= 2700.0)])
    # Collapse to 8 coarse log-frequency bands x 12 time segments
    nb = 8
    edges = np.linspace(0, M.shape[0], nb + 1, dtype=int)
    B = np.stack([M[edges[i]:edges[i + 1]].mean(axis=0) for i in range(nb)], axis=0)
    # Trim low-energy edges slightly and resample to n_bins time frames
    t_idx = np.linspace(0, B.shape[1] - 1, n_bins).astype(int)
    v = np.log1p(10.0 * B[:, t_idx]).reshape(-1)
    v -= v.mean()
    return v / max(float(np.linalg.norm(v)), 1e-9)


def leave_one_voice_out_acc(feats, labels, voices):
    """Match each clip to the nearest clip from a *different* voice."""
    F = np.stack(feats, axis=0)
    S = F @ F.T
    correct = 0
    for i in range(len(labels)):
        mask = np.array([voices[j] != voices[i] for j in range(len(labels))])
        sims = np.where(mask, S[i], -1e9)
        if labels[int(np.argmax(sims))] == labels[i]:
            correct += 1
    return correct / len(labels)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, default=Path("demo/cantus/natural-nato-v1/manifest.json"))
    p.add_argument("--out", type=Path, default=Path("demo/cantus/source-track-sweep-v1"))
    a = p.parse_args()

    d = json.loads(a.manifest.read_text())
    rows = [r for r in d["source_plan"] if r.get("kind") == "isolated"]
    labels = [r["label"] for r in rows]
    voices = [r["voice"] for r in rows]
    print(f"Loaded {len(rows)} isolated words across {len(set(voices))} voices", flush=True)

    # Pre-load audio and v1 formants once
    xs = [read_wav(r["path"]) for r in rows]
    f1s = [extract(x) for x in xs]

    results = {}
    for pwr in ("peak", "mean"):
        print(f"\n=== Power reference: {pwr.upper()} ===", flush=True)
        results[pwr] = {}
        for mode in MODES:
            txs = []
            paprs = []
            for i, x in enumerate(xs):
                z = render_tx(x, mode, f_v1=f1s[i], seed=1000 + i)
                p_arr = np.abs(z) ** 2
                paprs.append(float(10.0 * np.log10(np.max(p_arr) / (np.mean(p_arr) + 1e-12))))
                if pwr == "peak":
                    z = z / max(float(np.max(np.abs(z))), 1e-12)
                else:
                    z = z / max(float(np.sqrt(np.mean(p_arr))), 1e-12)
                txs.append(z)
            med_papr = float(np.median(paprs))
            row_res = {"median_papr_db": med_papr, "snrs": {}}
            line = f"  {mode:13s} (PAPR {med_papr:4.1f} dB):"
            for snr in SNRS:
                feats = []
                for i, z in enumerate(txs):
                    if snr is None:
                        rx = z
                    else:
                        rx = apply_iq(z, FS, "awgn", snr_db=snr, noise_bw_hz=BW, signal_power=1.0, seed=42000 + i * 17)
                    feats.append(feat_vec(band(rx).real))
                acc = leave_one_voice_out_acc(feats, labels, voices)
                key = "clean" if snr is None else f"{snr:+d}dB"
                row_res["snrs"][key] = acc
                line += f"  {key}={acc:4.0%}"
            results[pwr][mode] = row_res
            print(line, flush=True)

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
