"""16-ary (4-bit/event) constant-envelope polyphase landmark burst benchmark.

Tests whether expanding f12_poly64 from 4 classes (2 bits/event) to 16
orthogonal classes (4 bits/event) preserves ~100% cue recovery across
clean, 0 dB AWGN, +15 Hz CFO, tonal QRM, and HF multipath (mpp, nvis-d).

Uses 4 band shapes x 4 orthogonal polyphase sequences inside the same
64 ms burst duration and 75% power-switching budget.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy import signal

from ab import FS, BW, band, build, extract, read_wav
from chirp_event import N, T, TAPER, OFFSETS, RX_FILTER, events as chirp_events
from landmark_tx import _make_polyphase
from copy_channel import apply_iq

CONDS = (
    ("clean", None, 0.0),
    ("awgn", 0, 0.0),
    ("awgn", -5, 0.0),
    ("qrm1", 0, 0.0),
    ("qrm3", 0, 0.0),
    ("mpp", 0, 0.0),
    ("nvis-d", 0, 0.0),
    ("awgn", 0, 15.0),
)

# 4 spectral bands x 4 distinct random seeds -> 16 constant-envelope bursts
BANDS = (
    (400.0, 1200.0),
    (700.0, 1700.0),
    (1200.0, 2200.0),
    (1600.0, 2650.0),
)
POLY16 = np.array([
    _make_polyphase(16000 + b * 100 + s, f_lo, f_hi, TAPER)
    for b, (f_lo, f_hi) in enumerate(BANDS)
    for s in range(4)
])


def build_bank(codebook, offsets=OFFSETS):
    bank = []
    for b in codebook:
        for off in offsets:
            z = b * np.exp(2j * np.pi * off * T)
            a = np.pad(z, (320, 320))
            f = signal.sosfilt(RX_FILTER, band(band(a)))[320:320 + N]
            bank.append(f / np.sqrt(np.sum(np.abs(f) ** 2)))
    return np.array(bank)


BANK16 = build_bank(POLY16, OFFSETS)


def max_crosscorr(codebook):
    n = len(codebook)
    normed = codebook / np.sqrt(np.sum(np.abs(codebook) ** 2, axis=1, keepdims=True))
    G = np.abs(normed @ normed.conj().T)
    np.fill_diagonal(G, 0.0)
    return float(G.max()), float(np.mean(G[np.triu_indices(n, 1)]))


def evidence16(audio):
    z = signal.sosfilt(RX_FILTER, np.asarray(audio, float))
    if len(z) < N:
        return np.empty((0, 16)), np.empty(0)
    p = np.r_[0.0, np.cumsum(np.abs(z) ** 2)]
    den = np.sqrt(np.maximum(p[N:] - p[:-N], 1e-12))
    a = np.stack([np.abs(signal.fftconvolve(z, b[::-1].conj(), mode="valid")) for b in BANK16], axis=-1)
    a = a.reshape(len(a), 16, len(OFFSETS)).max(axis=-1)
    return a / den[:, None] * np.sqrt(2.0), a.max(axis=1)


def render16(x, features, budget=0.75, clip_idx=0):
    raw, _ = build(x, "f12_eq", features)
    c = raw / max(float(np.max(np.abs(band(raw)))), 1e-9)
    k = np.zeros_like(c)
    ev = []
    for j, (start, coarse) in enumerate(chirp_events(x)):
        # Map 4 coarse acoustic classes to 16 symbols deterministically
        # (assigning sub-class 0..3 cycles through all 4 orthogonal sequences per band)
        sub = (clip_idx + j) % 4
        label16 = coarse * 4 + sub
        sl = slice(start, start + N)
        c[sl] *= (1.0 - budget * TAPER)
        k[sl] += budget * POLY16[label16]
        ev.append((start, label16))
    return c, k, ev


def eval_det16(ev, audio, threshold=0.45, tolerance=round(0.014 * FS)):
    sc, amp = evidence16(audio)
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, default=Path("demo/cantus/natural-nato-v1/manifest.json"))
    p.add_argument("--out", type=Path, default=Path("demo/cantus/poly16-v1"))
    p.add_argument("--max-clips", type=int, default=12)
    p.add_argument("--threshold", type=float, default=0.45)
    a = p.parse_args()

    max_cc, mean_cc = max_crosscorr(POLY16)
    print(f"16-ary poly64 codebook: max_crosscorr={max_cc:.3f}, mean_crosscorr={mean_cc:.3f}", flush=True)

    d = json.loads(a.manifest.read_text())
    rows = [r for r in d["heldout_test"] if r.get("kind", "connected") == "connected"][:a.max_clips]
    if not rows:
        rows = d["heldout_test"][:a.max_clips]
    a.out.mkdir(parents=True, exist_ok=True)
    stats = {(ch, snr, cfo): {"sent": 0, "accepted": 0, "correct": 0} for ch, snr, cfo in CONDS}

    for i, r in enumerate(rows):
        x = read_wav(r["path"])
        f = extract(x)
        c, k, ev = render16(x, f, budget=0.75, clip_idx=i)
        z = band(c) + band(k)
        z = z / max(float(np.max(np.abs(z))), 1e-12)
        for ch, snr, cfo in CONDS:
            seed = 81000 + i * 31 + abs(hash((ch, snr, cfo))) % 997
            rx = z if ch == "clean" else apply_iq(z, FS, ch, snr_db=snr, noise_bw_hz=BW, signal_power=1.0, seed=seed)
            if cfo:
                rx = rx * np.exp(2j * np.pi * cfo * np.arange(len(rx)) / FS)
            res = eval_det16(ev, band(rx).real, threshold=a.threshold)
            st = stats[(ch, snr, cfo)]
            st["sent"] += res["sent"]
            st["accepted"] += res["accepted"]
            st["correct"] += res["correct"]

    out_rows = []
    print(f"\n=== 16-ary poly64 (4 bits/event, threshold={a.threshold}) on {len(rows)} clips ===")
    for ch, snr, cfo in CONDS:
        st = stats[(ch, snr, cfo)]
        prec = st["correct"] / st["accepted"] if st["accepted"] else 0.0
        rec = st["correct"] / st["sent"] if st["sent"] else 0.0
        lbl = f"{ch}:{snr}" if snr is not None else ch
        if cfo:
            lbl += f"+cfo{cfo:.0f}"
        print(f"  {lbl:14s}: {st['correct']:3d}/{st['sent']:3d} (acc={st['accepted']:3d}, prec={prec:.2f}, rec={rec:.2f})")
        out_rows.append(dict(channel=ch, snr=snr, cfo_hz=cfo, **st, precision=prec, recall=rec))

    (a.out / "summary.json").write_text(json.dumps({
        "n_clips": len(rows),
        "bits_per_event": 4,
        "alphabet_size": 16,
        "threshold": a.threshold,
        "max_crosscorr": max_cc,
        "mean_crosscorr": mean_cc,
        "conditions": out_rows,
    }, indent=2))


if __name__ == "__main__":
    main()
