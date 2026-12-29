"""Reusable RF/DSP stress test comparing linear chirps vs polyphase landmarks.

Evaluates PAPR, OBW99, carrier RMS loss vs f12_eq, and matched-filter cue
recovery across clean, AWGN, tonal QRM, HF multipath (mpp, nvis-d via RFSim),
and carrier frequency offset (CFO).
"""
import argparse
import json
from pathlib import Path
import numpy as np
from ab import FS, BW, band, build, extract, read_wav
from chirp_event import components as chirp_components
from landmark_tx import components_poly, eval_detector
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


def papr_db(z: np.ndarray) -> float:
    p = np.abs(z) ** 2
    return float(10.0 * np.log10(np.max(p) / (np.mean(p) + 1e-12)))


def apply_cfo(z: np.ndarray, cfo_hz: float) -> np.ndarray:
    if not cfo_hz:
        return z
    t = np.arange(len(z)) / FS
    return z * np.exp(2j * np.pi * cfo_hz * t)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, default=Path("demo/cantus/natural-nato-v1/manifest.json"))
    p.add_argument("--out", type=Path, default=Path("demo/cantus/landmark-v1"))
    p.add_argument("--max-clips", type=int, default=16)
    p.add_argument("--threshold", type=float, default=0.42)
    a = p.parse_args()

    d = json.loads(a.manifest.read_text())
    rows = [r for r in d["heldout_test"] if r.get("kind", "connected") == "connected"][:a.max_clips]
    if not rows:
        rows = d["heldout_test"][:a.max_clips]
    print(f"Evaluating {len(rows)} held-out clips across {len(CONDS)} conditions...", flush=True)

    a.out.mkdir(parents=True, exist_ok=True)
    variants = [
        ("f12_chirp75", "chirp", 0.75),
        ("f12_poly75", "poly", 0.75),
        ("f12_poly64", "poly64", 0.75),
    ]
    rf_stats = {name: {"papr_db": [], "carrier_loss_db": [], "coded_frac": []} for name, _, _ in variants}
    base_papr = []
    det_stats = {(name, ch, snr, cfo): {"sent": 0, "accepted": 0, "correct": 0}
                 for name, _, _ in variants for ch, snr, cfo in CONDS}

    for i, r in enumerate(rows):
        x = read_wav(r["path"])
        f = extract(x)
        base_raw, _ = build(x, "f12_eq", f)
        base_iq = band(base_raw)
        base_iq = base_iq / max(float(np.max(np.abs(base_iq))), 1e-12)
        base_rms = float(np.sqrt(np.mean(np.abs(base_iq) ** 2)))
        base_papr.append(papr_db(base_iq))

        for name, kind, budget in variants:
            if kind == "chirp":
                c, k, ev = chirp_components(x, f, budget)
            elif kind == "poly64":
                c, k, ev = components_poly(x, f, budget, full64=True)
            else:
                c, k, ev = components_poly(x, f, budget)
            cb, kb = band(c), band(k)
            z = cb + kb
            scale = max(float(np.max(np.abs(z))), 1e-12)
            z = z / scale
            cb_rms = float(np.sqrt(np.mean(np.abs(cb / scale) ** 2)))
            kb_pow = float(np.mean(np.abs(kb / scale) ** 2))
            z_pow = float(np.mean(np.abs(z) ** 2))
            rf_stats[name]["papr_db"].append(papr_db(z))
            rf_stats[name]["carrier_loss_db"].append(float(20.0 * np.log10(base_rms / max(cb_rms, 1e-12))))
            rf_stats[name]["coded_frac"].append(kb_pow / max(z_pow, 1e-12))

            for ch, snr, cfo in CONDS:
                seed = 70000 + i * 31 + abs(hash((ch, snr, cfo))) % 997
                if ch == "clean":
                    rx = z
                else:
                    rx = apply_iq(z, FS, ch, snr_db=snr, noise_bw_hz=BW, signal_power=1.0, seed=seed)
                rx = apply_cfo(rx, cfo)
                audio = band(rx).real
                res = eval_detector(ev, audio, kind=kind, threshold=a.threshold)
                st = det_stats[(name, ch, snr, cfo)]
                st["sent"] += res["sent"]
                st["accepted"] += res["accepted"]
                st["correct"] += res["correct"]

    summary = {
        "n_clips": len(rows),
        "threshold": a.threshold,
        "base_f12_eq_median_papr_db": float(np.median(base_papr)),
        "variants": {},
    }
    for name, _, _ in variants:
        s = rf_stats[name]
        cond_rows = []
        for ch, snr, cfo in CONDS:
            st = det_stats[(name, ch, snr, cfo)]
            prec = st["correct"] / st["accepted"] if st["accepted"] else 0.0
            rec = st["correct"] / st["sent"] if st["sent"] else 0.0
            cond_rows.append(dict(channel=ch, snr=snr, cfo_hz=cfo, **st, precision=prec, recall=rec))
        summary["variants"][name] = {
            "median_papr_db": float(np.median(s["papr_db"])),
            "median_carrier_loss_db": float(np.median(s["carrier_loss_db"])),
            "median_coded_frac": float(np.median(s["coded_frac"])),
            "conditions": cond_rows,
        }

    (a.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nBase f12_eq median PAPR: {summary['base_f12_eq_median_papr_db']:.2f} dB")
    for name, v in summary["variants"].items():
        print(f"\n=== {name} | PAPR={v['median_papr_db']:.2f} dB | carrier_loss={v['median_carrier_loss_db']:.2f} dB | coded_frac={v['median_coded_frac']:.1%} ===")
        for c in v["conditions"]:
            lbl = f"{c['channel']}:{c['snr']}" if c["snr"] is not None else c["channel"]
            if c["cfo_hz"]:
                lbl += f"+cfo{c['cfo_hz']:.0f}"
            print(f"  {lbl:14s}: {c['correct']:3d}/{c['sent']:3d} (acc={c['accepted']:3d}, prec={c['precision']:.2f}, rec={c['recall']:.2f})")


if __name__ == "__main__":
    main()
