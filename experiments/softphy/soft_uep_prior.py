"""Soft-PHY #1 (empirical speech prior) + #2 (MSB/LSB UEP at equal energy).

Zero retraining, exact same total transmit energy per FSQ dimension:
- baseline : uniform prior P(k)=1/8, equal bit power [1.0, 1.0, 1.0]
- prior    : empirical marginal prior P(k) from natural-nato-v1 train clips
- uep      : MSB-heavy bit power [1.65, 1.0, 0.35] (sum = 3.0, identical energy!)
- prior_uep: both combined!
"""
import json
import random
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts", ROOT / "experiments/softphy"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import codec_harness as CH
import soft_fsq_demo as sf


def estimate_prior(model, cfg, dev, rows) -> np.ndarray:
    counts = np.ones((3, 8), dtype=np.float64)  # Laplace smoothing
    for r in rows:
        idx = CH.ccodec_encode_wav(model, cfg, dev, Path(r["path"]))
        for d in range(3):
            counts[d] += np.bincount(idx[:, d], minlength=8)
    return (counts / counts.sum(axis=1, keepdims=True)).astype(np.float32)


def transmit_uep(idx: np.ndarray, ebn0_db: float, power_w: np.ndarray, rng: np.random.Generator):
    bits = sf.GRAY_BITS[idx]  # (L, 3, 3)
    amp = np.sqrt(power_w)[None, None, :]  # sum(power_w) == 3.0 -> identical total energy!
    sym = amp * (1.0 - 2.0 * bits)
    ebn0 = 10.0 ** (ebn0_db / 10.0)
    sigma = float(np.sqrt(1.0 / (2.0 * ebn0)))
    y = sym + rng.normal(0.0, sigma, size=sym.shape).astype(np.float32)
    llr = (2.0 * amp * y) / (sigma ** 2)
    return llr


def decode_soft_prior(llr: np.ndarray, fsq_vals: np.ndarray, prior: np.ndarray | None) -> np.ndarray:
    p1 = 1.0 / (1.0 + np.exp(np.clip(llr, -30.0, 30.0)))
    p0 = 1.0 - p1
    gb = sf.GRAY_BITS[None, None, :, :]
    p_level = np.prod(np.where(gb > 0.5, p1[:, :, None, :], p0[:, :, None, :]), axis=-1)  # (L, 3, 8)
    if prior is not None:
        p_level = p_level * prior[None, :, :]
    p_level = p_level / np.maximum(p_level.sum(axis=-1, keepdims=True), 1e-12)
    return (p_level * fsq_vals[None, None, :]).sum(axis=-1).astype(np.float32)


def main():
    model, cfg, dev = CH.ccodec_load("demo/ccodec/runs/r3-225/best.pt")
    fsq_vals = model.fsq.from_indices(torch.arange(8, device=dev).view(8, 1).expand(8, 3))[:, 0].cpu().numpy()

    d = json.loads(Path("demo/cantus/natural-nato-v1/manifest.json").read_text())
    train_rows = [r for r in d["source_plan"] if r.get("split") == "train" and r.get("kind") == "isolated"][:60]
    test_rows = [r for r in d["heldout_test"] if r.get("kind", "connected") == "connected"][:12]

    prior = estimate_prior(model, cfg, dev, train_rows)
    print("Empirical FSQ marginal prior P(k) (rounded):")
    for dim in range(3):
        print(f"  dim {dim}: {np.round(prior[dim], 3).tolist()}")

    encoded = [CH.ccodec_encode_wav(model, cfg, dev, Path(r["path"])) for r in test_rows]
    w_eq = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    w_uep = np.array([1.65, 1.00, 0.35], dtype=np.float32)  # exact same sum = 3.0!

    print("\n=== Objective Latent MSE (lower is better, 12 held-out callsigns, exact equal energy) ===")
    print("  Eb/N0  | baseline |  +prior  |   +UEP   | prior+UEP | total gain")
    for snr in (3.0, 0.0, -2.0, -4.0, -6.0):
        res = {"base": [], "prior": [], "uep": [], "both": []}
        for ci, idx in enumerate(encoded):
            qt = fsq_vals[idx]
            llr_eq = transmit_uep(idx, snr, w_eq, np.random.default_rng(3000 + ci * 17 + int(snr * 10)))
            llr_uep = transmit_uep(idx, snr, w_uep, np.random.default_rng(3000 + ci * 17 + int(snr * 10)))
            res["base"].append(float(np.mean((decode_soft_prior(llr_eq, fsq_vals, None) - qt) ** 2)))
            res["prior"].append(float(np.mean((decode_soft_prior(llr_eq, fsq_vals, prior) - qt) ** 2)))
            res["uep"].append(float(np.mean((decode_soft_prior(llr_uep, fsq_vals, None) - qt) ** 2)))
            res["both"].append(float(np.mean((decode_soft_prior(llr_uep, fsq_vals, prior) - qt) ** 2)))
        b, pr, u, bo = (float(np.mean(res[k])) for k in ("base", "prior", "uep", "both"))
        print(f"  {snr:+4.1f}dB |  {b:.4f}  |  {pr:.4f}  |  {u:.4f}  |  {bo:.4f}   |  -{100*(b-bo)/b:4.1f}%")


if __name__ == "__main__":
    main()
