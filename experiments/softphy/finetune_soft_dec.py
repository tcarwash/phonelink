"""Fine-tune ccodec-225's BiGRU decoder directly on soft Gray-coded FSQ inputs.

Freezes encoder + FSQ (100% backward compatible with existing r3-225 bitstreams).
Replaces the binary `erased` channel input with continuous normalized posterior
variance (0.0 = exact/certain, 1.0 = completely uncertain), trained on mixed
clean + BPSK-AWGN Eb/N0 in [-4, +6] dB.

Saves checkpoint to demo/ccodec/runs/r3-225-soft/best.pt and reports held-out
feature MSE vs. the frozen r3-225 baseline.
"""
import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts", ROOT / "experiments/softphy"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import codec_harness as CH
import soft_fsq_demo as sf
from phonelink.ccodec import features as CF


def soft_expect_and_var(llr: np.ndarray, fsq_vals: np.ndarray):
    """Return (E[q|y], mean_norm_var) where norm_var in [0, 1]."""
    p1 = 1.0 / (1.0 + np.exp(np.clip(llr, -30.0, 30.0)))
    p0 = 1.0 - p1
    gb = sf.GRAY_BITS[None, None, :, :]
    p_level = np.prod(np.where(gb > 0.5, p1[:, :, None, :], p0[:, :, None, :]), axis=-1)
    p_level = p_level / np.maximum(p_level.sum(axis=-1, keepdims=True), 1e-12)
    mean_q = (p_level * fsq_vals[None, None, :]).sum(axis=-1)
    var_q = (p_level * (fsq_vals[None, None, :] - mean_q[:, :, None]) ** 2).sum(axis=-1)
    # Normalize mean variance across the 3 dims by max uniform variance (~0.328 for [-1..0.75])
    norm_var = np.clip(var_q.mean(axis=-1) / 0.33, 0.0, 1.0)
    return mean_q.astype(np.float32), norm_var.astype(np.float32)


def extract_feat(wav_path: Path, stride: int) -> np.ndarray:
    f = CF.extract(wav_path)
    T = (len(f) // stride) * stride
    return f[:T].astype(np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="demo/ccodec/runs/r3-225/best.pt")
    p.add_argument("--manifest", type=Path, default=Path("demo/cantus/natural-nato-v1/manifest.json"))
    p.add_argument("--out", type=Path, default=Path("demo/ccodec/runs/r3-225-soft"))
    p.add_argument("--epochs", type=int, default=18)
    a = p.parse_args()

    torch.manual_seed(42)
    rng = random.Random(42)
    base_model, cfg, dev = CH.ccodec_load(a.ckpt)
    fsq_vals = base_model.fsq.from_indices(torch.arange(8, device=dev).view(8, 1).expand(8, 3))[:, 0].cpu().numpy()

    d = json.loads(a.manifest.read_text())
    tr_rows = [r for r in d["source_plan"] if r.get("split") == "train" and r.get("kind") == "isolated"]
    va_rows = [r for r in d["heldout_test"] if r.get("kind", "connected") == "connected"][:12]
    print(f"Preparing {len(tr_rows)} train / {len(va_rows)} held-out clips...", flush=True)

    def prep(rows):
        out = []
        for r in rows:
            wp = Path(r["path"])
            feat = extract_feat(wp, cfg.stride)
            with torch.inference_mode():
                x = torch.from_numpy(feat).unsqueeze(0).to(dev)
                idx = base_model.fsq.indices(base_model.enc(x)).squeeze(0).cpu().numpy()
            out.append((feat, idx))
        return out

    tr_data = prep(tr_rows)
    va_data = prep(va_rows)

    soft_model = copy.deepcopy(base_model).to(dev)
    for param in soft_model.enc.parameters():
        param.requires_grad = False
    for param in soft_model.fsq.parameters():
        param.requires_grad = False
    opt = torch.optim.AdamW(soft_model.dec.parameters(), lr=8e-4, weight_decay=1e-4)

    def eval_mse(m, snr_db):
        m.eval()
        mses = []
        with torch.inference_mode():
            for ci, (feat, idx) in enumerate(va_data):
                if snr_db is None:
                    q_in = fsq_vals[idx]
                    v_in = np.zeros(len(idx), dtype=np.float32)
                else:
                    nrng = np.random.default_rng(5500 + ci * 29 + int(snr_db * 10))
                    _, _, llr = sf.transmit_gray_bpsk(idx, snr_db, nrng)
                    q_in, v_in = soft_expect_and_var(llr, fsq_vals)
                q_t = torch.from_numpy(q_in).unsqueeze(0).to(dev)
                v_t = torch.from_numpy(v_in).unsqueeze(0).to(dev)
                pred = m.dec(q_t, v_t).squeeze(0).cpu().numpy()
                mses.append(float(np.mean((pred - feat) ** 2)))
        return float(np.mean(mses))

    print("\n=== Baseline (frozen r3-225) held-out feature MSE ===", flush=True)
    snrs = (None, 3.0, 0.0, -2.0, -4.0)
    base_mses = {s: eval_mse(base_model, s) for s in snrs}
    for s in snrs:
        lbl = "clean" if s is None else f"{s:+.1f}dB"
        print(f"  {lbl:6s}: {base_mses[s]:.4f}", flush=True)

    t0 = time.perf_counter()
    for ep in range(1, a.epochs + 1):
        soft_model.train()
        order = list(range(len(tr_data)))
        rng.shuffle(order)
        tot = 0.0
        for i in order:
            feat, idx = tr_data[i]
            if rng.random() < 0.15:
                q_in = fsq_vals[idx]
                v_in = np.zeros(len(idx), dtype=np.float32)
            else:
                snr_db = rng.uniform(-4.0, 6.0)
                nrng = np.random.default_rng(rng.randrange(2 ** 30))
                _, _, llr = sf.transmit_gray_bpsk(idx, snr_db, nrng)
                q_in, v_in = soft_expect_and_var(llr, fsq_vals)
            q_t = torch.from_numpy(q_in).unsqueeze(0).to(dev)
            v_t = torch.from_numpy(v_in).unsqueeze(0).to(dev)
            target = torch.from_numpy(feat).unsqueeze(0).to(dev)
            pred = soft_model.dec(q_t, v_t)
            loss = F.mse_loss(pred, target)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(soft_model.dec.parameters(), 2.0)
            opt.step()
            tot += float(loss.detach())
        if ep in (1, 6, 12, a.epochs):
            m0 = eval_mse(soft_model, 0.0)
            m2 = eval_mse(soft_model, -2.0)
            print(f"  ep {ep:2d}/{a.epochs} | train={tot/len(tr_data):.4f} | val@0dB={m0:.4f} | val@-2dB={m2:.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

    print("\n=== Soft-finetuned r3-225-soft vs. Frozen r3-225 (held-out feature MSE) ===", flush=True)
    for s in snrs:
        lbl = "clean" if s is None else f"{s:+.1f}dB"
        b = base_mses[s]
        ft = eval_mse(soft_model, s)
        print(f"  {lbl:6s}: frozen={b:.4f}  soft_ft={ft:.4f}  delta={100*(ft-b)/b:+.1f}%", flush=True)

    a.out.mkdir(parents=True, exist_ok=True)
    ckpt_in = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    ckpt_in["model"] = soft_model.state_dict()
    torch.save(ckpt_in, a.out / "best.pt")
    print(f"\nSaved {a.out / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
