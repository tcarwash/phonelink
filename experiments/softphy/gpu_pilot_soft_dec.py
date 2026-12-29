"""Fast ROCm GPU pilot: fine-tune r3-225's BiGRU decoder on soft FSQ inputs.

Uses pre-extracted LibriSpeech train-clean-100.npz (2,500 clips) and
dev-clean.npz (200 clips). Freezes encoder + FSQ (100% backward compatible).
Uses MSE + temporal-delta (spectral-flux) loss to avoid over-smoothing consonants.
Saves to demo/ccodec/runs/r3-225-soft-gpu/best.pt.
"""
import argparse
import copy
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from phonelink.ccodec.model import CCodec, Config


def load_ccodec(ckpt: str):
    d = torch.load(ckpt, map_location="cpu", weights_only=False)
    cd = dict(d.get("config") or d["cfg"])
    if "levels" in cd:
        cd["levels"] = tuple(cd["levels"])
    cfg = Config(**cd)
    m = CCodec(cfg)
    m.load_state_dict(d.get("model") or d["state"])
    return m, cfg

GRAY = torch.tensor([k ^ (k >> 1) for k in range(8)], dtype=torch.long)
GRAY_BITS = torch.stack([(GRAY >> b) & 1 for b in (2, 1, 0)], dim=-1).float()  # (8, 3)


def load_npz_chunks(path: Path, max_clips: int, chunk_frames: int, stride: int, seed: int):
    data = np.load(path, allow_pickle=False)
    feats = data["feats"]
    offsets = data["offsets"]
    n_utts = len(offsets) - 1
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_utts)
    T = (chunk_frames // stride) * stride
    chunks = []
    for i in order:
        s, e = int(offsets[i]), int(offsets[i + 1])
        if e - s < T:
            continue
        start = int(rng.integers(s, e - T + 1)) if e - s > T else s
        chunks.append(np.asarray(feats[start:start + T], dtype=np.float32))
        if len(chunks) >= max_clips:
            break
    return np.stack(chunks, axis=0)  # (N, T, 20)


def soft_channel_gpu(idx: torch.Tensor, ebn0_db: torch.Tensor, fsq_vals: torch.Tensor, gray_bits: torch.Tensor):
    """Batched Gray-BPSK AWGN -> (E[q|y], mean_norm_var) completely on GPU."""
    # idx: (B, L, 3) in 0..7; ebn0_db: (B, 1, 1, 1)
    bits = gray_bits[idx]  # (B, L, 3, 3)
    sym = 1.0 - 2.0 * bits
    sigma = torch.sqrt(1.0 / (2.0 * (10.0 ** (ebn0_db / 10.0))))
    y = sym + sigma * torch.randn_like(sym)
    llr = (2.0 * y) / (sigma * sigma)
    p1 = torch.sigmoid(-llr.clamp(-30.0, 30.0))
    p0 = 1.0 - p1
    gb = gray_bits.view(1, 1, 1, 8, 3)
    p_level = torch.where(gb > 0.5, p1.unsqueeze(-2), p0.unsqueeze(-2)).prod(dim=-1)  # (B, L, 3, 8)
    p_level = p_level / p_level.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    fv = fsq_vals.view(1, 1, 1, 8)
    mean_q = (p_level * fv).sum(dim=-1)  # (B, L, 3)
    var_q = (p_level * (fv - mean_q.unsqueeze(-1)) ** 2).sum(dim=-1)
    norm_var = (var_q.mean(dim=-1) / 0.33).clamp(0.0, 1.0)  # (B, L)
    return mean_q, norm_var


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="demo/ccodec/runs/r3-225/best.pt")
    p.add_argument("--out", type=Path, default=Path("demo/ccodec/runs/r3-225-soft-gpu"))
    p.add_argument("--train-clips", type=int, default=2500)
    p.add_argument("--dev-clips", type=int, default=200)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=32)
    a = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {dev}", flush=True)
    torch.manual_seed(42)
    np.random.seed(42)

    base_m, cfg = load_ccodec(a.ckpt)
    base_m = base_m.to(dev).eval()
    gray_bits = GRAY_BITS.to(dev)
    fsq_vals = base_m.fsq.from_indices(torch.arange(8, device=dev).view(8, 1).expand(8, 3))[:, 0]

    chunk_frames = 200  # 2.0 s @ 100 Hz
    print("Loading LibriSpeech cached features...", flush=True)
    tr_x = torch.from_numpy(load_npz_chunks(Path("demo/ccodec/train-clean-100.npz"), a.train_clips, chunk_frames, cfg.stride, 42))
    va_x = torch.from_numpy(load_npz_chunks(Path("demo/ccodec/dev-clean.npz"), a.dev_clips, chunk_frames, cfg.stride, 43))
    print(f"Chunks: train={tuple(tr_x.shape)}, dev={tuple(va_x.shape)}", flush=True)

    # Pre-encode FSQ indices on GPU once (frozen encoder + FSQ)
    def encode_all(X):
        outs = []
        with torch.inference_mode():
            for j in range(0, len(X), 64):
                xb = X[j:j + 64].to(dev)
                outs.append(base_m.fsq.indices(base_m.enc(xb)).cpu())
        return torch.cat(outs, dim=0)

    tr_idx = encode_all(tr_x)
    va_idx = encode_all(va_x)

    def eval_model(m, snr_db):
        m.eval()
        tot = 0.0
        n = 0
        with torch.inference_mode():
            torch.manual_seed(999)
            for j in range(0, len(va_x), 64):
                xb = va_x[j:j + 64].to(dev)
                ib = va_idx[j:j + 64].to(dev)
                if snr_db is None:
                    q_in = base_m.fsq.from_indices(ib)
                    v_in = torch.zeros(ib.shape[:2], device=dev)
                else:
                    s = torch.full((len(ib), 1, 1, 1), float(snr_db), device=dev)
                    q_in, v_in = soft_channel_gpu(ib, s, fsq_vals, gray_bits)
                pred = m.dec(q_in, v_in)
                tot += float(F.mse_loss(pred, xb, reduction="mean")) * len(xb)
                n += len(xb)
        return tot / n

    snrs = (None, 3.0, 0.0, -2.0, -4.0)
    base_mses = {s: eval_model(base_m, s) for s in snrs}
    print("\n=== Baseline (frozen r3-225) dev-clean MSE ===", flush=True)
    for s in snrs:
        print(f"  {'clean' if s is None else f'{s:+.1f}dB':6s}: {base_mses[s]:.4f}", flush=True)

    soft_m = copy.deepcopy(base_m).to(dev)
    for param in soft_m.enc.parameters():
        param.requires_grad = False
    for param in soft_m.fsq.parameters():
        param.requires_grad = False
    opt = torch.optim.AdamW(soft_m.dec.parameters(), lr=1e-3, weight_decay=1e-4)

    t0 = time.perf_counter()
    for ep in range(1, a.epochs + 1):
        soft_m.train()
        perm = torch.randperm(len(tr_x))
        tot_loss = 0.0
        nb = 0
        for j in range(0, len(tr_x), a.batch):
            sel = perm[j:j + a.batch]
            xb = tr_x[sel].to(dev)
            ib = tr_idx[sel].to(dev)
            snr_b = torch.empty((len(ib), 1, 1, 1), device=dev).uniform_(-4.0, 6.0)
            q_in, v_in = soft_channel_gpu(ib, snr_b, fsq_vals, gray_bits)
            clean_mask = (torch.rand(len(ib), device=dev) < 0.15)
            if clean_mask.any():
                q_in[clean_mask] = base_m.fsq.from_indices(ib[clean_mask])
                v_in[clean_mask] = 0.0
            pred = soft_m.dec(q_in, v_in)
            mse = F.mse_loss(pred, xb)
            # Temporal delta (spectral-flux) loss to keep consonants crisp!
            d_mse = F.mse_loss(pred[:, 1:] - pred[:, :-1], xb[:, 1:] - xb[:, :-1])
            loss = mse + 0.5 * d_mse
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(soft_m.dec.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.detach())
            nb += 1
        if ep in (1, 4, 8, a.epochs):
            print(
                f"  ep {ep:2d}/{a.epochs} | loss={tot_loss/nb:.4f} | "
                f"dev@0dB={eval_model(soft_m, 0.0):.4f} | dev@-2dB={eval_model(soft_m, -2.0):.4f} | "
                f"{time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    print("\n=== GPU Soft-Finetuned r3-225-soft-gpu vs Frozen r3-225 (dev-clean MSE) ===", flush=True)
    for s in snrs:
        lbl = "clean" if s is None else f"{s:+.1f}dB"
        b = base_mses[s]
        ft = eval_model(soft_m, s)
        print(f"  {lbl:6s}: frozen={b:.4f}  soft_gpu={ft:.4f}  delta={100*(ft-b)/b:+.1f}%", flush=True)

    a.out.mkdir(parents=True, exist_ok=True)
    ckpt_in = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    sk = "model" if "model" in ckpt_in else "state"
    ckpt_in[sk] = {k: v.cpu() for k, v in soft_m.state_dict().items()}
    torch.save(ckpt_in, a.out / "best.pt")
    print(f"\nSaved {a.out / 'best.pt'} in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
