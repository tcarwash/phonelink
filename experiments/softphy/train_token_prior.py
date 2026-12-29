"""Train the strictly leave-one-out bidirectional TokenPriorNet on r3-225 FSQ tokens.

Encodes all 28,539 utterances of demo/ccodec/train-clean-100.npz (and dev-clean.npz)
through the frozen r3-225 encoder once (~15 s on RX 6700 XT), then trains
TokenPriorNet with soft-channel & erasure augmentation so it outputs well-calibrated
512-way extrinsic probabilities even when neighbor frames are noisy or erased.

Reports clean & noisy held-out cross-entropy in bits/frame (vs 9.0 raw bits/frame).
Saves checkpoint to demo/ccodec/runs/r3-225-prior/best.pt.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "experiments/softphy"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from phonelink.ccodec.model import CCodec, Config  # noqa: E402
from turbo_jscd import GRAY_BITS, TokenPriorNet  # noqa: E402


def load_ccodec(ckpt: Path, dev: torch.device) -> tuple[CCodec, Config]:
    d = torch.load(ckpt, map_location="cpu", weights_only=False)
    cd = dict(d.get("config") or d["cfg"])
    cd["levels"] = tuple(cd["levels"])
    cfg = Config(**cd)
    m = CCodec(cfg)
    m.load_state_dict(d.get("model") or d["state"])
    return m.to(dev).eval(), cfg


def encode_shard_tokens(npz_path: Path, model: CCodec, cfg: Config, dev: torch.device, cache_path: Path):
    """Encode every utterance in npz_path -> flat int16 (N_latents, 3) + offsets."""
    if cache_path.exists():
        d = np.load(cache_path)
        return d["tokens"], d["offsets"]
    data = np.load(npz_path)
    feats = data["feats"]
    offs = data["offsets"]
    n_utts = len(offs) - 1
    tok_chunks = []
    out_offs = [0]
    stride = cfg.stride

    # Fixed bucket sizes avoid ROCm/MIOpen recompiling GRU plans per unique length!
    buckets = (400, 800, 1200, 1600, 2400, 3600)
    lengths = np.diff(offs)
    by_bucket: dict[int, list[int]] = {b: [] for b in buckets}
    for u in range(n_utts):
        T = (int(lengths[u]) // stride) * stride
        b = next((bk for bk in buckets if T <= bk), ((T + 199) // 200) * 200)
        by_bucket.setdefault(b, []).append(u)

    results = [None] * n_utts
    t0 = time.time()
    bs = 64
    with torch.inference_mode():
        for b_len in sorted(by_bucket):
            uids_b = by_bucket[b_len]
            for i in range(0, len(uids_b), bs):
                batch_ids = uids_b[i:i + bs]
                buf = np.zeros((len(batch_ids), b_len, feats.shape[1]), dtype=np.float32)
                lens = []
                for bi, u in enumerate(batch_ids):
                    T = (int(lengths[u]) // stride) * stride
                    lens.append(T)
                    if T > 0:
                        s = int(offs[u])
                        buf[bi, :T] = feats[s:s + T]
                idx = model.encode_indices(torch.from_numpy(buf).to(dev)).cpu().numpy()
                for bi, (u, T) in enumerate(zip(batch_ids, lens)):
                    results[u] = idx[bi, :T // stride].astype(np.int16)

    for u in range(n_utts):
        tok_chunks.append(results[u])
        out_offs.append(out_offs[-1] + len(results[u]))
    tokens = np.concatenate(tok_chunks, axis=0)
    out_offs_arr = np.asarray(out_offs, dtype=np.int64)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, tokens=tokens, offsets=out_offs_arr)
    print(f"Encoded {npz_path.name}: {n_utts} utts, {len(tokens)} latents in {time.time()-t0:.1f}s", flush=True)
    return tokens, out_offs_arr


class TokenShard:
    def __init__(self, tokens: np.ndarray, offsets: np.ndarray, seq: int, seed: int):
        self.tokens = torch.from_numpy(tokens.astype(np.int64))
        lens = np.diff(offsets)
        keep = lens >= seq
        self.starts = offsets[:-1][keep]
        self.lens = lens[keep]
        self.seq = seq
        self.p = self.lens / self.lens.sum()
        self.rng = np.random.default_rng(seed)

    def batch(self, n: int, dev: torch.device) -> torch.Tensor:
        u = self.rng.choice(len(self.starts), size=n, p=self.p)
        s = self.starts[u] + (self.rng.random(n) * (self.lens[u] - self.seq + 1)).astype(np.int64)
        idx = torch.from_numpy(s)[:, None] + torch.arange(self.seq)[None, :]
        return self.tokens[idx].to(dev)  # (B, L, 3)


def tokens_to_noisy_probs(
    tok: torch.Tensor,
    gray_bits: torch.Tensor,
    *,
    noisy: bool = True,
) -> torch.Tensor:
    """(B, L, 3) integer levels 0..7 -> (B, L, 24) soft level probabilities.

    Augments with a realistic mix of:
    - clean one-hot frames (locked CRC codewords)
    - soft Gray-BPSK noisy frames (Eb/N0 in [-6, +6] dB, simulating post-LDPC failed CWs)
    - stride-pattern partial survival (some codewords clean, others noisy or erased!)
    """
    B, L, _ = tok.shape
    dev = tok.device
    one_hot = F.one_hot(tok, num_classes=8).float()  # (B, L, 3, 8)
    if not noisy:
        return one_hot.reshape(B, L, 24)

    bits = gray_bits[tok]  # (B, L, 3, 3)
    sym = 1.0 - 2.0 * bits

    # Per-sequence random SNR for failed frames
    ebn0_db = torch.empty((B, 1, 1, 1), device=dev).uniform_(-5.5, 5.0)
    sigma = torch.sqrt(1.0 / (2.0 * (10.0 ** (ebn0_db / 10.0))))
    y = sym + sigma * torch.randn_like(sym)
    llr = ((2.0 * y) / (sigma * sigma)).clamp(-16.0, 16.0)
    p1 = torch.sigmoid(-llr)
    p0 = 1.0 - p1
    gb = gray_bits.view(1, 1, 1, 8, 3)
    p_soft = torch.where(gb > 0.5, p1.unsqueeze(-2), p0.unsqueeze(-2)).prod(dim=-1)
    p_soft = p_soft / p_soft.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    # Mix per-frame regimes inside each sequence to match Turbo-LDPC rounds:
    # Some frames come from CRC-locked codewords (exact one-hot), others from
    # failed codewords (soft posteriors), and occasionally full erasure (uniform 1/8).
    r = torch.rand((B, L, 1, 1), device=dev)
    clean_frac = torch.empty((B, 1, 1, 1), device=dev).uniform_(0.0, 0.85)
    erase_frac = torch.empty((B, 1, 1, 1), device=dev).uniform_(0.0, 0.25)

    # 15% of sequences completely clean (for clean calibration)
    all_clean = (torch.rand((B, 1, 1, 1), device=dev) < 0.15)
    out = torch.where(r < clean_frac, one_hot, p_soft)
    out = torch.where(r > (1.0 - erase_frac), torch.full_like(out, 1.0 / 8.0), out)
    out = torch.where(all_clean, one_hot, out)
    return out.reshape(B, L, 24)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=Path("demo/ccodec/runs/r3-225/best.pt"))
    ap.add_argument("--train-npz", type=Path, default=Path("demo/ccodec/train-clean-100.npz"))
    ap.add_argument("--valid-npz", type=Path, default=Path("demo/ccodec/dev-clean.npz"))
    ap.add_argument("--out", type=Path, default=Path("demo/ccodec/runs/r3-225-prior"))
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--seq", type=int, default=120, help="Latent frames per crop (120 = 4.8 s @ 25 Hz)")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {dev} ({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'})", flush=True)

    ccodec, cfg = load_ccodec(args.ckpt, dev)
    args.out.mkdir(parents=True, exist_ok=True)
    tr_tok, tr_off = encode_shard_tokens(args.train_npz, ccodec, cfg, dev, args.out / "train_tokens.npz")
    va_tok, va_off = encode_shard_tokens(args.valid_npz, ccodec, cfg, dev, args.out / "valid_tokens.npz")
    del ccodec
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    train_s = TokenShard(tr_tok, tr_off, args.seq, args.seed)
    valid_s = TokenShard(va_tok, va_off, args.seq, 999)
    gray_bits = torch.from_numpy(GRAY_BITS.astype(np.float32)).to(dev)

    # Fixed validation batches
    v_batches = [valid_s.batch(args.batch, dev) for _ in range(12)]

    net = TokenPriorNet(hidden=args.hidden, layers=args.layers).to(dev)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"TokenPriorNet: hidden={args.hidden}, layers={args.layers}, params={n_params:,}", flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.08)

    def eval_bits(noisy: bool) -> float:
        net.eval()
        tot, n = 0.0, 0
        with torch.inference_mode():
            torch.manual_seed(12345)
            for vb in v_batches:
                pin = tokens_to_noisy_probs(vb, gray_bits, noisy=noisy)
                logits = net(pin)
                target = (vb[..., 0] << 6) | (vb[..., 1] << 3) | vb[..., 2]
                ce = F.cross_entropy(logits.reshape(-1, 512), target.reshape(-1), reduction="mean")
                tot += float(ce) / math.log(2.0)
                n += 1
        return tot / n

    best_noisy = float("inf")
    t0 = time.time()
    log = []
    for step in range(1, args.steps + 1):
        net.train()
        tb = train_s.batch(args.batch, dev)
        pin = tokens_to_noisy_probs(tb, gray_bits, noisy=True)
        logits = net(pin)
        target = (tb[..., 0] << 6) | (tb[..., 1] << 3) | tb[..., 2]
        loss = F.cross_entropy(logits.reshape(-1, 512), target.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        sched.step()

        if step % 500 == 0 or step == args.steps:
            b_clean = eval_bits(noisy=False)
            b_noisy = eval_bits(noisy=True)
            row = {
                "step": step,
                "train_bits": round(float(loss.detach()) / math.log(2.0), 3),
                "valid_clean_bits": round(b_clean, 3),
                "valid_noisy_bits": round(b_noisy, 3),
                "sec": round(time.time() - t0, 1),
            }
            log.append(row)
            print(json.dumps(row), flush=True)
            if b_noisy < best_noisy:
                best_noisy = b_noisy
                torch.save({
                    "hidden": args.hidden,
                    "layers": args.layers,
                    "state": {k: v.cpu() for k, v in net.state_dict().items()},
                    "valid_clean_bits": b_clean,
                    "valid_noisy_bits": b_noisy,
                    "source_ckpt": str(args.ckpt),
                }, args.out / "best.pt")
            (args.out / "log.json").write_text(json.dumps(log, indent=1))

    print(f"Done in {time.time()-t0:.1f}s | best valid_noisy={best_noisy:.3f} bits/frame (raw=9.000)", flush=True)


if __name__ == "__main__":
    main()
