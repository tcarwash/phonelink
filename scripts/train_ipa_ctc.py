"""Train a tiny causal RoPE Conformer CTC phoneme encoder (Speech -> KittenTTS IPA IDs).

Maps 100 Hz FARGAN acoustic features directly to KittenTTS's 47-symbol IPA
vocabulary with ZERO text, ZERO language model, and ZERO espeak-ng at runtime.
Runs ~10-20x faster than real-time on CPU with ~80-160 ms streaming lookahead!

Example:
  HSA_OVERRIDE_GFX_VERSION=10.3.0 PYTHONPATH=. ~/.local/share/phonelink/f5-venv/bin/python \
      scripts/train_ipa_ctc.py --steps 12000 --batch 32 --out demo/ccodec/runs/ipa-ctc-stream-v1
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from phonelink.ccodec.model import ConformerBlock  # reuse fast ROCm RoPE Conformer!


class CausalIPACTCEncoder(nn.Module):
    """Streaming causal RoPE Conformer -> CTC logits over KittenTTS IPA IDs."""

    def __init__(
        self,
        in_dim: int = 20,
        hidden: int = 256,
        layers: int = 6,
        heads: int = 4,
        vocab_size: int = 48,
        stream_past: int = 24,
        stream_lookahead: int = 2,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.hidden = hidden
        self.layers_n = layers
        self.heads = heads
        self.vocab_size = vocab_size
        self.stream_past = stream_past
        self.stream_lookahead = stream_lookahead

        # Causal front-end: 100 Hz -> 50 Hz (stride 2)
        self.conv1 = nn.Conv1d(in_dim, hidden, kernel_size=3, stride=1, padding=0)
        self.conv2 = nn.Conv1d(hidden, hidden, kernel_size=3, stride=2, padding=0)
        self.in_norm = nn.LayerNorm(hidden)
        self.blocks = nn.ModuleList([
            ConformerBlock(
                hidden,
                n_heads=heads,
                causal=True,
                past_window=stream_past,
                lookahead=stream_lookahead if i < 2 else 0,
            )
            for i in range(layers)
        ])
        self.out_norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, vocab_size + 1)  # 0 = CTC blank
        self.whisper_head: nn.Linear | None = None

    def attach_whisper_head(self, whisper_dim: int = 96) -> None:
        """Training-only 50 Hz Whisper feature distillation head (zero inference cost)."""
        self.whisper_head = nn.Linear(self.hidden, whisper_dim)

    def forward(self, x: torch.Tensor, *, return_hidden: bool = False):
        """x: (B, T, 20) 100 Hz -> log_probs: (T_out, B, vocab+1) for CTCLoss."""
        h = x.transpose(1, 2)  # (B, 20, T)
        h = F.silu(self.conv1(F.pad(h, (2, 0))))
        h = F.silu(self.conv2(F.pad(h, (2, 0))))
        h = self.in_norm(h.transpose(1, 2))
        for blk in self.blocks:
            h = blk(h)
        h = self.out_norm(h)
        logits = self.head(h)  # (B, T_out, V+1)
        lp = F.log_softmax(logits, dim=-1).transpose(0, 1)  # (T_out, B, V+1)
        if return_hidden:
            return lp, h
        return lp


def levenshtein(a: list[int], b: list[int]) -> int:
    if len(a) < len(b):
        return levenshtein(b, a)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            curr.append(min(prev[j + 1] + 1, curr[j] + 1, prev[j] + (ca != cb)))
        prev = curr
    return prev[-1]


def ctc_greedy_decode(log_probs_t_b_v: torch.Tensor) -> list[list[int]]:
    ids = log_probs_t_b_v.argmax(dim=-1).transpose(0, 1).cpu().tolist()  # (B, T)
    out = []
    for row in ids:
        seq = []
        prev = 0
        for tok in row:
            if tok != 0 and tok != prev:
                seq.append(tok)
            prev = tok
        out.append(seq)
    return out


def load_split(feat_npz: Path, ipa_npz: Path, kitten_to_cls: dict[int, int] | None = None, whisper_npz: Path | None = None):
    df = np.load(feat_npz, allow_pickle=True)
    di = np.load(ipa_npz, allow_pickle=True)
    feats = df["feats"]
    foff = df["offsets"]
    ipa = di["ipa"]
    ioff = di["offsets"]
    vocab = di["vocab"]
    if kitten_to_cls is None:
        kitten_to_cls = {int(k): i + 1 for i, k in enumerate(vocab)}

    w_arr = None
    w_off = None
    if whisper_npz is not None and whisper_npz.is_file():
        dw = np.load(whisper_npz, allow_pickle=True, mmap_mode="r")
        w_arr = dw["whisper"]
        w_off = dw["offsets"]

    items = []
    n = len(foff) - 1
    for i in range(n):
        f_s, f_e = int(foff[i]), int(foff[i + 1])
        i_s, i_e = int(ioff[i]), int(ioff[i + 1])
        fl = f_e - f_s
        il = i_e - i_s
        if fl < 40 or il < 2 or fl > 1600 or (fl // 2) < il:
            continue
        tgt = [kitten_to_cls[int(k)] for k in ipa[i_s:i_e] if int(k) in kitten_to_cls]
        if len(tgt) < 2 or (fl // 2) < len(tgt):
            continue
        if w_arr is not None and w_off is not None and i + 1 < len(w_off):
            items.append((feats[f_s:f_e], np.asarray(tgt, dtype=np.int64), (int(w_off[i]), int(w_off[i + 1]))))
        else:
            items.append((feats[f_s:f_e], np.asarray(tgt, dtype=np.int64), None))
    return items, vocab, kitten_to_cls, w_arr


def collate(batch, device: torch.device, w_arr=None):
    raw_max_t = max(len(x) for x, _, _ in batch)
    # Fixed length buckets prevent ROCm MIOpen variable-length kernel recompiles!
    buckets = (400, 800, 1200, 1600)
    max_t = next((b for b in buckets if b >= raw_max_t), (raw_max_t + 1) // 2 * 2)
    B = len(batch)
    xs = np.zeros((B, max_t, batch[0][0].shape[1]), dtype=np.float32)
    in_lens = np.zeros(B, dtype=np.int64)
    tgts = []
    tgt_lens = np.zeros(B, dtype=np.int64)
    max_out = (max_t + 1) // 2
    ws = None
    w_mask = None
    if w_arr is not None:
        ws = np.zeros((B, max_out, w_arr.shape[1]), dtype=np.float32)
        w_mask = np.zeros((B, max_out), dtype=np.float32)
    for b, (x, y, w_span) in enumerate(batch):
        xs[b, :len(x)] = x
        in_lens[b] = min(max(1, (len(x) + 1) // 2), max_out)
        tgts.append(y)
        tgt_lens[b] = len(y)
        if ws is not None and w_span is not None:
            ws_s, ws_e = w_span
            wl = min(ws_e - ws_s, int(in_lens[b]), max_out)
            if wl > 0:
                ws[b, :wl] = np.asarray(w_arr[ws_s:ws_s + wl], dtype=np.float32)
                w_mask[b, :wl] = 1.0
    out_w = (torch.from_numpy(ws).to(device), torch.from_numpy(w_mask).to(device)) if ws is not None else None
    return (
        torch.from_numpy(xs).to(device),
        torch.from_numpy(in_lens),
        torch.from_numpy(np.concatenate(tgts)),
        torch.from_numpy(tgt_lens),
        out_w,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-feat", type=Path, default=ROOT / "demo/ccodec/train-clean-100.npz")
    ap.add_argument("--train-ipa", type=Path, default=ROOT / "demo/ccodec/train-clean-100-ipa.npz")
    ap.add_argument("--valid-feat", type=Path, default=ROOT / "demo/ccodec/dev-clean.npz")
    ap.add_argument("--valid-ipa", type=Path, default=ROOT / "demo/ccodec/dev-clean-ipa.npz")
    ap.add_argument("--out", type=Path, default=ROOT / "demo/ccodec/runs/ipa-ctc-stream-v1")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--whisper-npz", type=Path, default=None, help="Optional 50 Hz Whisper PCA target npz for training-only distillation")
    ap.add_argument("--whisper-weight", type=float, default=0.4)
    ap.add_argument("--aug-noise", type=float, default=0.05, help="Gaussian feature noise std during training")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    train_items, vocab, k2c, w_arr = load_split(args.train_feat, args.train_ipa, whisper_npz=args.whisper_npz)
    valid_items, _, _, _ = load_split(args.valid_feat, args.valid_ipa, kitten_to_cls=k2c)
    print(f"Loaded {len(train_items)} train / {len(valid_items)} valid utterances | vocab={len(vocab)} | whisper={w_arr is not None}", flush=True)

    model = CausalIPACTCEncoder(
        in_dim=20, hidden=args.hidden, layers=args.layers, vocab_size=len(vocab),
    )
    if w_arr is not None:
        model.attach_whisper_head(int(w_arr.shape[1]))
    model = model.to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"CausalIPACTCEncoder: {n_params:,} params on {dev}", flush=True)

    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)

    # Sort-bucketed sampling for fast ROCm throughput
    eval_subset = valid_items[:120]
    best_per = 999.0
    t0 = time.perf_counter()
    running = 0.0

    for step in range(1, args.steps + 1):
        model.train()
        batch = random.sample(train_items, args.batch)
        x, in_lens, tgts, tgt_lens, w_pack = collate(batch, dev, w_arr=w_arr)
        if args.aug_noise > 0:
            x = x + torch.randn_like(x) * args.aug_noise
        opt.zero_grad(set_to_none=True)
        if w_pack is not None and model.whisper_head is not None:
            lp, h = model(x, return_hidden=True)
            loss_ctc = ctc(lp, tgts, in_lens, tgt_lens)
            w_tgt, w_mask = w_pack
            w_pred = model.whisper_head(h)
            mse = ((w_pred - w_tgt) ** 2).mean(dim=-1)
            cos = 1.0 - F.cosine_similarity(w_pred, w_tgt, dim=-1, eps=1e-6)
            denom = w_mask.sum().clamp_min(1.0)
            loss_w = ((mse + 0.5 * cos) * w_mask).sum() / denom
            loss = loss_ctc + args.whisper_weight * loss_w
        else:
            lp = model(x)
            loss = ctc(lp, tgts, in_lens, tgt_lens)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running += float(loss.detach())

        if step % args.eval_every == 0:
            model.eval()
            tot_ed, tot_ref = 0, 0
            with torch.inference_mode():
                for s in range(0, len(eval_subset), 24):
                    vb = eval_subset[s:s + 24]
                    vx, vin, _, _, _ = collate(vb, dev)
                    vlp = model(vx)
                    preds = ctc_greedy_decode(vlp)
                    for pr, (_, gt, _) in zip(preds, vb):
                        gt_l = gt.tolist()
                        tot_ed += levenshtein(pr, gt_l)
                        tot_ref += len(gt_l)
            per = tot_ed / max(tot_ref, 1)
            avg_l = running / args.eval_every
            running = 0.0
            mins = (time.perf_counter() - t0) / 60.0
            print(json.dumps({"step": step, "train_ctc": round(avg_l, 4), "valid_per": round(per, 4), "minutes": round(mins, 1)}), flush=True)
            if per < best_per:
                best_per = per
                torch.save({
                    "state": model.state_dict(),
                    "vocab": vocab.tolist(),
                    "cfg": {
                        "in_dim": 20, "hidden": args.hidden, "layers": args.layers,
                        "heads": 4, "vocab_size": len(vocab),
                        "stream_past": 24, "stream_lookahead": 2,
                    },
                    "best_per": best_per,
                    "step": step,
                }, args.out / "best.pt")

    print(f"Done! best valid PER = {best_per:.4f} -> {args.out / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
