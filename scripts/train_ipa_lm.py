"""Train a tiny causal GRU phoneme LM (~60K params) over KittenTTS IPA IDs.

Reusable for:
  1. Context-coded Voice-Actor wire compression (~2.2-2.5 b/sym vs 3.655 b/sym bigram)
  2. TX CTC prefix beam search (reducing Direct-IPA PER with zero encoder retraining)

Zero downloads, zero text dictionary lock-in (works on any phonetic callsign/name).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent


class TinyIPALM(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 48, hidden: int = 96, layers: int = 2):
        super().__init__()
        self.vocab_size = vocab_size
        self.bos = vocab_size
        self.emb = nn.Embedding(vocab_size + 1, emb_dim)
        self.gru = nn.GRU(emb_dim, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Linear(hidden, vocab_size)

    def forward(self, x: torch.Tensor, h: torch.Tensor | None = None):
        e = self.emb(x)
        out, h_new = self.gru(e, h)
        return self.head(out), h_new


def load_seqs(npz_path: Path, sym_to_idx: dict[int, int] | None = None):
    d = np.load(npz_path)
    ipa = d["ipa"]
    offs = d["offsets"]
    if sym_to_idx is None:
        uniq = sorted(set(ipa.tolist()))
        sym_to_idx = {int(s): i for i, s in enumerate(uniq)}
        vocab = [int(s) for s in uniq]
    else:
        vocab = [k for k, _ in sorted(sym_to_idx.items(), key=lambda kv: kv[1])]
    seqs = []
    for i in range(len(offs) - 1):
        s = [sym_to_idx[int(x)] for x in ipa[offs[i]:offs[i + 1]].tolist() if int(x) in sym_to_idx]
        if len(s) >= 2:
            seqs.append(np.asarray(s, dtype=np.int64))
    return seqs, vocab, sym_to_idx


def collate_lm(seqs: list[np.ndarray], bos: int, dev: torch.device):
    max_l = max(len(s) for s in seqs)
    B = len(seqs)
    x = np.full((B, max_l), bos, dtype=np.int64)
    y = np.full((B, max_l), -100, dtype=np.int64)
    for b, s in enumerate(seqs):
        n = len(s)
        x[b, 1:n] = s[:n - 1]
        y[b, :n] = s
    return torch.from_numpy(x).to(dev), torch.from_numpy(y).to(dev)


def eval_bpt(model: TinyIPALM, seqs: list[np.ndarray], dev: torch.device, max_utts: int = 400) -> float:
    model.eval()
    sub = seqs[:max_utts]
    tot_nll = 0.0
    tot_tok = 0
    with torch.inference_mode():
        for i in range(0, len(sub), 64):
            x, y = collate_lm(sub[i:i + 64], model.bos, dev)
            logits, _ = model(x)
            nll = F.cross_entropy(logits.view(-1, model.vocab_size), y.view(-1), ignore_index=-100, reduction="sum")
            tot_nll += float(nll)
            tot_tok += int((y != -100).sum())
    return (tot_nll / max(tot_tok, 1)) / math.log(2.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-ipa", type=Path, default=ROOT / "demo/ccodec/train-clean-100-ipa.npz")
    ap.add_argument("--valid-ipa", type=Path, default=ROOT / "demo/ccodec/dev-clean-ipa.npz")
    ap.add_argument("--out", type=Path, default=ROOT / "demo/ccodec/runs/ipa-lm-tiny")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    train_seqs, vocab, s2i = load_seqs(args.train_ipa)
    valid_seqs, _, _ = load_seqs(args.valid_ipa, sym_to_idx=s2i)
    model = TinyIPALM(vocab_size=len(vocab)).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"TinyIPALM: {n_params:,} params | vocab={len(vocab)} | {len(train_seqs)} train / {len(valid_seqs)} valid | dev={dev}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)

    best_bpt = 999.0
    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        model.train()
        batch = random.sample(train_seqs, args.batch)
        x, y = collate_lm(batch, model.bos, dev)
        opt.zero_grad(set_to_none=True)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.view(-1, model.vocab_size), y.view(-1), ignore_index=-100)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step % 400 == 0 or step == args.steps:
            bpt = eval_bpt(model, valid_seqs, dev)
            mins = (time.perf_counter() - t0) / 60.0
            print(json.dumps({"step": step, "train_bpt": round(float(loss) / math.log(2.0), 3), "valid_bpt": round(bpt, 3), "min": round(mins, 2)}), flush=True)
            if bpt < best_bpt:
                best_bpt = bpt
                torch.save({
                    "state": model.state_dict(),
                    "vocab": vocab,
                    "cfg": {"vocab_size": len(vocab), "emb_dim": 48, "hidden": 96, "layers": 2},
                    "best_bpt": best_bpt,
                    "step": step,
                }, args.out / "best.pt")

    print(f"Done! best valid cross-entropy = {best_bpt:.3f} b/sym -> {args.out / 'best.pt'}", flush=True)


if __name__ == "__main__":
    main()
