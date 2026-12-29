"""Train contender C on a FARGAN feature shard (ROCm/CUDA if available).

    PYTHONPATH=. ~/.local/share/phonelink/f5-venv/bin/python scripts/ccodec_train.py \
        --train demo/ccodec/train-clean-100.npz --valid demo/ccodec/dev-clean.npz \
        --stride 4 --levels 8 8 8 8 --steps 20000 --out demo/ccodec/runs/s4-l8x4

Supports legacy (r1..r5) and v2 (SiLU + LayerNorm + dilated ResConv + 2-layer
BiGRU + mixed MDC/interleaved erasures + cross-utterance out-of-band speaker
conditioning + training-only Whisper 50 Hz ASR-feature distillation).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from phonelink.ccodec.model import (  # noqa: E402
    CCodec,
    Config,
    distortion_loss,
    random_erasures,
    random_mixed_erasures,
    whisper_distill_loss,
)


class Shard:
    def __init__(self, path: Path, seq: int, seed: int, whisper_path: Path | None = None):
        d = np.load(path)
        feats_np = d["feats"]
        self.feats = torch.from_numpy(feats_np.astype(np.float32))
        off = d["offsets"]
        lens = np.diff(off)
        keep = lens >= seq
        self.kept_utts = np.flatnonzero(keep)
        self.starts = off[:-1][keep]
        self.lens = lens[keep]
        self.seq = seq
        self.p = self.lens / self.lens.sum()
        self.rng = np.random.default_rng(seed)

        # Cross-utterance per-speaker static (mean, std) for OOB speaker conditioning (40-dim)
        speakers = [str(s) for s in d["speakers"]]
        by_spk = defaultdict(list)
        for u_i, spk in enumerate(speakers):
            by_spk[spk].append(u_i)
        spk_table = {}
        all_means, all_stds = [], []
        for spk, ulist in by_spk.items():
            # Compute per-speaker mean/std across all utterances of that speaker
            # (pure static vocal tract timbre, zero single-crop lexical leakage!)
            s_sum = np.zeros(self.feats.shape[1], dtype=np.float64)
            s_sq = np.zeros(self.feats.shape[1], dtype=np.float64)
            n_f = 0
            for u_i in ulist:
                seg = feats_np[int(off[u_i]):int(off[u_i + 1])].astype(np.float64)
                s_sum += seg.sum(axis=0)
                s_sq += (seg * seg).sum(axis=0)
                n_f += len(seg)
            mu = s_sum / max(1, n_f)
            sd = np.sqrt(np.maximum(s_sq / max(1, n_f) - mu * mu, 1e-6))
            vec = np.concatenate([mu, sd]).astype(np.float32)
            spk_table[spk] = vec
            all_means.append(mu)
            all_stds.append(sd)
        self.spk_stats = torch.from_numpy(np.stack([spk_table[speakers[u]] for u in self.kept_utts], axis=0))
        self.neutral_spk = torch.from_numpy(
            np.concatenate([np.mean(all_means, axis=0), np.mean(all_stds, axis=0)]).astype(np.float32)
        )

        # Optional aligned 50 Hz Whisper targets
        self.whisper = None
        self.w_starts = None
        self.whisper_dim = 0
        if whisper_path is not None:
            wd = np.load(whisper_path)
            self.whisper = wd["whisper"]  # keep float16 on CPU, cast per batch to save RAM!
            w_off = wd["offsets"]
            assert len(w_off) == len(off), f"whisper shard utterance count mismatch: {len(w_off)} vs {len(off)}"
            self.w_starts = w_off[:-1][keep]
            self.whisper_dim = int(self.whisper.shape[1])

    def batch(self, n: int, device):
        u = self.rng.choice(len(self.starts), size=n, p=self.p)
        # Ensure even start frame so 100 Hz FARGAN and 50 Hz Whisper align cleanly!
        max_rel = (self.lens[u] - self.seq) // 2
        rel2 = (self.rng.random(n) * (max_rel + 1)).astype(np.int64)
        s = self.starts[u] + 2 * rel2
        idx = torch.from_numpy(s)[:, None] + torch.arange(self.seq)[None, :]
        x = self.feats[idx].to(device)
        spk = self.spk_stats[u].to(device)
        if self.whisper is None:
            return x, spk, None
        ws = self.w_starts[u] + rel2
        w_idx = ws[:, None] + np.arange(self.seq // 2)[None, :]
        w = torch.from_numpy(self.whisper[w_idx].astype(np.float32)).to(device)
        return x, spk, w


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", required=True)
    ap.add_argument("--valid", required=True)
    ap.add_argument("--whisper-train", default=None, help="Optional 50 Hz Whisper target shard for train")
    ap.add_argument("--whisper-valid", default=None, help="Optional 50 Hz Whisper target shard for valid")
    ap.add_argument("--whisper-w", type=float, default=1.0, help="Decoder Whisper distillation loss weight")
    ap.add_argument("--whisper-lat-w", type=float, default=0.5, help="Direct latent Whisper distillation weight")
    ap.add_argument("--arch", choices=["legacy", "v2", "conformer", "conformer_stream"], default="legacy")
    ap.add_argument("--stream-lookahead", type=int, default=4,
                    help="total latent lookahead frames for conformer_stream (4 @ 12.5 Hz = 320 ms)")
    ap.add_argument("--stream-past", type=int, default=8,
                    help="per-layer causal attention window for conformer_stream")
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--levels", type=int, nargs="+", default=[8, 8, 8, 8])
    ap.add_argument("--hidden", type=int, default=192)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seq", type=int, default=400)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--erase-frac", type=float, default=0.5,
                    help="fraction of training sequences that get random erasures")
    ap.add_argument("--mixed-erasures", action="store_true",
                    help="use mixed interleaved + MDC per-dim + span erasures (v2)")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--speaker-cond", action="store_true",
                    help="FiLM-condition the decoder on speaker summary")
    ap.add_argument("--speaker-cond-mode", choices=["legacy", "mlp", "utt_stats", "spk_stats"],
                    default="legacy",
                    help="legacy (r4), mlp (erasure-masked mean+std), utt_stats (20-d), or spk_stats (40-d OOB)")
    ap.add_argument("--flux-w", type=float, default=0.0,
                    help="weight of the cepstral-flux (onset) loss term")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seq = args.seq - args.seq % max(args.stride, 2)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    w_tr = Path(args.whisper_train) if args.whisper_train else None
    w_va = Path(args.whisper_valid) if args.whisper_valid else None
    train = Shard(Path(args.train), seq, args.seed, whisper_path=w_tr)
    valid = Shard(Path(args.valid), seq, 12345, whisper_path=w_va)

    cfg = Config(
        stride=args.stride,
        levels=tuple(args.levels),
        hidden=args.hidden,
        speaker_cond=args.speaker_cond,
        speaker_cond_mode=args.speaker_cond_mode,
        flux_w=args.flux_w,
        arch=args.arch,
        whisper_dim=train.whisper_dim,
        stream_lookahead=args.stream_lookahead,
        stream_past=args.stream_past,
    )

    vbatches = [valid.batch(args.batch, dev) for _ in range(8)]
    g = torch.Generator().manual_seed(999)
    n_lat = seq // cfg.stride
    if args.mixed_erasures and cfg.arch in ("v2", "conformer", "conformer_stream"):
        verase = [random_mixed_erasures(args.batch, n_lat, len(cfg.levels), clean_prob=0.0,
                                        generator=g, device=dev) for _ in vbatches]
    else:
        verase = [random_erasures(args.batch, n_lat, max_rate=0.4, clean_prob=0.0,
                                  generator=g, device=dev) for _ in vbatches]

    model = CCodec(cfg).to(dev)
    if cfg.speaker_cond and cfg.speaker_cond_mode == "spk_stats":
        model.neutral_spk.copy_(train.neutral_spk.to(dev))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4 if cfg.arch in ("v2", "conformer", "conformer_stream") else 1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    log = []
    meta = {
        "config": cfg.to_dict(), "bps": cfg.bps, "args": vars(args),
        "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "params": sum(p.numel() for p in model.parameters()),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"{cfg.arch} {cfg.bps:g} bps (stride={cfg.stride}, levels={cfg.levels}, whisper={cfg.whisper_dim}), "
          f"{meta['params']:,} params on {meta['device']}", flush=True)

    def spk_arg(spk_t):
        return spk_t if (cfg.speaker_cond and cfg.speaker_cond_mode == "spk_stats") else None

    def compute_loss(x, spk_t, w_t, erased):
        y, w_dec, w_lat = model.forward_with_aux(x, erased=erased, spk_vec=spk_arg(spk_t))
        ac = distortion_loss(x, y, flux_w=args.flux_w)
        if w_t is not None and w_dec is not None:
            wd = whisper_distill_loss(w_dec, w_t)
            wl = whisper_distill_loss(w_lat, w_t) if w_lat is not None else 0.0
            tot = ac + args.whisper_w * wd + args.whisper_lat_w * wl
            return tot, float(ac.detach()), float(wd.detach())
        return ac, float(ac.detach()), 0.0

    best = float("inf")
    t0 = time.time()
    for step in range(1, args.steps + 1):
        model.train()
        x, spk_t, w_t = train.batch(args.batch, dev)
        if args.mixed_erasures and cfg.arch in ("v2", "conformer", "conformer_stream"):
            erased = random_mixed_erasures(args.batch, n_lat, len(cfg.levels),
                                           clean_prob=1 - args.erase_frac, device=dev)
        else:
            erased = random_erasures(args.batch, n_lat, clean_prob=1 - args.erase_frac, device=dev)
        loss, _, _ = compute_loss(x, spk_t, w_t, erased)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % args.eval_every == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                c_tot, c_ac, c_wh, e_tot = [], [], [], []
                for (vx, vs, vw), ve in zip(vbatches, verase):
                    lt, ac, wh = compute_loss(vx, vs, vw, None)
                    le, _, _ = compute_loss(vx, vs, vw, ve)
                    c_tot.append(float(lt))
                    c_ac.append(ac)
                    c_wh.append(wh)
                    e_tot.append(float(le))
                clean_tot = float(np.mean(c_tot))
                clean_ac = float(np.mean(c_ac))
                clean_wh = float(np.mean(c_wh))
                lossy_tot = float(np.mean(e_tot))
            row = {
                "step": step,
                "train": round(float(loss), 4),
                "valid_clean": round(clean_tot, 4),
                "valid_acoustic": round(clean_ac, 4),
                "valid_whisper": round(clean_wh, 4),
                "valid_erased": round(lossy_tot, 4),
                "minutes": round((time.time() - t0) / 60, 1),
            }
            log.append(row)
            print(json.dumps(row), flush=True)
            if clean_tot < best:
                best = clean_tot
                torch.save({
                    "config": cfg.to_dict(),
                    "state": {k: v.cpu() for k, v in model.state_dict().items()},
                    "step": step,
                    "valid_clean": clean_tot,
                    "valid_acoustic": clean_ac,
                    "valid_whisper": clean_wh,
                }, out / "best.pt")
            (out / "log.json").write_text(json.dumps(log, indent=1))
    print(f"best valid_clean {best:.4f}", flush=True)


if __name__ == "__main__":
    main()
