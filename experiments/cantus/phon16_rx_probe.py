"""Fast isolated-symbol RX probe verifying f12_phon16_30_70 vs SSB & f12_eq.

Uses the isolated NATO clips in demo/cantus/natural-nato-v1/manifest.json
(180 train, 36 disjoint validation) to avoid CTC blank collapse and test:
1. Clean SSB sanity control (must beat chance by a huge margin)
2. f12_eq (plain 2-tone baseline)
3. f12_phon16_30_70 (with detected 16-ary landmark evidence)
4. f12_phon16_30_70 with cue evidence erased (exact ablation!)

Causal 20-ms hop log-spectrum features + 16-channel delayed matched-filter
evidence (only exposed after the 64 ms burst has arrived).
"""
import argparse
import json
import math
import random
from pathlib import Path
import numpy as np
from scipy import signal
import torch
from torch import nn
import torch.nn.functional as F

from ab import FS, BW, band, build, extract, read_wav
from chirp_event import N, OFFSETS, RX_FILTER, T
from phonetic_landmark16 import POLY16_PHON
from phon16_f2 import render_phon16_weighted
from copy_channel import apply_iq

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
HOP = 320  # 20 ms
MODES = ("ssb", "f12_eq", "f12_phon16_30_70")
CONDS = (("clean", None), ("awgn", 0), ("qrm1", 0))
FEAT_DIM = 80 + 16  # 80 log-spectrum bins + 16 landmark evidence channels

# Build 16-ary matched-filter bank once
BANK16 = []
for b in POLY16_PHON:
    for off in OFFSETS:
        z = b * np.exp(2j * np.pi * off * T)
        a = np.pad(z, (320, 320))
        f = signal.sosfilt(RX_FILTER, band(band(a)))[320:320 + N]
        BANK16.append(f / np.sqrt(np.sum(np.abs(f) ** 2)))
BANK16 = np.array(BANK16)


def evidence16(audio):
    z = signal.sosfilt(RX_FILTER, np.asarray(audio, float))
    if len(z) < N:
        return np.empty((0, 16), dtype=np.float32)
    p = np.r_[0.0, np.cumsum(np.abs(z) ** 2)]
    den = np.sqrt(np.maximum(p[N:] - p[:-N], 1e-12))
    a = np.stack([np.abs(signal.fftconvolve(z, b[::-1].conj(), mode="valid")) for b in BANK16], axis=-1)
    a = a.reshape(len(a), 16, len(OFFSETS)).max(axis=-1)
    return (a / den[:, None] * np.sqrt(2.0)).astype(np.float32)


def extract_features(audio, mode):
    n = math.ceil(len(audio) / HOP)
    a = np.pad(audio, (0, n * HOP - len(audio))).reshape(n, HOP)
    p = np.mean(a * a, axis=1)
    p = signal.lfilter([0.04], [1, -0.96], p, zi=[0.96 * 0.16 ** 2])[0]
    y = (a * np.minimum(5.0, 0.16 / np.sqrt(p + 1e-12))[:, None]).reshape(-1)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(y, (512 - HOP, 0)), 512)[::HOP]
    win = signal.windows.hann(512, sym=False)
    mag = np.abs(np.fft.rfft(frames * win, axis=1)) / win.sum()
    spec = np.log1p(1800.0 * mag[:, 9:89]).astype(np.float32)
    cue = np.zeros((n, 16), dtype=np.float32)
    if mode == "f12_phon16_30_70":
        sc = evidence16(audio)
        for i in range(n):
            end = min((i + 1) * HOP, len(audio))
            lo = max(0, i * HOP - N + 1)
            hi = min(len(sc), end - N + 1)
            if hi > lo:
                cue[i] = sc[lo:hi].max(axis=0)
    return np.concatenate([spec, cue], axis=1)


def render_tx(x, f, mode):
    if mode == "ssb":
        z, _ = build(x, "ssb", f)
    elif mode == "f12_eq":
        z, _ = build(x, "f12_eq", f)
    elif mode == "f12_phon16_30_70":
        z, _ = render_phon16_weighted(x, f, w1=0.30, w2=0.70, budget=0.75)
    else:
        raise ValueError(mode)
    z = band(z)
    return z / max(float(np.max(np.abs(z))), 1e-12)


class ProbeGRU(nn.Module):
    def __init__(self, hidden=96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(FEAT_DIM, hidden),
            nn.GELU(),
        )
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, len(ALPHABET))

    def forward(self, x, lens):
        h = self.net(x)
        h, _ = self.gru(h)
        mask = (torch.arange(h.shape[1], device=h.device)[None, :] < lens[:, None]).float()
        pooled = (h * mask[:, :, None]).sum(1) / lens[:, None].float().clamp(min=1)
        return self.head(pooled)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, default=Path("demo/cantus/natural-nato-v1/manifest.json"))
    p.add_argument("--out", type=Path, default=Path("demo/cantus/phon16-rx-probe-v1"))
    p.add_argument("--epochs", type=int, default=25)
    a = p.parse_args()

    torch.manual_seed(42)
    rng = random.Random(42)
    d = json.loads(a.manifest.read_text())
    train_rows = [r for r in d["source_plan"] if r.get("split") == "train" and r.get("kind") == "isolated"]
    val_rows = [r for r in d["source_plan"] if r.get("split") == "validation" and r.get("kind") == "isolated"]
    print(f"Loaded {len(train_rows)} train / {len(val_rows)} val isolated clips", flush=True)

    # Precompute features per mode
    def build_split(rows, is_train):
        out = {m: [] for m in MODES}
        for i, r in enumerate(rows):
            x = read_wav(r["path"])
            f = extract(x)
            lbl = ALPHABET.index(r["label"][0])
            for m in MODES:
                tx = render_tx(x, f, m)
                conds = CONDS if not is_train else (CONDS[0], rng.choice(CONDS[1:]))
                for ch, snr in conds:
                    seed = 50000 + i * 19 + abs(hash((m, ch, snr))) % 997
                    rx = tx if ch == "clean" else apply_iq(tx, FS, ch, snr_db=snr, noise_bw_hz=BW, signal_power=1.0, seed=seed)
                    feat = extract_features(band(rx).real, m)
                    out[m].append((feat, lbl, ch, snr))
        return out

    tr = build_split(train_rows, True)
    va = build_split(val_rows, False)

    def make_batch(items, erase_cues=False):
        lens = torch.tensor([len(x) for x, _, _, _ in items], dtype=torch.long)
        X = torch.zeros(len(items), int(lens.max()), FEAT_DIM)
        y = torch.tensor([lbl for _, lbl, _, _ in items], dtype=torch.long)
        for i, (feat, _, _, _) in enumerate(items):
            X[i, :len(feat)] = torch.from_numpy(feat)
        if erase_cues:
            X[:, :, 80:] = 0.0
        return X, lens, y

    results = {}
    for m in MODES:
        torch.manual_seed(42)
        model = ProbeGRU()
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        for ep in range(1, a.epochs + 1):
            model.train()
            items = list(tr[m])
            rng.shuffle(items)
            for j in range(0, len(items), 32):
                X, lens, y = make_batch(items[j:j + 32])
                if m == "f12_phon16_30_70":
                    # Random cue dropout so erased ablation is well-calibrated
                    keep = (torch.rand(X.shape[0], 1, 1) > 0.25).float()
                    X[:, :, 80:] *= keep
                loss = F.cross_entropy(model(X, lens), y)
                opt.zero_grad()
                loss.backward()
                opt.step()

        model.eval()
        with torch.inference_mode():
            for erase in ((False, True) if m == "f12_phon16_30_70" else (False,)):
                tag = f"{m}{'_erased' if erase else ''}"
                row_res = {}
                for ch, snr in CONDS:
                    sub = [it for it in va[m] if it[2] == ch and it[3] == snr]
                    X, lens, y = make_batch(sub, erase_cues=erase)
                    pred = model(X, lens).argmax(-1)
                    acc = float((pred == y).float().mean())
                    ck = f"{ch}:{snr}" if snr is not None else ch
                    row_res[ck] = {"correct": int((pred == y).sum()), "total": len(y), "acc": acc}
                results[tag] = row_res
                print(
                    f"{tag:26s} | clean={row_res['clean']['acc']:.1%} "
                    f"({row_res['clean']['correct']}/{row_res['clean']['total']}) | "
                    f"awgn:0={row_res['awgn:0']['acc']:.1%} | qrm1:0={row_res['qrm1:0']['acc']:.1%}",
                    flush=True,
                )

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "summary.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
