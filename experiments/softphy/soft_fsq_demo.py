"""Soft-PHY / no-CRC Gray-coded FSQ prototype on ccodec-225 (r3-225).

Compares three receivers on the EXACT SAME noisy BPSK-AWGN symbols (zero
retraining, zero upstream Data2G changes):
1. hard_crc   : 10-frame packet CRC; any single bit error erases the whole packet.
2. hard_nocrc : hard bit decisions -> un-Gray -> integer FSQ index (no erasure).
3. soft_fsq   : exact bit LLRs -> level posterior P(k|y) -> continuous E[q|y]
                fed directly into ccodec's decoder!

Outputs:
- Objective latent & feature MSE table across Eb/N0 = +6, +3, 0, -2, -4, -6 dB.
- Blinded paired callsign listening test at demo/cantus/sets/softphy-v1/index.html.
"""
import argparse
import base64
import io
import json
import random
import sys
import tempfile
from pathlib import Path
import numpy as np
from scipy.io import wavfile
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts", ROOT / "experiments/cantus"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import codec_harness as CH
import build_test_set as bts
from phonelink.ccodec import features as CF

# 3-bit Gray code mapping for 8 FSQ levels (0..7)
GRAY = np.array([k ^ (k >> 1) for k in range(8)], dtype=np.int64)
INV_GRAY = np.argsort(GRAY)
GRAY_BITS = np.stack([(GRAY >> b) & 1 for b in (2, 1, 0)], axis=-1).astype(np.float32)  # (8, 3)


def wav_file_to_b64(path: Path) -> str:
    sr, x = wavfile.read(path)
    x = x.astype(np.float64) / max(abs(np.iinfo(x.dtype).min), np.iinfo(x.dtype).max)
    if x.ndim == 2:
        x = x.mean(axis=1)
    y = x / max(float(np.max(np.abs(x))), 1e-9) * 0.85
    buf = io.BytesIO()
    wavfile.write(buf, sr, np.clip(np.round(y * 32767.0), -32768, 32767).astype(np.int16))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def transmit_gray_bpsk(idx: np.ndarray, ebn0_db: float, rng: np.random.Generator):
    """Gray-encode (L, 3) levels in 0..7 to BPSK (+1/-1) and add AWGN."""
    bits = GRAY_BITS[idx]  # (L, 3, 3) in {0, 1}
    sym = 1.0 - 2.0 * bits  # 0 -> +1, 1 -> -1
    ebn0 = 10.0 ** (ebn0_db / 10.0)
    sigma = float(np.sqrt(1.0 / (2.0 * ebn0)))
    y = sym + rng.normal(0.0, sigma, size=sym.shape).astype(np.float32)
    # Exact BPSK LLR: log P(b=0|y) / P(b=1|y) = 2 * y / sigma^2
    llr = (2.0 * y) / (sigma ** 2)
    return bits, y, llr


def decode_hard_nocrc(y: np.ndarray) -> np.ndarray:
    b_hat = (y < 0.0).astype(np.int64)  # (L, 3, 3)
    g_hat = (b_hat[..., 0] << 2) | (b_hat[..., 1] << 1) | b_hat[..., 2]
    return INV_GRAY[g_hat]


def decode_hard_crc(bits_true: np.ndarray, y: np.ndarray, pkt_frames: int = 10) -> np.ndarray:
    """Erase entire pkt_frames packet if any single bit flipped."""
    b_hat = (y < 0.0).astype(np.float32)
    L = bits_true.shape[0]
    erased = np.zeros(L, dtype=bool)
    for s in range(0, L, pkt_frames):
        e = min(L, s + pkt_frames)
        if np.any(b_hat[s:e] != bits_true[s:e]):
            erased[s:e] = True
    return erased


def decode_soft_fsq(llr: np.ndarray, fsq_values: np.ndarray) -> np.ndarray:
    """Compute exact posterior expectation E[q | y] over the 8 Gray-coded levels."""
    # P(b=1 | y) = sigmoid(-llr), P(b=0 | y) = sigmoid(llr)
    p1 = 1.0 / (1.0 + np.exp(np.clip(llr, -30.0, 30.0)))  # (L, 3, 3)
    p0 = 1.0 - p1
    # Level log-probabilities: sum over 3 bits
    # GRAY_BITS shape (8, 3); broadcast against (L, 3, 1, 3)
    gb = GRAY_BITS[None, None, :, :]  # (1, 1, 8, 3)
    p_level = np.prod(
        np.where(gb > 0.5, p1[:, :, None, :], p0[:, :, None, :]),
        axis=-1,
    )  # (L, 3, 8)
    p_level = p_level / np.maximum(p_level.sum(axis=-1, keepdims=True), 1e-12)
    return (p_level * fsq_values[None, None, :]).sum(axis=-1).astype(np.float32)


def decode_continuous_q(model, dev, q_np: np.ndarray, erased_np: np.ndarray, out_wav: Path):
    with torch.inference_mode():
        q = torch.from_numpy(q_np).unsqueeze(0).to(dev)
        e = torch.from_numpy(erased_np).unsqueeze(0).to(dev)
        feat = model.dec(q, e).squeeze(0).cpu().numpy()
    CF.synthesize(feat, out_wav)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="demo/ccodec/runs/r3-225/best.pt")
    p.add_argument("--manifest", type=Path, default=Path("demo/cantus/natural-nato-v1/manifest.json"))
    p.add_argument("--out-set", type=Path, default=Path("demo/cantus/sets/softphy-v1"))
    p.add_argument("--calls", type=int, default=6)
    a = p.parse_args()

    model, cfg, dev = CH.ccodec_load(a.ckpt)
    fsq_vals = model.fsq.from_indices(torch.arange(8, device=dev).view(8, 1).expand(8, 3))[:, 0].cpu().numpy()
    print(f"FSQ levels (0..7): {np.round(fsq_vals, 3).tolist()}", flush=True)

    d = json.loads(a.manifest.read_text())
    pool = [r for r in d["heldout_test"] if r.get("kind", "connected") == "connected"]
    rng = random.Random(20261239)
    rng.shuffle(pool)
    selected = pool[:a.calls]

    # Objective latent MSE sweep across Eb/N0
    snrs = (6.0, 3.0, 0.0, -2.0, -4.0, -6.0)
    print("\n=== Objective Latent MSE (lower is better) across 6 callsigns ===")
    print("  Eb/N0  | hard_crc_loss | hard_nocrc_MSE | soft_fsq_MSE | gain_vs_hard")
    encoded = [(row, CH.ccodec_encode_wav(model, cfg, dev, Path(row["path"]))) for row in selected]
    for snr in snrs:
        crc_loss, h_mse, s_mse = [], [], []
        for ci, (_, idx) in enumerate(encoded):
            nrng = np.random.default_rng(7700 + ci * 31 + int(snr * 10))
            bits, y, llr = transmit_gray_bpsk(idx, snr, nrng)
            q_true = fsq_vals[idx]
            erased = decode_hard_crc(bits, y, pkt_frames=10)
            q_hard = fsq_vals[decode_hard_nocrc(y)]
            q_soft = decode_soft_fsq(llr, fsq_vals)
            crc_loss.append(float(erased.mean()))
            h_mse.append(float(np.mean((q_hard - q_true) ** 2)))
            s_mse.append(float(np.mean((q_soft - q_true) ** 2)))
        hm, sm = float(np.mean(h_mse)), float(np.mean(s_mse))
        print(f"  {snr:+4.1f}dB |     {np.mean(crc_loss):6.1%}    |     {hm:.4f}     |    {sm:.4f}    |  -{100*(hm-sm)/max(hm,1e-9):4.1f}%")

    # Build 24-trial paired blind listening test at Eb/N0 = 0 dB & -3 dB
    # Comparing hard_crc vs hard_nocrc vs soft_fsq vs clean_ref
    arms = [
        ("soft_fsq_0dB", 0.0, "soft"),
        ("hard_nocrc_0dB", 0.0, "hard"),
        ("hard_crc_0dB", 0.0, "crc"),
        ("soft_fsq_-3dB", -3.0, "soft"),
    ]
    trials = []
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        for ci, (row, idx) in enumerate(encoded):
            call = row.get("label") or row.get("call")
            voice = row.get("voice", "unknown")
            for arm_name, snr, kind in arms:
                nrng = np.random.default_rng(9900 + ci * 41 + int(snr * 10))
                bits, y, llr = transmit_gray_bpsk(idx, snr, nrng)
                wout = tdp / f"{ci}_{arm_name}.wav"
                if kind == "crc":
                    erased = decode_hard_crc(bits, y, pkt_frames=10)
                    CH.ccodec_decode_to_wav(model, dev, idx, erased, wout)
                elif kind == "hard":
                    h_idx = decode_hard_nocrc(y)
                    CH.ccodec_decode_to_wav(model, dev, h_idx, np.zeros(len(idx), dtype=bool), wout)
                else:
                    q_soft = decode_soft_fsq(llr, fsq_vals)
                    decode_continuous_q(model, dev, q_soft, np.zeros(len(idx), dtype=bool), wout)
                trials.append({
                    "mode": arm_name, "channel": "bpsk-awgn", "snr": snr,
                    "voice": voice, "call": call, "wav_b64": wav_file_to_b64(wout),
                })

    rng.shuffle(trials)
    a.out_set.mkdir(parents=True, exist_ok=True)
    html = (
        bts.HTML_TEMPLATE
        .replace("__TITLE__", "Soft-PHY FSQ vs Hard-no-CRC vs Hard-CRC (24 paired callsigns)")
        .replace("__TOTAL__", str(len(trials)))
        .replace("__SET_NAME__", json.dumps("softphy-v1"))
        .replace("__TRIALS_JSON__", json.dumps(trials))
    )
    (a.out_set / "index.html").write_text(html)
    (a.out_set / "manifest.json").write_text(json.dumps({
        "name": "softphy-v1",
        "trials": [{k: v for k, v in t.items() if k != "wav_b64"} for t in trials],
    }, indent=2))
    print(f"\nWrote {a.out_set / 'index.html'} ({len(trials)} trials, {len(html)/1024/1024:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
