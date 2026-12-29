"""Real Data2G LDPC soft-information -> Soft-FSQ (r3-225-soft-gpu) benchmark.

Uses Data2G's real codes.encode(), codes.decode_posterior(), and
codes.info_llrs() on n10-qpsk-r1/3 (40 payload bytes = 320 info bits/CW,
zero upstream Data2G changes).

Compares all 4 receiver paths on the EXACT SAME noisy LDPC codewords:
1. crc       : conventional CRC-validated delivery (failed CW -> erased).
2. hard_nocrc: hard post-LDPC bit decisions even on failed decodes.
3. soft_sys  : soft systematic channel LLRs -> E[q|y], Var[q|y].
4. soft_post : soft POST-LDPC posterior LLRs -> E[q|y], Var[q|y].

Prints objective latent MSE across coded-bit Eb/N0 and generates a 24-trial
blinded paired callsign listening test at demo/cantus/sets/data2g-softldpc-v1/.
"""
import argparse
import json
import random
import sys
import tempfile
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts", ROOT / "experiments/cantus", ROOT / "experiments/softphy", "/storage5/dev/Data2G"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from data2g import codes, config
import codec_harness as CH
import build_test_set as bts
import soft_fsq_demo as sf
import finetune_soft_dec as fsft

MODE = "n10-qpsk-r1/3"


def pack_frames_to_cws(idx: np.ndarray, pay_bytes: int):
    """Gray-encode (L, 3) FSQ indices -> 9 bits/frame -> list of pay_bytes payloads."""
    bits = sf.GRAY_BITS[idx].reshape(-1).astype(np.uint8)  # (L * 9,)
    cap_bits = pay_bytes * 8
    n_cw = int(np.ceil(len(bits) / cap_bits))
    pad = n_cw * cap_bits - len(bits)
    padded = np.concatenate([bits, np.zeros(pad, dtype=np.uint8)])
    payloads = [np.packbits(padded[i * cap_bits:(i + 1) * cap_bits]).tobytes() for i in range(n_cw)]
    return payloads, len(bits)


def unpack_llrs_to_frames(info_llrs_list: list[np.ndarray], pay_bytes: int, n_frames: int) -> np.ndarray:
    """Take list of per-CW unscrambled info LLRs -> (n_frames, 3, 3) bit LLRs."""
    cap_bits = pay_bytes * 8
    flat = np.concatenate([x[:cap_bits] for x in info_llrs_list])
    return flat[:n_frames * 9].reshape(n_frames, 3, 3).astype(np.float32)


def run_data2g_ldpc_awgn(payloads: list[bytes], sm, pay_bytes: int, ebn0_db: float, rng: np.random.Generator):
    """Encode, add BPSK-AWGN to coded bits, decode with decode_posterior()."""
    ebn0 = 10.0 ** (ebn0_db / 10.0)
    sigma = float(np.sqrt(1.0 / (2.0 * ebn0)))
    sys_list, post_list, ok_list = [], [], []
    for ci, pay in enumerate(payloads):
        cw_bits = np.asarray(codes.encode(sm, pay, index=ci), dtype=np.float32)
        sym = 1.0 - 2.0 * cw_bits
        y = sym + rng.normal(0.0, sigma, size=sym.shape).astype(np.float32)
        soft = (2.0 * y) / (sigma * sigma)
        dec_bits, ok, post = codes.decode_posterior(sm, soft=soft)
        sys_llr = codes.info_llrs(sm, soft, index=ci)
        post_llr = codes.info_llrs(sm, post, index=ci)
        # Fill punctured (unsent, systematic_positions < 0) info bits from decoded bits
        scr = codes.scrambler(sm.k, codes.scramble_seed(ci))
        dec_unscr = np.asarray(dec_bits, dtype=np.uint8) ^ scr.astype(np.uint8)
        dec_llr = np.where(dec_unscr == 0, 8.0, -8.0).astype(np.float32)
        pos = codes.systematic_positions(sm)
        post_llr = np.where(pos >= 0, post_llr, dec_llr).astype(np.float32)
        sys_list.append(sys_llr)
        post_list.append(post_llr)
        ok_list.append(bool(ok))
    return sys_list, post_list, ok_list


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="demo/ccodec/runs/r3-225-soft-gpu/best.pt")
    p.add_argument("--manifest", type=Path, default=Path("demo/cantus/natural-nato-v1/manifest.json"))
    p.add_argument("--out-set", type=Path, default=Path("demo/cantus/sets/data2g-softldpc-v1"))
    p.add_argument("--calls", type=int, default=6)
    p.add_argument("--test-snr", type=float, default=-1.0, help="Coded-bit Eb/N0 right at the LDPC cliff")
    a = p.parse_args()

    sm = config.SUBMODES[MODE]
    pay_bytes = codes.payload_bytes(sm)
    print(f"Data2G mode: {MODE} | k={sm.k} | payload_bytes={pay_bytes} ({pay_bytes*8} bits/CW)", flush=True)

    gpu_m, cfg, dev = CH.ccodec_load(a.ckpt)
    fsq_vals = gpu_m.fsq.from_indices(torch.arange(8, device=dev).view(8, 1).expand(8, 3))[:, 0].cpu().numpy()

    rng = random.Random(20261245)
    d = json.loads(a.manifest.read_text())
    pool = [r for r in d["heldout_test"] if r.get("kind", "connected") == "connected"]
    rng.shuffle(pool)
    selected = pool[:a.calls]
    encoded = [(row, CH.ccodec_encode_wav(gpu_m, cfg, dev, Path(row["path"]))) for row in selected]

    print("\n=== Real Data2G LDPC (n10-qpsk-r1/3) 4-Arm Latent MSE ===")
    print("  Eb/N0  | CRC_fail | hard_nocrc | soft_sys | soft_post")
    for snr in (-3.0, -4.0, -4.5, -5.0, -5.5, -6.0, -6.5):
        fails, h_mses, sy_mses, po_mses = [], [], [], []
        for ci, (_, idx) in enumerate(encoded):
            pays, _ = pack_frames_to_cws(idx, pay_bytes)
            nrng = np.random.default_rng(31000 + ci * 29 + int(snr * 10))
            sys_l, post_l, oks = run_data2g_ldpc_awgn(pays, sm, pay_bytes, snr, nrng)
            fails.append(1.0 - np.mean(oks))
            sy_llr = unpack_llrs_to_frames(sys_l, pay_bytes, len(idx))
            po_llr = unpack_llrs_to_frames(post_l, pay_bytes, len(idx))
            qt = fsq_vals[idx]
            h_idx = sf.decode_hard_nocrc(po_llr)
            h_mses.append(float(np.mean((fsq_vals[h_idx] - qt) ** 2)))
            q_sy, _ = fsft.soft_expect_and_var(sy_llr, fsq_vals)
            q_po, _ = fsft.soft_expect_and_var(po_llr, fsq_vals)
            sy_mses.append(float(np.mean((q_sy - qt) ** 2)))
            po_mses.append(float(np.mean((q_po - qt) ** 2)))
        print(f"  {snr:+4.1f}dB |  {np.mean(fails):6.1%}  |   {np.mean(h_mses):.4f}   |  {np.mean(sy_mses):.4f}  |  {np.mean(po_mses):.4f}", flush=True)

    # Build 24-trial blinded paired callsign listening test at the LDPC cliff
    arms = ("crc", "hard_nocrc", "soft_sys", "soft_post")
    trials = []
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        for ci, (row, idx) in enumerate(encoded):
            call = row.get("label") or row.get("call")
            voice = row.get("voice", "unknown")
            pays, _ = pack_frames_to_cws(idx, pay_bytes)
            nrng = np.random.default_rng(42000 + ci * 31)
            sys_l, post_l, oks = run_data2g_ldpc_awgn(pays, sm, pay_bytes, a.test_snr, nrng)
            sy_llr = unpack_llrs_to_frames(sys_l, pay_bytes, len(idx))
            po_llr = unpack_llrs_to_frames(post_l, pay_bytes, len(idx))
            # Build CW-level erasure mask for CRC arm
            cap_bits = pay_bytes * 8
            cw_ok_flat = np.concatenate([np.full(cap_bits, ok, dtype=bool) for ok in oks])
            erased = ~cw_ok_flat[:len(idx) * 9].reshape(len(idx), 9).all(axis=1)

            for arm in arms:
                wout = tdp / f"{ci}_{arm}.wav"
                if arm == "crc":
                    CH.ccodec_decode_to_wav(gpu_m, dev, idx, erased, wout)
                elif arm == "hard_nocrc":
                    h_idx = sf.decode_hard_nocrc(po_llr)
                    CH.ccodec_decode_to_wav(gpu_m, dev, h_idx, np.zeros(len(idx), dtype=bool), wout)
                elif arm == "soft_sys":
                    q_in, v_in = fsft.soft_expect_and_var(sy_llr, fsq_vals)
                    sf.decode_continuous_q(gpu_m, dev, q_in, v_in, wout)
                else:
                    q_in, v_in = fsft.soft_expect_and_var(po_llr, fsq_vals)
                    sf.decode_continuous_q(gpu_m, dev, q_in, v_in, wout)
                trials.append({
                    "mode": arm, "channel": f"d2g-ldpc", "snr": a.test_snr,
                    "voice": voice, "call": call, "wav_b64": sf.wav_file_to_b64(wout),
                })

    rng.shuffle(trials)
    a.out_set.mkdir(parents=True, exist_ok=True)
    html = (
        bts.HTML_TEMPLATE
        .replace("__TITLE__", f"Real Data2G LDPC 4-Arm Test @ {a.test_snr:+.1f} dB (24 paired callsigns)")
        .replace("__TOTAL__", str(len(trials)))
        .replace("__SET_NAME__", json.dumps("data2g-softldpc-v1"))
        .replace("__TRIALS_JSON__", json.dumps(trials))
    )
    (a.out_set / "index.html").write_text(html)
    print(f"\nWrote {a.out_set / 'index.html'} ({len(trials)} trials, {len(html)/1024/1024:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
