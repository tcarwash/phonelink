"""Build a blinded paired callsign listening test for Turbo-JSCD on real Data2G HF.

Tests Reviewer A's critical safety question: TokenPriorNet was trained on
LibriSpeech audiobooks, so callsigns are its hardest out-of-domain case.
Does acoustic-only Turbo-JSCD help callsigns on real HF channels without
hallucinating plausible wrong letters?

Compares 4 arms on the EXACT SAME real Data2G n10-qpsk-r1/3 HF bursts:
  1. std_crc       : standard Data2G LDPC + CRC-gated erasure infill (clean r3-225)
  2. soft_post_fix : standard Data2G LDPC + fixed full-column soft posteriors (no Turbo)
  3. turbo_il      : Turbo-JSCD (stride-interleaved) + clean-CRC gated decode
  4. turbo_mdc     : Turbo-JSCD + MDC per-dim spreading + punct_uep + clean-CRC gated decode

Marks any callsign with non-CRC-passing frames via reconstructed_frac in metadata.
Outputs demo/cantus/sets/turbo-jscd-calls-v1/index.html.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts", ROOT / "experiments/softphy", ROOT / "experiments/cantus", "/storage5/dev/Data2G", "/storage5/dev/rfsim"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from data2g import codes, config  # noqa: E402
import build_test_set as bts  # noqa: E402
import codec_harness as CH  # noqa: E402
import soft_fsq_demo as sf  # noqa: E402
from bench_turbo_jscd import (  # noqa: E402
    decode_audio_gated,
    hard_indices_from_llrs,
    load_ccodec,
    load_prior,
    transmit_and_demod,
)
from turbo_jscd import (  # noqa: E402
    SpeechPacketMapper,
    ldpc_decode_with_prior,
    turbo_jscd_decode,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="n10-qpsk-r1/3")
    ap.add_argument("--channel", default="mpp")
    ap.add_argument("--snr", type=float, default=-6.0)
    ap.add_argument("--clean-ckpt", type=Path, default=Path("demo/ccodec/runs/r3-225/best.pt"))
    ap.add_argument("--soft-ckpt", type=Path, default=Path("demo/ccodec/runs/r3-225-soft-gpu/best.pt"))
    ap.add_argument("--prior-ckpt", type=Path, default=Path("demo/ccodec/runs/r3-225-prior/best.pt"))
    ap.add_argument("--manifest", type=Path, default=Path("demo/cantus/natural-nato-v1/manifest.json"))
    ap.add_argument("--calls", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--out-set", type=Path, default=Path("demo/cantus/sets/turbo-jscd-calls-v1"))
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = config.SUBMODES[args.mode]
    clean_m, cfg = load_ccodec(args.clean_ckpt, dev)
    soft_m, _ = load_ccodec(args.soft_ckpt, dev)
    prior_net = load_prior(args.prior_ckpt, dev)
    fsq_vals = clean_m.fsq.from_indices(torch.arange(8, device=dev).view(8, 1).expand(8, 3))[:, 0].cpu().numpy()

    rng = random.Random(20261228)
    d = json.loads(args.manifest.read_text())
    pool = [r for r in d["heldout_test"] if r.get("kind", "connected") == "connected"]
    rng.shuffle(pool)
    selected = pool[:args.calls]

    arms = ("std_crc", "soft_post_fix", "turbo_il", "turbo_mdc")
    trials = []
    meta_rows = []

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        for ci, row in enumerate(selected):
            call = row.get("label") or row.get("call")
            voice = row.get("voice", "unknown")
            idx = CH.ccodec_encode_wav(clean_m, cfg, dev, Path(row["path"]))
            L = len(idx)

            # Find a seed that acquires on BOTH interleave and mdc (at least 1 CW failing std_ldpc so knee is tested)
            seed = 7700 + ci * 13
            mapper_il = SpeechPacketMapper(spec, L, mode="interleave")
            pays_il = mapper_il.pack(idx)
            mapper_mdc = SpeechPacketMapper(spec, L, mode="mdc")
            pays_mdc = mapper_mdc.pack(idx)

            acq_il, soft_il, air_s, _ = transmit_and_demod(spec, pays_il, args.channel, args.snr, seed)
            acq_mdc, soft_mdc, _, _ = transmit_and_demod(spec, pays_mdc, args.channel, args.snr, seed)
            for bump in range(1, 20):
                if acq_il and acq_mdc:
                    break
                seed = 7700 + ci * 13 + bump
                acq_il, soft_il, air_s, _ = transmit_and_demod(spec, pays_il, args.channel, args.snr, seed)
                acq_mdc, soft_mdc, _, _ = transmit_and_demod(spec, pays_mdc, args.channel, args.snr, seed)

            cw_idx = np.arange(1, mapper_il.n_cw + 1, dtype=np.int64)
            std_res = ldpc_decode_with_prior(spec, soft_il, cw_indices=cw_idx, iters=codes.LDPC_ITERS)
            std_post = mapper_il.unpack_llrs(std_res.post_info_llr)
            # Frame-level erasure mask for CRC-gated arm
            erased_il = ~std_res.crc_ok[mapper_il.cw_of[:, 0, 0]]

            tur_il_res, tur_il_post, hist_il = turbo_jscd_decode(
                spec, soft_il, mapper_il, prior_net, dev, cw_indices=cw_idx, rounds=args.rounds
            )
            tur_mdc_res, tur_mdc_post, hist_mdc = turbo_jscd_decode(
                spec, soft_mdc, mapper_mdc, prior_net, dev, cw_indices=cw_idx, rounds=args.rounds
            )

            print(
                f"  call {ci+1}/{len(selected)} {call:8s} (L={L:3d}, n_cw={mapper_il.n_cw}, seed={seed}) | "
                f"std={int(std_res.crc_ok.sum())}/{mapper_il.n_cw} -> "
                f"turbo_il={hist_il[-1]}/{mapper_il.n_cw} | turbo_mdc={hist_mdc[-1]}/{mapper_mdc.n_cw}",
                flush=True,
            )

            # Check zero false CRC accepts
            for name, r_obj, true_p in (("std", std_res, pays_il), ("turbo_il", tur_il_res, pays_il), ("turbo_mdc", tur_mdc_res, pays_mdc)):
                for c in range(len(true_p)):
                    if r_obj.crc_ok[c] and r_obj.payloads[c] != true_p[c]:
                        raise RuntimeError(f"FALSE CRC ACCEPT in {name} call={call} cw={c}!")

            for arm in arms:
                wout = tdp / f"{ci}_{arm}.wav"
                if arm == "std_crc":
                    CH.ccodec_decode_to_wav(clean_m, dev, idx, erased_il, wout)
                    reconstructed_frac = float(erased_il.mean())
                    cw_ok_n = int(std_res.crc_ok.sum())
                elif arm == "soft_post_fix":
                    hard_i = hard_indices_from_llrs(std_post)
                    decode_audio_gated(clean_m, soft_m, dev, fsq_vals, std_post, bool(std_res.crc_ok.all()), hard_i, wout)
                    reconstructed_frac = float(erased_il.mean())
                    cw_ok_n = int(std_res.crc_ok.sum())
                elif arm == "turbo_il":
                    hard_i = hard_indices_from_llrs(tur_il_post)
                    decode_audio_gated(clean_m, soft_m, dev, fsq_vals, tur_il_post, bool(tur_il_res.crc_ok.all()), hard_i, wout)
                    reconstructed_frac = float((~tur_il_res.crc_ok[mapper_il.cw_of[:, 0, 0]]).mean())
                    cw_ok_n = int(tur_il_res.crc_ok.sum())
                else:
                    hard_i = hard_indices_from_llrs(tur_mdc_post)
                    decode_audio_gated(clean_m, soft_m, dev, fsq_vals, tur_mdc_post, bool(tur_mdc_res.crc_ok.all()), hard_i, wout)
                    # Any frame with >=1 non-CRC dimension is marked reconstructed
                    reconstructed_frac = float((~tur_mdc_res.crc_ok[mapper_mdc.cw_of[:, :, 0]].all(axis=1)).mean())
                    cw_ok_n = int(tur_mdc_res.crc_ok.sum())

                trials.append({
                    "mode": arm,
                    "channel": f"{args.channel}:{args.snr:+.1f}dB",
                    "snr": args.snr,
                    "voice": voice,
                    "call": call,
                    "reconstructed_frac": round(reconstructed_frac, 3),
                    "cw_ok": cw_ok_n,
                    "n_cw": mapper_il.n_cw,
                    "wav_b64": sf.wav_file_to_b64(wout),
                })
                meta_rows.append({
                    "call": call, "arm": arm, "seed": seed,
                    "cw_ok": cw_ok_n, "n_cw": mapper_il.n_cw,
                    "reconstructed_frac": round(reconstructed_frac, 3),
                })

    rng.shuffle(trials)
    args.out_set.mkdir(parents=True, exist_ok=True)
    html = (
        bts.HTML_TEMPLATE
        .replace("__TITLE__", f"Turbo-JSCD Real HF Callsigns ({args.mode}, {args.channel} {args.snr:+.1f} dB)")
        .replace("__TOTAL__", str(len(trials)))
        .replace("__SET_NAME__", json.dumps("turbo-jscd-calls-v1"))
        .replace("__TRIALS_JSON__", json.dumps(trials))
    )
    (args.out_set / "index.html").write_text(html)
    (args.out_set / "meta.json").write_text(json.dumps(meta_rows, indent=2))
    print(f"Wrote {args.out_set / 'index.html'} ({len(trials)} trials, {len(html)/1024/1024:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
