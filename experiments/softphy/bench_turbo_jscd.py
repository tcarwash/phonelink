"""Real Data2G HF modem benchmark for Turbo-JSCD (Speech-Assisted LDPC).

Evaluates on unseen LibriSpeech speakers (demo/ccodec/test-clean.npz) through
Data2G's real OFDM modem (modulate -> hfchannel.apply_channel -> receive ->
burst_soft) on n10-qpsk-r1/3 across AWGN, MPP, MPS, and NVIS-D.

Compares on identical clips, burst shapes, and fading seeds:
  1. std_ldpc        : standard Data2G LDPC (25 iters, stride-interleaved)
  2. dbl_ldpc        : double-iteration LDPC (50 iters, stride-interleaved)
  3. turbo_il        : Turbo-JSCD (TokenPriorNet, 4 rounds, stride-interleaved)
  4. turbo_punct_uep : Turbo-JSCD + puncturing-aware MSB/LSB bit placement
  5. turbo_mdc       : Turbo-JSCD + MDC per-dimension spreading + punct_uep
  6. turbo_shuffled  : control arm (frame-shuffled tokens -> must gain ~0)

Also supports --score (ASR WER via .voice-venv faster-whisper) with clean-CRC
decoder gating (r3-225 clean when all CRCs pass; r3-225-soft-gpu on full-column
soft posteriors when any fail) and --callsigns (blind paired callsign listening
test at demo/cantus/sets/turbo-jscd-calls-v1/).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts", ROOT / "experiments/softphy", ROOT / "experiments/cantus", "/storage5/dev/Data2G"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from data2g import codes, config, hfchannel, modem  # noqa: E402
from data2g.waveform.sync import SyncError  # noqa: E402
from phonelink import loss_trace  # noqa: E402
from phonelink.ccodec import features as CF  # noqa: E402
from phonelink.ccodec.model import CCodec, Config  # noqa: E402
from turbo_jscd import (  # noqa: E402
    GRAY_BITS,
    SpeechPacketMapper,
    TokenPriorNet,
    ldpc_decode_with_prior,
    turbo_jscd_decode,
)


def load_ccodec(ckpt: Path, dev: torch.device) -> tuple[CCodec, Config]:
    d = torch.load(ckpt, map_location="cpu", weights_only=False)
    cd = dict(d.get("config") or d["cfg"])
    cd["levels"] = tuple(cd["levels"])
    cfg = Config(**cd)
    m = CCodec(cfg)
    m.load_state_dict(d.get("model") or d["state"])
    return m.to(dev).eval(), cfg


def load_prior(ckpt: Path, dev: torch.device) -> TokenPriorNet:
    d = torch.load(ckpt, map_location="cpu", weights_only=False)
    net = TokenPriorNet(hidden=d["hidden"], layers=d["layers"])
    net.load_state_dict(d["state"])
    return net.to(dev).eval()


def preset_for(channel: str):
    if channel == "awgn":
        return None
    if channel in hfchannel.FADING_PRESETS:
        return hfchannel.FADING_PRESETS[channel]
    if channel in hfchannel.ITU_PRESETS:
        return hfchannel.ITU_PRESETS[channel]
    raise ValueError(f"unknown channel {channel!r}")


def pick_utts(shard: Path, n: int, max_frames: int = 1000):
    """Pick n held-out utterances balanced across speakers (4..max_frames/100 s)."""
    d = np.load(shard)
    off, ids, spk, texts = d["offsets"], d["ids"], d["speakers"], d["texts"]
    lens = np.diff(off)
    by_spk = defaultdict(list)
    for i in range(len(ids)):
        if 400 <= lens[i] <= max_frames:
            by_spk[str(spk[i])].append(i)
    chosen = []
    round_ = 0
    while len(chosen) < n and any(len(v) > round_ for v in by_spk.values()):
        for s in sorted(by_spk):
            if len(by_spk[s]) > round_ and len(chosen) < n:
                chosen.append(by_spk[s][round_])
        round_ += 1
    feats = d["feats"]
    return [
        (str(ids[i]), str(spk[i]), str(texts[i]), feats[off[i]:off[i + 1]].astype(np.float32))
        for i in chosen
    ]


def transmit_and_demod(
    spec: config.SubmodeSpec,
    data_payloads: list[bytes],
    channel: str,
    snr_db: float,
    seed: int,
    *,
    cfo_range_hz: float = 50.0,
    ppm: float = 20.0,
) -> tuple[bool, np.ndarray | None, float, float]:
    """Run real Data2G OFDM modulate -> HF channel -> receive -> burst_soft.

    Prepends 1 control stand-in codeword (matching phonelink/loss_trace.py).
    Returns (acquired, soft_data (n_data_cw, coded_bits), burst_seconds, cfo_hz).
    """
    pb = codes.payload_bytes(spec)
    n_data = len(data_payloads)
    n_cw = n_data + 1
    rng = np.random.default_rng([seed, n_cw])
    ctrl_pay = rng.bytes(pb)
    cfo = float(rng.uniform(-cfo_range_hz, cfo_range_hz))
    all_pays = [ctrl_pay] + list(data_payloads)

    x = modem.modulate(all_pays, spec)
    x = np.concatenate([np.zeros(config.FS // 2), x, np.zeros(config.FS)])
    y = hfchannel.apply_channel(
        x, snr_db=snr_db, freq_offset_hz=cfo, ppm=ppm,
        fading_preset=preset_for(channel), seed=seed,
    )
    air_s = float(modem.burst_seconds(spec, n_cw))
    try:
        r = modem.receive(y)
        if r["spec"].name == spec.name and r["n_cw"] == n_cw:
            soft_all = modem.burst_soft(r)
            return True, soft_all[1:], air_s, cfo
    except SyncError:
        pass
    return False, None, air_s, cfo


def soft_expect_and_var(bit_llrs: np.ndarray, fsq_vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(L, 3, 3) bit LLRs -> (E[q|y] (L,3), norm_var (L,))."""
    llr = np.clip(bit_llrs, -25.0, 25.0)
    p1 = 1.0 / (1.0 + np.exp(llr))
    p0 = 1.0 - p1
    gb = GRAY_BITS[None, None, :, :]
    p_lvl = np.prod(np.where(gb == 1, p1[:, :, None, :], p0[:, :, None, :]), axis=-1)
    p_lvl = p_lvl / np.maximum(p_lvl.sum(axis=-1, keepdims=True), 1e-12)
    mean_q = (p_lvl * fsq_vals[None, None, :]).sum(axis=-1).astype(np.float32)
    var_q = (p_lvl * (fsq_vals[None, None, :] - mean_q[:, :, None]) ** 2).sum(axis=-1)
    norm_var = np.clip(var_q.mean(axis=-1) / 0.33, 0.0, 1.0).astype(np.float32)
    return mean_q, norm_var


def decode_audio_gated(
    clean_model: CCodec,
    soft_model: CCodec,
    dev: torch.device,
    fsq_vals: np.ndarray,
    bit_post_llrs: np.ndarray,
    all_crc_ok: bool,
    true_idx_or_hard: np.ndarray,
    out_wav: Path,
):
    """Clean-CRC gated neural decode:
    - When all codewords pass CRC: use clean r3-225 decoder (zero soft degradation!).
    - When any codeword fails CRC: use r3-225-soft-gpu on full-column soft posteriors.
    """
    with torch.inference_mode():
        if all_crc_ok:
            idx_t = torch.from_numpy(true_idx_or_hard).unsqueeze(0).to(dev)
            feat = clean_model.decode_indices(idx_t)[0].cpu().numpy()
        else:
            q_in, v_in = soft_expect_and_var(bit_post_llrs, fsq_vals)
            q_t = torch.from_numpy(q_in).unsqueeze(0).to(dev)
            v_t = torch.from_numpy(v_in).unsqueeze(0).to(dev)
            feat = soft_model.dec(q_t, v_t)[0].cpu().numpy()
    CF.synthesize(feat, out_wav)


def hard_indices_from_llrs(bit_llrs: np.ndarray) -> np.ndarray:
    from turbo_jscd import INV_GRAY
    b = (bit_llrs < 0).astype(np.int64)
    g = (b[..., 0] << 2) | (b[..., 1] << 1) | b[..., 2]
    return INV_GRAY[g]


def bit_error_rate(true_idx: np.ndarray, bit_llrs: np.ndarray) -> float:
    true_bits = GRAY_BITS[true_idx]
    hat_bits = (bit_llrs < 0).astype(np.uint8)
    return float(np.mean(true_bits != hat_bits))


def score_asr(items: list[dict], out_dir: Path, shards: int = 3) -> dict[str, float]:
    voice = ROOT / ".voice-venv/bin/python"
    procs = []
    for k in range(shards):
        part = items[k::shards]
        src, dst = out_dir / f"items.{k}.json", out_dir / f"scored.{k}.json"
        src.write_text(json.dumps(part))
        procs.append((
            subprocess.Popen([str(voice), str(ROOT / "scripts/asr_score.py"), str(src), str(dst)],
                             stdout=subprocess.DEVNULL),
            dst,
        ))
    scored = []
    for p, dst in procs:
        if p.wait():
            raise RuntimeError(f"ASR shard failed: {dst}")
        scored += json.loads(dst.read_text())
    (out_dir / "scored.json").write_text(json.dumps(scored, indent=1))
    return {it["id"]: float(it["wer"]) for it in scored}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="n10-qpsk-r1/3")
    ap.add_argument("--clean-ckpt", type=Path, default=Path("demo/ccodec/runs/r3-225/best.pt"))
    ap.add_argument("--soft-ckpt", type=Path, default=Path("demo/ccodec/runs/r3-225-soft-gpu/best.pt"))
    ap.add_argument("--prior-ckpt", type=Path, default=Path("demo/ccodec/runs/r3-225-prior/best.pt"))
    ap.add_argument("--test-npz", type=Path, default=Path("demo/ccodec/test-clean.npz"))
    ap.add_argument("--utts", type=int, default=20, help="Number of unseen held-out speakers/clips")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--seed-base", type=int, default=2100)
    ap.add_argument("--channels", nargs="+", default=["awgn:-8.0", "mpp:-6.0", "mps:-6.0", "nvis-d:-4.0"])
    ap.add_argument("--score", action="store_true", help="Synthesize WAVs and run ASR WER scoring")
    ap.add_argument("--out", type=Path, default=Path("demo/harness/turbo_jscd_v1"))
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec = config.SUBMODES[args.mode]
    clean_m, cfg = load_ccodec(args.clean_ckpt, dev)
    soft_m, _ = load_ccodec(args.soft_ckpt, dev)
    prior_net = load_prior(args.prior_ckpt, dev)
    fsq_vals = clean_m.fsq.from_indices(torch.arange(8, device=dev).view(8, 1).expand(8, 3))[:, 0].cpu().numpy()

    utts = pick_utts(args.test_npz, args.utts, max_frames=950)
    print(f"Loaded {len(utts)} utterances across {len({u[1] for u in utts})} unseen speakers | mode={args.mode} | Data2G={loss_trace.data2g_commit()}", flush=True)

    # Pre-encode all utterances once
    encoded = []
    for uid, spk, text, feat in utts:
        T = (len(feat) // cfg.stride) * cfg.stride
        x = torch.from_numpy(feat[:T])[None].to(dev)
        with torch.inference_mode():
            idx = clean_m.encode_indices(x)[0].cpu().numpy()
        encoded.append((uid, spk, text, T / 100.0, idx))

    args.out.mkdir(parents=True, exist_ok=True)
    wav_dir = args.out / "wav"
    if args.score:
        wav_dir.mkdir(parents=True, exist_ok=True)

    arms = ("std_ldpc", "dbl_ldpc", "turbo_il", "turbo_punct_uep", "turbo_mdc", "turbo_shuffled")
    arm_map_mode = {
        "std_ldpc": "interleave",
        "dbl_ldpc": "interleave",
        "turbo_il": "interleave",
        "turbo_punct_uep": "punct_uep",
        "turbo_mdc": "mdc",
        "turbo_shuffled": "interleave",
    }

    asr_items = []
    asr_meta = {}

    if args.score:
        # Clean codec baseline on same clips
        for uid, spk, text, dur, idx in encoded:
            w = wav_dir / f"{uid}_clean.wav"
            if not w.exists():
                with torch.inference_mode():
                    feat = clean_m.decode_indices(torch.from_numpy(idx)[None].to(dev))[0].cpu().numpy()
                CF.synthesize(feat, w)
            asr_items.append({"id": w.name, "wav": str(w.resolve()), "ref": text})
            asr_meta[w.name] = ("clean", "clean_r3")

    summary = {"mode": args.mode, "data2g_commit": loss_trace.data2g_commit(),
               "utts": len(utts), "speakers": len({u[1] for u in utts}), "channels": {}}

    t_start = time.time()
    for ch_spec in args.channels:
        ch_name, snr_s = ch_spec.split(":")
        snr_db = float(snr_s)
        stats = {a: {"acq": 0, "cws_tot": 0, "cws_ok": 0, "false_crc": 0,
                     "ber_sum": 0.0, "ber_n": 0, "speech_s": 0.0, "air_s": 0.0}
                 for a in arms}

        # Cache modem demodulation per (utt, mapping_mode) so std/dbl/turbo_il share exact RF draw!
        for ui, (uid, spk, text, speech_s, idx) in enumerate(encoded):
            seed = args.seed_base + ui
            L = len(idx)
            rng_shuf = np.random.default_rng(90000 + ui)
            shuf_idx = idx[rng_shuf.permutation(L)]

            # Cache by (map_mode, is_shuffled)
            rx_cache = {}
            for arm in arms:
                mm = arm_map_mode[arm]
                use_idx = shuf_idx if arm == "turbo_shuffled" else idx
                key = (mm, arm == "turbo_shuffled")
                if key not in rx_cache:
                    mapper = SpeechPacketMapper(spec, L, mode=mm)
                    pays = mapper.pack(use_idx)
                    acq, soft_d, air_s, cfo = transmit_and_demod(spec, pays, ch_name, snr_db, seed)
                    rx_cache[key] = (mapper, pays, acq, soft_d, air_s, cfo)

                mapper, true_pays, acq, soft_d, air_s, _ = rx_cache[key]
                st = stats[arm]
                st["speech_s"] += speech_s
                st["air_s"] += air_s
                st["cws_tot"] += mapper.n_cw
                if not acq:
                    continue
                st["acq"] += 1
                cw_indices = np.arange(1, mapper.n_cw + 1, dtype=np.int64)

                if arm == "std_ldpc":
                    res = ldpc_decode_with_prior(spec, soft_d, cw_indices=cw_indices, iters=codes.LDPC_ITERS)
                    bit_post = mapper.unpack_llrs(res.post_info_llr)
                elif arm == "dbl_ldpc":
                    res = ldpc_decode_with_prior(spec, soft_d, cw_indices=cw_indices, iters=2 * codes.LDPC_ITERS)
                    bit_post = mapper.unpack_llrs(res.post_info_llr)
                else:
                    res, bit_post, _hist = turbo_jscd_decode(
                        spec, soft_d, mapper, prior_net, dev,
                        cw_indices=cw_indices, rounds=args.rounds,
                    )

                # Verify zero false CRC accepts!
                for c in range(mapper.n_cw):
                    if res.crc_ok[c]:
                        if res.payloads[c] == true_pays[c]:
                            st["cws_ok"] += 1
                        else:
                            st["false_crc"] += 1

                st["ber_sum"] += bit_error_rate(use_idx, bit_post)
                st["ber_n"] += 1

                if args.score and arm in ("std_ldpc", "turbo_il", "turbo_punct_uep", "turbo_mdc"):
                    w = wav_dir / f"{uid}_{ch_name}_{snr_db:+.1f}_{arm}.wav"
                    hard_i = hard_indices_from_llrs(bit_post)
                    decode_audio_gated(clean_m, soft_m, dev, fsq_vals, bit_post, bool(res.crc_ok.all()), hard_i, w)
                    asr_items.append({"id": w.name, "wav": str(w.resolve()), "ref": text})
                    asr_meta[w.name] = (ch_spec, arm)

        print(f"\n=== {ch_spec} dB (real Data2G {args.mode}, {len(utts)} unseen speakers) ===", flush=True)
        print(f"  {'arm':16s} | {'acq':>5s} | {'CW_fail':>8s} | {'CW_ok':>9s} | {'falseCRC':>8s} | {'BER':>7s} | {'air/sp':>6s}")
        ch_rows = {}
        for arm in arms:
            st = stats[arm]
            acq_cws = st["acq"] * (st["cws_tot"] // max(1, len(utts)))  # approximate; use exact below
            cw_fail = 1.0 - st["cws_ok"] / max(1, st["cws_tot"])
            ber = st["ber_sum"] / max(1, st["ber_n"])
            air_ratio = st["air_s"] / max(1e-6, st["speech_s"])
            ch_rows[arm] = {
                "acq": st["acq"], "n_utts": len(utts),
                "cws_ok": st["cws_ok"], "cws_tot": st["cws_tot"],
                "cw_fail_rate": round(cw_fail, 4),
                "false_crc": st["false_crc"],
                "ber_acquired": round(ber, 4),
                "airtime_ratio": round(air_ratio, 3),
            }
            print(
                f"  {arm:16s} | {st['acq']:2d}/{len(utts):2d} | {cw_fail:7.1%} | "
                f"{st['cws_ok']:4d}/{st['cws_tot']:<4d} | {st['false_crc']:8d} | "
                f"{ber:6.2%} | {air_ratio:5.2f}x",
                flush=True,
            )
        summary["channels"][ch_spec] = ch_rows

    if args.score and asr_items:
        print(f"\nScoring {len(asr_items)} WAVs with faster-whisper...", flush=True)
        wers = score_asr(asr_items, args.out)
        by_cell = defaultdict(list)
        for wid, wval in wers.items():
            by_cell[asr_meta[wid]].append(wval)
        wer_table = {}
        print("\n=== Real-Modem ASR WER (acquired clips, clean-CRC gated) ===")
        for (ch_spec, arm), vals in sorted(by_cell.items()):
            mean_w = round(float(np.mean(vals)), 3)
            wer_table.setdefault(ch_spec, {})[arm] = {"wer": mean_w, "n": len(vals)}
            print(f"  {ch_spec:12s} | {arm:16s} | n={len(vals):2d} | WER={mean_w:.3f}", flush=True)
        summary["wer"] = wer_table

    summary["elapsed_s"] = round(time.time() - t_start, 1)
    (args.out / "report.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {args.out / 'report.json'} in {summary['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
