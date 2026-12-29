"""Evaluate contender C checkpoints: WER of FARGAN speech from coded features.

    PYTHONPATH=. ~/.local/share/phonelink/f5-venv/bin/python scripts/ccodec_eval.py \
        --ckpt demo/ccodec/runs/s4-l8x4/best.pt [more ckpts] \
        --test demo/ccodec/test-clean.npz --utts 40 --loss 0 0.1 0.25 0.4 \
        --out demo/ccodec/eval

Per test utterance (held-out LibriSpeech speakers, one or two per speaker,
4-15 s): the source audio, FARGAN on unquantized features (the vocoder's
ceiling), and each checkpoint at each packet-loss rate. Packet loss model:
latent frames are interleaved across packets (frame i -> packet i mod n,
n = packets in the utterance, packet payload = --packet-bytes); a lost
packet erases every n-th latent frame, which the decoder is told about.
Scored with scripts/asr_score.py (local faster-whisper base.en) in the
voice venv, 3 shards in parallel.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from phonelink.ccodec import features as F  # noqa: E402
from phonelink.ccodec.model import CCodec, Config  # noqa: E402

LIBRI = ROOT / "demo/open_speech/librispeech/LibriSpeech"


def pick(shard: Path, n: int):
    d = np.load(shard)
    off, ids, spk, texts = d["offsets"], d["ids"], d["speakers"], d["texts"]
    lens = np.diff(off)
    by_spk = defaultdict(list)
    for i in range(len(ids)):
        if 400 <= lens[i] <= 1500:
            by_spk[str(spk[i])].append(i)
    chosen = []
    round_ = 0
    while len(chosen) < n and any(len(v) > round_ for v in by_spk.values()):
        for s in sorted(by_spk):
            if len(by_spk[s]) > round_ and len(chosen) < n:
                chosen.append(by_spk[s][round_])
        round_ += 1
    feats = d["feats"]
    return [(str(ids[i]), str(spk[i]), str(texts[i]),
             feats[off[i]:off[i + 1]].astype(np.float32)) for i in chosen]


def flac_for(uid: str, subset: str) -> Path:
    spk, chap, _ = uid.split("-")
    return LIBRI / subset / spk / chap / f"{uid}.flac"


def interleaved_erasure(frames: int, bits_per_frame: float, packet_bytes: int, loss: float,
                        rng: np.random.Generator) -> tuple[np.ndarray, int]:
    per_packet = max(1, int(packet_bytes * 8 // bits_per_frame))
    n_packets = math.ceil(frames / per_packet)
    lost = rng.random(n_packets) < loss
    erased = lost[np.arange(frames) % n_packets]
    return erased, n_packets


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--test", default="demo/ccodec/test-clean.npz")
    ap.add_argument("--subset", default="test-clean")
    ap.add_argument("--utts", type=int, default=40)
    ap.add_argument("--loss", type=float, nargs="+", default=[0.0, 0.1, 0.25, 0.4])
    ap.add_argument("--packet-bytes", type=int, default=43, help="PL4 payload per packet (qpsk-r1/5: 46-3)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="demo/ccodec/eval")
    ap.add_argument("--asr-shards", type=int, default=3)
    ap.add_argument("--spk-mode", choices=["neutral", "oob"], default="oob",
                    help="For spk_stats checkpoints: neutral (0-bit default voice) or oob (other-utt speaker stats)")
    args = ap.parse_args(argv)

    out = Path(args.out)
    (out / "wav").mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    utts = pick(Path(args.test), args.utts)
    # Precompute cross-utterance out-of-band speaker stats per test speaker (excluding each evaluated utt!)
    td_all = np.load(args.test)
    all_feats, all_offs, all_ids, all_spks = td_all["feats"], td_all["offsets"], td_all["ids"], td_all["speakers"]
    spk_utts_all = defaultdict(list)
    for i in range(len(all_ids)):
        spk_utts_all[str(all_spks[i])].append((str(all_ids[i]), int(all_offs[i]), int(all_offs[i + 1])))

    def oob_spk_stats(uid: str, spk: str) -> torch.Tensor:
        segs = [all_feats[s:e].astype(np.float64) for u, s, e in spk_utts_all[spk] if u != uid]
        if not segs:
            segs = [all_feats[s:e].astype(np.float64) for u, s, e in spk_utts_all[spk]]
        cat = np.concatenate(segs, axis=0)
        mu = cat.mean(axis=0)
        sd = np.sqrt(np.maximum(cat.var(axis=0), 1e-6))
        return torch.from_numpy(np.concatenate([mu, sd]).astype(np.float32))[None].to(dev)

    items, meta = [], {}

    def add(wav: Path, system: str, uid: str, text: str, **extra):
        items.append({"id": wav.name, "wav": str(wav.resolve()), "ref": text})
        meta[wav.name] = {"system": system, "utt": uid, **extra}

    for uid, spk, text, f in utts:
        add(flac_for(uid, args.subset), "source", uid, text)
        w = out / "wav" / f"{uid}_fargan.wav"
        if not w.exists():
            F.synthesize(f, w)
        add(w, "FARGAN unquantized", uid, text)

    for ck in args.ckpt:
        state = torch.load(ck, map_location="cpu", weights_only=False)
        cfg_d = {**state["config"], "levels": tuple(state["config"]["levels"])}
        cfg = Config(**cfg_d)
        model = CCodec(cfg).to(dev).eval()
        model.load_state_dict(state["state"])
        name = Path(ck).parent.name
        rng = np.random.default_rng(args.seed)
        for uid, spk, text, f in utts:
            T = len(f) - len(f) % cfg.stride
            x = torch.from_numpy(f[:T])[None].to(dev)
            idx = model.encode_indices(x)
            sv = oob_spk_stats(uid, spk) if (cfg.speaker_cond and cfg.speaker_cond_mode == "spk_stats" and args.spk_mode == "oob") else None
            for loss in args.loss:
                erased, n_pk = interleaved_erasure(idx.shape[1], cfg.bits_per_frame, args.packet_bytes, loss, rng)
                e = torch.from_numpy(erased)[None].to(dev)
                y = model.decode_indices(idx, e, spk_vec=sv)[0].cpu().numpy()
                w = out / "wav" / f"{uid}_{name}_{args.spk_mode}_loss{int(loss * 100)}.wav"
                F.synthesize(y, w)
                add(w, f"C {name} ({cfg.bps:g} bps, {args.spk_mode})", uid, text, loss=loss,
                    erased_frac=round(float(erased.mean()), 3), packets=n_pk)
        print(f"rendered {name}", flush=True)

    json.dump(items, open(out / "items.json", "w"))
    json.dump(meta, open(out / "meta.json", "w"))
    voice = ROOT / ".voice-venv/bin/python"
    procs = []
    for k in range(args.asr_shards):
        part = items[k::args.asr_shards]
        src, dst = out / f"items.{k}.json", out / f"scored.{k}.json"
        json.dump(part, open(src, "w"))
        procs.append((subprocess.Popen([str(voice), str(ROOT / "scripts/asr_score.py"), str(src), str(dst)],
                                       stdout=subprocess.DEVNULL), dst))
    scored = []
    for p, dst in procs:
        if p.wait():
            raise RuntimeError(f"ASR shard failed: {dst}")
        scored += json.load(open(dst))
    json.dump(scored, open(out / "scored.json", "w"), indent=1)

    cells = defaultdict(list)
    for it in scored:
        m = meta[it["id"]]
        cells[(m["system"], m.get("loss"))].append(it["wer"])
    report = [{"system": s, "packet_loss": l, "n": len(v), "wer": round(float(np.mean(v)), 3)}
              for (s, l), v in sorted(cells.items(), key=lambda kv: (kv[0][0], kv[0][1] or 0))]
    json.dump({"utterances": len(utts), "speakers": len({u[1] for u in utts}), "rows": report},
              open(out / "report.json", "w"), indent=1)
    print(f"\n{len(utts)} utterances, {len({u[1] for u in utts})} held-out speakers; mean WER")
    for r in report:
        loss = "" if r["packet_loss"] is None else f"loss {r['packet_loss']:.0%}"
        print(f"  {r['system']:34} {loss:10} {r['wer']:.3f}")


if __name__ == "__main__":
    main()
