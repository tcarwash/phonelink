"""Measured head-to-head: RADE V2 (D) vs PAV2-F over Data2G (B) on HF.

Same clips, same Data2G hfchannel fading presets / SNR convention (average
signal power vs noise in 2500 Hz), same CFO range and clock offset, same
seeds. Output speech of both systems is scored with the same local ASR
(scripts/asr_score.py in the voice venv), against the LJSpeech text.

- RADE: real-time, one transmission; 1 s of silence is prepended to the
  speech so its receiver can acquire before talking starts (no preamble in
  RADE V2), and that second is counted as airtime.
- B: PAV2-F 40 ms frames in PL4, one Data2G broadcast burst (or a burst
  plus a repeat burst); lost frames render as silence (no concealment).

    PYTHONPATH=.:/storage5/dev/Data2G .venv/bin/python scripts/rade_vs_pav2f.py \
        --clips 8 --seeds 3 --channels awgn mpp mps nvis-d --snr -6 -4 -2 0 2 4 6

Writes demo/rade/compare/{wav/,items.json,scored.json,report.json} and a
few listening samples in demo/rade/compare/listen/.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
from collections import defaultdict  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from phonelink import acoustic as a, loss_trace as lt, pav2f, rade_bridge as rb  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LJ = ROOT / "demo/open_speech/ljspeech"
SECOND_BURST_SEED = 500_000
B_SYSTEMS = {"B r1/5": ("qpsk-r1/5", False), "B r1/5+repeat": ("qpsk-r1/5", True)}


def pick_clips(n: int) -> list[tuple[str, str]]:
    meta = {}
    for line in open(LJ / "metadata.csv", encoding="utf-8"):
        parts = line.rstrip("\n").split("|")
        meta[parts[0]] = parts[-1]
    have = [p.stem for p in sorted((LJ / "wavs").glob("*.wav")) if p.stem in meta]
    have.sort(key=lambda c: (-len(meta[c].split()), c))
    return [(c, meta[c]) for c in have[:n]]


def _rade_job(args):
    clip, iq_path, ch, snr, seed, out = args
    side = Path(str(out) + ".acq")
    if Path(out).exists() and Path(out).stat().st_size > 44:   # resumed: decoded earlier
        return out, (side.read_text() == "1") if side.exists() else None
    iq = np.fromfile(iq_path, dtype=np.complex64)
    info = rb.rx(rb.channel(iq, ch, snr, seed), out, threads=1)
    side.write_text("1" if info["acquired"] else "0")
    return out, info["acquired"]


def _trace_job(args):
    return lt.cached_trace(*args)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--channels", nargs="+", default=["awgn", "mpp", "mps", "nvis-d"])
    ap.add_argument("--snr", type=float, nargs="+", default=[-6, -4, -2, 0, 2, 4, 6])
    ap.add_argument("--codebook", default="phonelink/data/base_ljspeech_lpc64.npz")
    ap.add_argument("--out", default="demo/rade/compare")
    ap.add_argument("--cache", default="demo/pl4/traces")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--skip-asr", action="store_true")
    ap.add_argument("--asr-shards", type=int, default=3)
    ap.add_argument("--b-repeat", action="store_true", help="also run B with a repeat burst")
    args = ap.parse_args(argv)

    out = Path(args.out)
    wavdir = out / "wav"
    wavdir.mkdir(parents=True, exist_ok=True)
    model = a.Codebook.load(args.codebook)
    clips = pick_clips(args.clips)
    items = []          # for ASR
    meta = {}           # wav -> cell info

    def add(system, clip, ref, ch, snr, seed, wav, air_s, speech_s, extra=None):
        items.append({"id": wav.name, "wav": str(wav.resolve()), "ref": ref})
        meta[wav.name] = {"system": system, "clip": clip, "channel": ch, "snr_db": snr, "seed": seed,
                          "air_s": air_s, "speech_s": speech_s, **(extra or {})}

    # --- per clip prep: source, clean renders, RADE tx, B packets -------------
    rade_jobs, b_utts = [], []
    for ci, (clip, ref) in enumerate(clips):
        src = LJ / "wavs" / f"{clip}.wav"
        speech_s = float(subprocess.run(["soxi", "-D", str(src)], capture_output=True,
                                        text=True, check=True).stdout)
        add("source", clip, ref, "-", None, 0, src, 0.0, speech_s)
        lead = wavdir / f"{clip}_lead.wav"
        subprocess.run(["sox", str(src), "-r", "16000", "-c", "1", str(lead), "pad", "1@0"], check=True)
        iq_file = wavdir / f"{clip}_rade_iq.c64"
        if iq_file.exists():                     # resumed: RADE tx is deterministic
            iq = np.fromfile(iq_file, dtype=np.complex64)
        else:
            iq = rb.tx_iq(lead, wavdir / f"{clip}_rade_tx.f32", threads=4)
            np.asarray(iq, dtype=np.complex64).tofile(iq_file)
        rade_air = len(iq) / rb.FS
        clean = wavdir / f"{clip}_rade_clean.wav"
        if not clean.exists():
            rb.rx(rb.channel(iq, "awgn", 100.0, 0), clean, threads=4)
        add("RADE V2", clip, ref, "clean", None, 0, clean, rade_air, speech_s)
        for ch in args.channels:
            for snr in args.snr:
                for s in range(args.seeds):
                    w = wavdir / f"{clip}_rade_{ch}_{snr:+g}_s{s}.wav"
                    rade_jobs.append((clip, str(wavdir / f"{clip}_rade_iq.c64"), ch, snr, 1000 * s + ci, w))
                    add("RADE V2", clip, ref, ch, snr, s, w, rade_air, speech_s)

        fs = a.analyze(a.read_wav(src))
        for name, (mode, repeat) in B_SYSTEMS.items():
            if repeat and not args.b_repeat:
                continue
            pk = pav2f.encode_packets(fs, model, hop=2, utterance=ci % 256, mtu=lt.best_mtu(mode))
            n_cw = lt.burst_codewords(pk, mode)
            b_utts.append({"name": name, "mode": mode, "repeat": repeat, "clip": clip, "ref": ref,
                           "ci": ci, "packets": pk, "n_cw": n_cw, "speech_s": speech_s})
        clean_b = wavdir / f"{clip}_pav2f_clean.wav"
        dec = pav2f.decode_packets(pav2f.encode_packets(fs, model, hop=2, mtu=lt.best_mtu("qpsk-r1/5")), model)
        a.save_wav(clean_b, pav2f.synthesize(dec, model))
        add("B (codec only)", clip, ref, "clean", None, 0, clean_b, 0.0, speech_s)
        print(f"prepared {clip} ({speech_s:.1f} s, {len(ref.split())} words)", flush=True)

    # --- B: traces, delivery, renders ---------------------------------------
    tjobs = sorted({(args.cache, u["mode"], ch, snr, 1000 * s + u["ci"] + b * SECOND_BURST_SEED, u["n_cw"])
                    for u in b_utts for ch in args.channels for snr in args.snr for s in range(args.seeds)
                    for b in range(2 if u["repeat"] else 1)})
    print(f"{len(rade_jobs)} RADE decodes, {len(tjobs)} Data2G traces", flush=True)
    with Pool(args.jobs) as pool:
        traces = {j[1:]: t for j, t in zip(tjobs, pool.map(_trace_job, tjobs, chunksize=4))}
        rade_acq = dict(pool.map(_rade_job, rade_jobs, chunksize=2))
    for u in b_utts:
        for ch in args.channels:
            for snr in args.snr:
                for s in range(args.seeds):
                    got, air, acq = [], 0.0, []
                    for b in range(2 if u["repeat"] else 1):
                        tr = traces[(u["mode"], ch, snr, 1000 * s + u["ci"] + b * SECOND_BURST_SEED, u["n_cw"])]
                        got += lt.deliver(u["packets"], tr)
                        air += tr.burst_seconds
                        acq.append(tr.acquired)
                    tag = u["name"].split()[1].replace("/", "").replace("+", "_")
                    w = wavdir / f"{u['clip']}_B{tag}_{ch}_{snr:+g}_s{s}.wav"
                    if got:
                        dec = pav2f.decode_packets(got, model, hop=2)
                        pcm, lost = pav2f.synthesize(dec, model), float(dec.gap_fraction)
                    else:
                        pcm, lost = np.zeros(int(u["speech_s"] * a.RATE)), 1.0
                    a.save_wav(w, pcm)
                    add(u["name"], u["clip"], u["ref"], ch, snr, s, w, air, u["speech_s"],
                        {"lost_speech": round(lost, 3), "acquired": all(acq)})
    for name, acq in rade_acq.items():
        meta[Path(name).name]["acquired"] = bool(acq)

    json.dump(items, open(out / "items.json", "w"), indent=1)
    json.dump(meta, open(out / "meta.json", "w"), indent=1)
    if args.skip_asr:
        return
    score(out, shards=args.asr_shards)
    summarize(out)


def score(out: Path, shards: int = 3, b_seeds: int = 1):
    """Run asr_score.py in `shards` parallel voice-venv processes and merge.

    B over the channel is scored on its first `b_seeds` seeds only: its WER
    sits at the codec's clean floor on every channel, and B renders are the
    slow ones to transcribe. RADE is scored on every seed.
    """
    meta = json.load(open(out / "meta.json"))
    items = [it for it in json.load(open(out / "items.json"))
             if not (meta[it["id"]]["system"].startswith("B r") and meta[it["id"]]["seed"] >= b_seeds)]
    voice = ROOT / ".voice-venv/bin/python"
    procs = []
    for k in range(shards):
        part = items[k::shards]
        if not part:
            continue
        src, dst = out / f"items.{k}.json", out / f"scored.{k}.json"
        json.dump(part, open(src, "w"))
        procs.append((subprocess.Popen([str(voice), str(ROOT / "scripts/asr_score.py"), str(src), str(dst)]), dst))
    merged = []
    for proc, dst in procs:
        if proc.wait():
            raise RuntimeError(f"asr_score shard failed: {dst}")
        merged += json.load(open(dst))
    json.dump(merged, open(out / "scored.json", "w"), indent=1)


def summarize(out: Path):
    scored = json.load(open(out / "scored.json"))
    meta = json.load(open(out / "meta.json"))
    cells = defaultdict(list)
    air = defaultdict(lambda: [0.0, 0.0])
    for it in scored:
        m = meta[it["id"]]
        cells[(m["system"], m["channel"], m["snr_db"])].append(it["wer"])
        air[m["system"]][0] += m["air_s"]
        air[m["system"]][1] += m["speech_s"]
    rows = [{"system": s, "channel": c, "snr_db": snr, "n": len(v),
             "wer": round(float(np.mean(v)), 3), "wer_median": round(float(np.median(v)), 3)}
            for (s, c, snr), v in sorted(cells.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] or -99))]
    report = {"schema": 1, "rows": rows,
              "air_per_speech_s": {s: round(x / y, 3) if y else None for s, (x, y) in air.items()},
              "snr_convention": "Data2G hfchannel: average signal power vs noise in 2500 Hz "
                                "(RADE's 3000 Hz figures are 0.8 dB lower for the same signal)",
              "asr": "faster-whisper base.en, int8 CPU, local; WER vs LJSpeech normalized text"}
    json.dump(report, open(out / "report.json", "w"), indent=1)
    systems = sorted({r["system"] for r in rows if r["channel"] not in ("-", "clean")})
    floors = {r["system"]: r["wer"] for r in rows if r["channel"] in ("-", "clean")}
    print("\nMean WER (lower is better); floors:", ", ".join(f"{k} {v:.2f}" for k, v in floors.items()))
    print("airtime per second of speech:", report["air_per_speech_s"])
    chans = sorted({r["channel"] for r in rows if r["channel"] not in ("-", "clean")})
    snrs = sorted({r["snr_db"] for r in rows if r["snr_db"] is not None})
    for ch in chans:
        print(f"\n{ch}: " + " ".join(f"{s:>6g}" for s in snrs))
        for sy in systems:
            vals = {r["snr_db"]: r["wer"] for r in rows if r["system"] == sy and r["channel"] == ch}
            print(f"  {sy:16}" + " ".join(f"{vals.get(s, float('nan')):6.2f}" for s in snrs))
    listen = out / "listen"
    listen.mkdir(exist_ok=True)
    first = min(m["clip"] for m in meta.values())
    for it in scored:
        m = meta[it["id"]]
        if m["clip"] == first and m["seed"] == 0 and m["channel"] in ("mpp", "clean", "-") \
                and m["snr_db"] in (None, -4, -2, 0, 2, 6):
            shutil.copy(it["wav"], listen / it["id"])


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--summarize":
        summarize(Path(sys.argv[2]))
    elif len(sys.argv) > 2 and sys.argv[1] == "--score":      # rescore existing renders
        score(Path(sys.argv[2]))
        summarize(Path(sys.argv[2]))
    else:
        main()
