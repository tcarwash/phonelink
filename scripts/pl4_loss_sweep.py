"""PL4 step 2: PAV2-F utterances through Data2G HF loss traces.

For each speech clip and parity setting, the utterance's PL4 packets are
packed into one Data2G broadcast burst; for every channel x SNR x seed a
real-modem codeword trace (cached) decides which packets arrive; PAV2-F
decodes what arrived. Reports, per cell: burst acquisition, utterances
complete, lost speech (gap) fraction and airtime per second of speech.

    PYTHONPATH=.:/storage5/dev/Data2G .venv/bin/python scripts/pl4_loss_sweep.py \
        --mode qpsk-r1/2 --hop 2 --parity 0 0.25 0.5 \
        --channels awgn mpp mps nvis-d --snr -2 0 2 4 6 8 --seeds 10 --clips 10

Clips are the last N LJSpeech files by name (demo/open_speech/ljspeech).
The LJSpeech codebook was trained on LJSpeech; that does not matter for
these transport metrics, but don't read audio quality from this run.
"""
from __future__ import annotations

import os

# One BLAS/OpenMP thread per worker process; the pool supplies parallelism
# (Data2G's own studies do the same, data2g.threads).
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
from collections import defaultdict
import glob
import json
import math
from multiprocessing import Pool
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from phonelink import acoustic as a, loss_trace as lt, pav2f  # noqa: E402


def _git(path: str) -> str:
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _trace_job(args):
    return lt.cached_trace(*args)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="qpsk-r1/2")
    ap.add_argument("--hop", type=int, choices=(1, 2), default=2)
    ap.add_argument("--parity", type=float, nargs="+", default=[0, 0.25, 0.5],
                    help="parity packets as a fraction of data packets (rounded up)")
    ap.add_argument("--channels", nargs="+", default=["awgn", "mpp", "mps", "nvis-d"])
    ap.add_argument("--snr", type=float, nargs="+", default=[-2, 0, 2, 4, 6, 8])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--clips", type=int, default=10)
    ap.add_argument("--codebook", default="phonelink/data/base_ljspeech_lpc64.npz")
    ap.add_argument("--wavs", default="demo/open_speech/ljspeech/wavs/*.wav")
    ap.add_argument("--cache", default="demo/pl4/traces")
    ap.add_argument("--out", default=None)
    ap.add_argument("--jobs", type=int, default=7)
    args = ap.parse_args(argv)

    model = a.Codebook.load(args.codebook)
    wavs = sorted(glob.glob(args.wavs))[-args.clips:]
    if not wavs:
        sys.exit(f"no clips match {args.wavs}")
    mtu = lt.best_mtu(args.mode)

    # Packets per clip and parity setting (no RF yet).
    utterances = []
    for ci, path in enumerate(wavs):
        fs = a.analyze(a.read_wav(path))
        seconds = fs.frames * a.FRAME / a.RATE
        base = pav2f.encode_packets(fs, model, hop=args.hop, utterance=ci % 256, mtu=mtu)
        for frac in args.parity:
            m = math.ceil(len(base) * frac)
            pkts = pav2f.encode_packets(fs, model, hop=args.hop, utterance=ci % 256, mtu=mtu, parity=m)
            utterances.append({"clip": Path(path).name, "ci": ci, "parity_frac": frac,
                               "k": len(base), "m": m, "packets": pkts, "seconds": seconds,
                               "n_cw": lt.burst_codewords(pkts, args.mode)})

    jobs = sorted({(args.cache, args.mode, ch, snr, 1000 * s + u["ci"], u["n_cw"])
                   for u in utterances for ch in args.channels for snr in args.snr
                   for s in range(args.seeds)})
    print(f"{len(wavs)} clips, {len(utterances)} utterance variants, {len(jobs)} traces "
          f"(cached ones are reused) on {args.jobs} workers", flush=True)
    with Pool(args.jobs) as pool:
        traces = {j[1:]: t for j, t in zip(jobs, pool.map(_trace_job, jobs, chunksize=4))}

    cells = defaultdict(lambda: {"n": 0, "acquired": 0, "complete": 0, "gap_frames": 0,
                                 "frames": 0, "air_s": 0.0, "speech_s": 0.0})
    for u in utterances:
        for ch in args.channels:
            for snr in args.snr:
                for s in range(args.seeds):
                    tr = traces[(args.mode, ch, snr, 1000 * s + u["ci"], u["n_cw"])]
                    got = lt.deliver(u["packets"], tr)
                    dec = pav2f.decode_packets(got, model, hop=args.hop) if got else None
                    frames = math.ceil(u["seconds"] * 50 / args.hop) * args.hop
                    gaps = int(dec.gap.sum()) if dec is not None else frames
                    if dec is not None and len(dec.gap) < frames:   # tail lost with descriptor
                        gaps += frames - len(dec.gap)
                    c = cells[(ch, snr, u["parity_frac"])]
                    c["n"] += 1
                    c["acquired"] += tr.acquired
                    c["complete"] += bool(dec is not None and dec.utterance.complete)
                    c["gap_frames"] += gaps
                    c["frames"] += frames
                    c["air_s"] += tr.burst_seconds
                    c["speech_s"] += u["seconds"]

    rows = []
    for (ch, snr, frac), c in sorted(cells.items()):
        rows.append({"channel": ch, "snr_db": snr, "parity_frac": frac, "utterances": c["n"],
                     "acquired": round(c["acquired"] / c["n"], 3),
                     "complete": round(c["complete"] / c["n"], 3),
                     "lost_speech": round(c["gap_frames"] / c["frames"], 3),
                     "air_per_speech_s": round(c["air_s"] / c["speech_s"], 3)})
    any_trace = next(iter(traces.values()))
    report = {
        "schema": 1,
        "experiment": "pl4-step2-pav2f-data2g-hf",
        "phonelink_commit": _git("."),
        "data2g_commit": any_trace.data2g_commit,
        "snr_convention": f"Data2G hfchannel: average TX power vs noise in {any_trace.snr_ref_bw_hz:g} Hz",
        "trace_simplifications": any_trace.simplifications,
        "mode": args.mode, "hop_ms": 20 * args.hop, "mtu": mtu, "seeds": args.seeds,
        "clips": [Path(w).name for w in wavs], "codebook": args.codebook,
        "speech_seconds_total": round(sum(u["seconds"] for u in utterances if u["parity_frac"] == args.parity[0]), 2),
        "rows": rows,
    }
    out = Path(args.out or f"demo/pl4/sweep-{args.mode.replace('/', '_')}-hop{args.hop}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))

    print(f"\nmode {args.mode}, {20 * args.hop} ms frames, MTU {mtu}; "
          f"{report['snr_convention']}; Data2G {report['data2g_commit']}")
    print(f"{'channel':8} {'SNR':>5} {'parity':>6} {'acq':>5} {'complete':>8} {'lost':>6} {'air/s':>6}")
    for r in rows:
        print(f"{r['channel']:8} {r['snr_db']:>5g} {r['parity_frac']:>6.2f} {r['acquired']:>5.2f} "
              f"{r['complete']:>8.2f} {r['lost_speech']:>6.2f} {r['air_per_speech_s']:>6.2f}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
