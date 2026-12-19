"""PL4 loss sweep: PAV2-F utterances through Data2G HF codeword traces.

Each speech clip is framed with PL4 and sent as one or two Data2G broadcast
bursts according to a *scheme*; for every channel x SNR x seed a
real-modem codeword trace (cached) decides which packets arrive; PAV2-F
decodes the union of what arrived. Reports, per cell: bursts acquired,
utterances complete, lost speech (gap) fraction, airtime per second of
speech.

Schemes:
  inburst:F   one burst, ceil(F*k) RS parity packets in the same burst
  split:F     burst 1 = data, burst 2 = ceil(F*k) parity packets
  repeat      burst 1 = data, burst 2 = the same data again

Second bursts use an independent fading draw (seed + 500000): this assumes
the gap between bursts exceeds the channel's fade coherence time. That is
reasonable back to back on mpp (1 Hz Doppler) and optimistic on slow
channels (mps, 0.15 Hz) unless the second burst waits several seconds.
Airtime counts the bursts only, not the gap between them.

    PYTHONPATH=.:/storage5/dev/Data2G .venv/bin/python scripts/pl4_loss_sweep.py \
        --mode qpsk-r1/3 --schemes inburst:0 split:0.5 split:1 repeat \
        --channels mpp mps nvis-d --snr -4 -2 0 2 4 6 --seeds 6 --clips 6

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

import argparse  # noqa: E402
from collections import defaultdict  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from phonelink import acoustic as a, loss_trace as lt, pav2f, pl4  # noqa: E402

SECOND_BURST_SEED = 500_000


def _git(path: str) -> str:
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _trace_job(args):
    return lt.cached_trace(*args)


def parse_scheme(text: str) -> tuple[str, float]:
    kind, _, frac = text.partition(":")
    if kind == "repeat" and not frac:
        return kind, 0.0
    if kind in ("inburst", "split") and frac:
        value = float(frac)
        if value < 0 or (kind == "split" and value == 0):
            raise argparse.ArgumentTypeError(f"bad parity fraction in {text!r}")
        return kind, value
    raise argparse.ArgumentTypeError(f"unknown scheme {text!r}")


def bursts_for(kind: str, frac: float, fs, model, *, hop: int, utterance: int,
               mtu: int) -> tuple[list[list[bytes]], int, int]:
    """Packets per burst (burst index = list index), plus k and m."""
    base = pav2f.encode_packets(fs, model, hop=hop, utterance=utterance, mtu=mtu)
    k = len(base)
    if kind == "repeat":
        return [base, base], k, 0
    m = math.ceil(k * frac)
    pkts = pav2f.encode_packets(fs, model, hop=hop, utterance=utterance, mtu=mtu, parity=m)
    if kind == "inburst" or m == 0:
        return [pkts], k, m
    is_parity = [bool(pl4.parse(p)[0].flags & pl4.PARITY) for p in pkts]
    return ([p for p, par in zip(pkts, is_parity) if not par],
            [p for p, par in zip(pkts, is_parity) if par]), k, m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="qpsk-r1/2")
    ap.add_argument("--hop", type=int, choices=(1, 2), default=2)
    ap.add_argument("--schemes", type=parse_scheme, nargs="+",
                    default=[("inburst", 0.0), ("inburst", 0.25), ("inburst", 0.5)])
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
    scheme_names = [f"{k}:{f:g}" if k != "repeat" else k for k, f in args.schemes]

    # Packets per clip and scheme (no RF yet).
    utterances = []
    for ci, path in enumerate(wavs):
        fs = a.analyze(a.read_wav(path))
        seconds = fs.frames * a.FRAME / a.RATE
        for name, (kind, frac) in zip(scheme_names, args.schemes):
            bursts, k, m = bursts_for(kind, frac, fs, model, hop=args.hop,
                                      utterance=ci % 256, mtu=mtu)
            utterances.append({"clip": Path(path).name, "ci": ci, "scheme": name, "k": k, "m": m,
                               "bursts": bursts, "seconds": seconds,
                               "n_cw": [lt.burst_codewords(b, args.mode) for b in bursts]})

    def seed_for(u, s, b):
        return 1000 * s + u["ci"] + b * SECOND_BURST_SEED

    jobs = sorted({(args.cache, args.mode, ch, snr, seed_for(u, s, b), n)
                   for u in utterances for ch in args.channels for snr in args.snr
                   for s in range(args.seeds) for b, n in enumerate(u["n_cw"])})
    print(f"{args.mode}: {len(wavs)} clips, schemes {scheme_names}, {len(jobs)} traces "
          f"(cached ones are reused) on {args.jobs} workers", flush=True)
    with Pool(args.jobs) as pool:
        traces = {j[1:]: t for j, t in zip(jobs, pool.map(_trace_job, jobs, chunksize=4))}

    cells = defaultdict(lambda: {"n": 0, "bursts": 0, "acquired": 0, "complete": 0,
                                 "gap_frames": 0, "frames": 0, "air_s": 0.0, "speech_s": 0.0})
    for u in utterances:
        frames = math.ceil(u["seconds"] * 50 / args.hop) * args.hop
        for ch in args.channels:
            for snr in args.snr:
                for s in range(args.seeds):
                    got: list[bytes] = []
                    c = cells[(ch, snr, u["scheme"])]
                    for b, (pkts, n) in enumerate(zip(u["bursts"], u["n_cw"])):
                        tr = traces[(args.mode, ch, snr, seed_for(u, s, b), n)]
                        got += lt.deliver(pkts, tr)
                        c["bursts"] += 1
                        c["acquired"] += tr.acquired
                        c["air_s"] += tr.burst_seconds
                    dec = pav2f.decode_packets(got, model, hop=args.hop) if got else None
                    gaps = int(dec.gap.sum()) if dec is not None else frames
                    if dec is not None and len(dec.gap) < frames:   # tail lost with descriptor
                        gaps += frames - len(dec.gap)
                    c["n"] += 1
                    c["complete"] += bool(dec is not None and dec.utterance.complete)
                    c["gap_frames"] += gaps
                    c["frames"] += frames
                    c["speech_s"] += u["seconds"]

    rows = []
    for (ch, snr, scheme), c in sorted(cells.items(), key=lambda kv: (kv[0][0], kv[0][2], kv[0][1])):
        rows.append({"channel": ch, "snr_db": snr, "scheme": scheme, "utterances": c["n"],
                     "acquired": round(c["acquired"] / c["bursts"], 3),
                     "complete": round(c["complete"] / c["n"], 3),
                     "lost_speech": round(c["gap_frames"] / c["frames"], 3),
                     "air_per_speech_s": round(c["air_s"] / c["speech_s"], 3)})
    any_trace = next(iter(traces.values()))
    report = {
        "schema": 2,
        "experiment": "pl4-pav2f-data2g-hf",
        "phonelink_commit": _git("."),
        "data2g_commit": any_trace.data2g_commit,
        "snr_convention": f"Data2G hfchannel: average TX power vs noise in {any_trace.snr_ref_bw_hz:g} Hz",
        "trace_simplifications": any_trace.simplifications,
        "second_burst": "independent fading draw (seed + 500000); gap between bursts not in airtime",
        "mode": args.mode, "hop_ms": 20 * args.hop, "mtu": mtu, "seeds": args.seeds,
        "schemes": scheme_names, "clips": [Path(w).name for w in wavs], "codebook": args.codebook,
        "speech_seconds_total": round(sum(u["seconds"] for u in utterances
                                          if u["scheme"] == scheme_names[0]), 2),
        "rows": rows,
    }
    out = Path(args.out or f"demo/pl4/sweep-{args.mode.replace('/', '_')}-hop{args.hop}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))

    print(f"\nmode {args.mode}, {20 * args.hop} ms frames, MTU {mtu}; "
          f"{report['snr_convention']}; Data2G {report['data2g_commit']}")
    print(f"{'channel':8} {'scheme':12} {'SNR':>5} {'acq':>5} {'complete':>8} {'lost':>6} {'air/s':>6}")
    for r in rows:
        print(f"{r['channel']:8} {r['scheme']:12} {r['snr_db']:>5g} {r['acquired']:>5.2f} "
              f"{r['complete']:>8.2f} {r['lost_speech']:>6.2f} {r['air_per_speech_s']:>6.2f}")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
