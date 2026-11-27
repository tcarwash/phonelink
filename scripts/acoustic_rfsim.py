#!/usr/bin/env python3
"""Primitive IQ/RFSim test on *actual acoustic bytes*.

Uses a DBPSK proof-of-concept modem with perfect known symbol/packet timing.
Reports measured demodulated BER/block-error of raw acoustic bytes; not an
HF-ready modem, and blocks do not yet have acoustic CRC/FEC framing.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from rfsim import apply_iq
from phonelink import acoustic, acoustic_packed
from phonelink.rfsim_bridge import demodulate, modulate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help=".pau or .pav2 acoustic token stream")
    ap.add_argument("--profile", nargs="+", default=["awgn", "mpp", "nvis-d"])
    ap.add_argument("--baud", nargs="+", type=float, default=[31.25, 62.5])
    ap.add_argument("--snr", type=float, default=12)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--max-bytes", type=int, default=64)
    ap.add_argument("--block-bytes", type=int, default=16)
    ap.add_argument("--output", default="demo/acoustic-rfsim.json")
    args = ap.parse_args()
    if args.max_bytes < 1 or args.block_bytes < 1:
        raise ValueError("byte counts must be positive")
    data = Path(args.input).read_bytes()
    if data[:4] == acoustic.MAGIC:
        offset = acoustic.HEADER.size
    elif data[:4] == acoustic_packed.MAGIC:
        offset = acoustic_packed.HEAD.size
    else:
        raise ValueError("unknown acoustic token container")
    source = data[offset:offset+args.max_bytes]
    blocks = [source[i:i+args.block_bytes] for i in range(0, len(source), args.block_bytes)]
    trials = []
    for profile in args.profile:
        for baud in args.baud:
            sps = round(8000/baud)
            if abs(sps*baud/8000-1) > 1e-8:
                raise ValueError("baud must divide 8000")
            for seed in args.seeds:
                errors = zero_error_blocks = symbols = 0
                for j, block in enumerate(blocks):
                    tx = modulate(block, sps=sps)
                    rx = apply_iq(tx, 8000, profile, snr_db=args.snr,
                                  noise_bw_hz=max(200, 2*baud), seed=seed*100+j)
                    demod = demodulate(rx, sps=sps)
                    target = np.unpackbits(np.frombuffer(block, dtype=np.uint8))
                    actual = np.unpackbits(np.frombuffer(demod, dtype=np.uint8))
                    flips = int(np.count_nonzero(target != actual))
                    errors += flips
                    zero_error_blocks += flips == 0
                    symbols += len(block)*8+1
                trials.append({
                    "profile": profile, "baud": baud, "snr_db": args.snr,
                    "seed": seed, "bytes": len(source),
                    "demod_ber": errors/(len(source)*8),
                    "error_bits": errors, "tested_bits": len(source)*8,
                    "zero_error_blocks": int(zero_error_blocks),
                    "total_blocks": len(blocks),
                    "modulated_airtime_seconds": round(symbols/baud, 3),
                })
    report = {
        "source_file": args.input,
        "source_bytes_tested": len(source),
        "assumptions": [
            "No header, preamble, payload CRC, FEC, interleaving or sync symbol acquisition",
            "Perfect known differential symbol timing and block boundaries",
            "Independent RFSim channel realization per tested block",
            "This measures demodulated bit errors and exact byte-block recovery, not real RF reliability",
        ],
        "trials": trials,
    }
    out = Path(args.output)
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
