#!/usr/bin/env python3
"""Reproducible HF/VHF signal-level BER/PER experiments via installed RFSim.

This tests an intentionally primitive DBPSK PHY with *idealized* timing and
packet boundaries. It cannot establish real-world sensitivity or HF performance.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from phonelink.espeak import Espeak
from phonelink.rfsim_bridge import simulate
from phonelink.wire import packetize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default="CQ CQ this is AG7SU five nine")
    ap.add_argument("--profile", nargs="+", default=["awgn", "mpp", "nvis-d"])
    ap.add_argument("--baud", nargs="+", type=float, default=[31.25, 62.5, 125])
    ap.add_argument("--snr", nargs="+", type=float, default=[8, 12, 18])
    ap.add_argument("--seeds", nargs="+", type=int, default=[11, 12])
    ap.add_argument("--fec", nargs="+", default=["none", "hamming"])
    ap.add_argument("--mtu", type=int, default=64)
    ap.add_argument("--output", default="demo/rfsim-sweep.json")
    args = ap.parse_args()
    text = args.text
    voice = Espeak()
    phones = voice.phonemize(text)
    pkts = packetize(phones, mtu=args.mtu)
    duration = len(voice.render(phones))/(2*voice.sample_rate)
    trials = []
    for profile in args.profile:
        for baud in args.baud:
            for snr in args.snr:
                for fec in args.fec:
                    for seed in args.seeds:
                        c = simulate(pkts, profile=profile, baud=baud, snr_db=snr,
                                     seed=seed, fec_mode=fec)
                        trials.append({
                            "profile": profile, "baud": baud, "snr_db": snr,
                            "fec": fec, "seed": seed,
                            "frames": c.frames, "good_frames": c.good_frames,
                            "frame_error_rate": c.per, "post_fec_ber": c.ber,
                            "coded_bit_error_rate": c.coded_bit_errors/c.coded_bits,
                            "fec_corrections": c.fec_corrections,
                            "airtime_seconds": round(c.channel_seconds, 3),
                            "synthesized_speech_seconds": round(duration, 3),
                            "realtime_ratio": round(c.channel_seconds/duration, 2),
                        })
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "experiment": "Phonelink primitive DBPSK + RFSim IQ",
        "limitations": [
            "Perfect known frame boundaries and symbol sampling; no clock/carrier recovery",
            "No pulse shaping, regulatory spectral mask evaluation, ARQ or real RF",
            "Hamming (7,4) hard-decision FEC only, no interleaving",
            "Independent RFSim channel realization per packet",
            "Results reflect one test phrase and synthetic channel parameters only",
        ],
        "text": text, "phonemes": phones, "payload_frames": len(pkts),
        "trials": trials,
    }, indent=2) + "\n")
    print(f"Wrote {len(trials)} deterministic modem trials to {out}")
    for profile in args.profile:
        sub = [x for x in trials if x["profile"] == profile]
        good = sum(x["good_frames"] for x in sub)
        total = sum(x["frames"] for x in sub)
        print(f"{profile}: {good}/{total} packets recovered; "
              f"this is only a pooled sweep, not a calibrated radio sensitivity")


if __name__ == "__main__":
    main()
