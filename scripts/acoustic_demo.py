#!/usr/bin/env python3
"""Local acoustic-unit tokenization experiments, distinct from phoneme/STT.

Example:
  PYTHONPATH=. python3 scripts/acoustic_demo.py train demo/cq-reference.wav demo/acoustic-codebook.npz
  PYTHONPATH=. python3 scripts/acoustic_demo.py encode demo/cq-reference.wav demo/acoustic-codebook.npz demo/cq.pau
  PYTHONPATH=. python3 scripts/acoustic_demo.py decode demo/cq.pau demo/acoustic-codebook.npz demo/cq-acoustic.wav
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from phonelink.acoustic import (
    Codebook, analyze, read_wav, save_wav, train, encode, synthesize, unpack, measure
)
from phonelink import acoustic_packed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="task", required=True)

    t = sub.add_parser("train", help="offline codebook training from WAV files")
    t.add_argument("input", nargs="+", help="one or more consented training WAVs")
    t.add_argument("--out", required=True)
    t.add_argument("--size", type=int, default=64)
    t.add_argument("--seed", type=int, default=1)

    e = sub.add_parser("encode", help="acoustic units from microphone WAV")
    e.add_argument("input")
    e.add_argument("codebook")
    e.add_argument("output")

    d = sub.add_parser("decode", help="reconstruct a PCM WAV from acoustic units")
    d.add_argument("input")
    d.add_argument("codebook")
    d.add_argument("output")
    d.add_argument("--seed", type=int, default=1)

    ep = sub.add_parser("encode-packed", help="18-bit/frame LPC tokens (20 or 40 ms)")
    ep.add_argument("input")
    ep.add_argument("codebook")
    ep.add_argument("output")
    ep.add_argument("--hop", type=int, default=1, choices=(1, 2))

    dp = sub.add_parser("decode-packed", help="render 18-bit token stream")
    dp.add_argument("input")
    dp.add_argument("codebook")
    dp.add_argument("output")
    dp.add_argument("--seed", type=int, default=1)

    args = parser.parse_args()
    if args.task == "train":
        import numpy as np
        all_features = [analyze(read_wav(p)) for p in args.input]
        features = type(all_features[0])(
            np.concatenate([x.spectrum for x in all_features]),
            np.concatenate([x.pitch_period for x in all_features]),
            np.concatenate([x.energy for x in all_features]),
        )
        model = train(features, size=args.size, seed=args.seed)
        model.save(args.out)
        print(json.dumps({"model": args.out, "training_frames": features.frames,
                          "codebook_entries": len(model.centers),
                          "tag": model.tag.hex()}, indent=2))
    elif args.task == "encode-packed":
        model = Codebook.load(args.codebook)
        features = analyze(read_wav(args.input))
        encoded = acoustic_packed.encode(features, model, hop=args.hop)
        Path(args.output).write_bytes(encoded)
        print(json.dumps({"file": args.output, **acoustic_packed.measure(encoded, model)}, indent=2))
    elif args.task == "decode-packed":
        model = Codebook.load(args.codebook)
        data = Path(args.input).read_bytes()
        audio = acoustic_packed.synthesize(data, model, seed=args.seed)
        save_wav(args.output, audio)
        print(json.dumps({"file": args.output, **acoustic_packed.measure(data, model)}, indent=2))
    elif args.task == "encode":
        model = Codebook.load(args.codebook)
        features = analyze(read_wav(args.input))
        encoded = encode(features, model)
        Path(args.output).write_bytes(encoded)
        print(json.dumps({"file": args.output, **measure(encoded, features.frames, model)}, indent=2))
    elif args.task == "decode":
        model = Codebook.load(args.codebook)
        data = Path(args.input).read_bytes()
        output = synthesize(data, model, seed=args.seed)
        save_wav(args.output, output)
        print(json.dumps({"file": args.output, **measure(data, len(unpack(data, model)), model)}, indent=2))


if __name__ == "__main__":
    main()
