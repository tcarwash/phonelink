#!/usr/bin/env python3
"""Offline phoneme-wire experiment: controlled oracle encoder, independent receiver.

Examples:
  python scripts/symbolic_sotto_demo.py roundtrip --text 'Hello world.' --out demo/symbolic
  python scripts/symbolic_sotto_demo.py encode --text 'Hello world.' -o demo/hello.pl2
  python scripts/symbolic_sotto_demo.py decode -i demo/hello.pl2 -o demo/hello-sotto.wav

The DECODE subcommand deliberately accepts no text/transcript argument.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phonelink import symbolic, sotto_adapter


def event_report(events, data, *, label="ideal front-end"):
    packets = symbolic.scan_stream(data).frames
    seconds = sum(e.seconds for e in events)
    phoneme_bytes = len(events) * 3
    return dict(encoder=label, phonetic_event_count=len(events),
                phonetic_payload_bytes=phoneme_bytes,
                payload_bps=round(8 * phoneme_bytes / seconds, 2),
                framing_bytes=len(data) - phoneme_bytes,
                wire_bytes=len(data), wire_bits=8 * len(data),
                wire_bps=round(8 * len(data) / seconds, 2),
                speech_seconds=round(seconds, 3), packets=len(packets),
                excludes="FEC, interleaving, modem acquisition/preamble/PHY overhead",
                source="Known text via Sotto-TTS frontend, not live audio or measured prosody")


def encode(args):
    events = sotto_adapter.ideal_events(args.text, args.sotto_root, table=args.table)
    packets = symbolic.packetize(events, mtu=args.mtu)
    data = b"".join(packets)
    dest = Path(args.output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    result = event_report(events, data)
    print(json.dumps(dict(result, packet_file=str(dest)), indent=2))
    return result


def decode(args):
    result = sotto_adapter.decode_packet_file(args.input, args.sotto_root, args.output,
                                               table=args.table, output_sot=args.output_sot)
    print(json.dumps(result, indent=2))
    return result


def roundtrip(args):
    import numpy as np
    from phonelink.sotto_adapter import load_sotto
    directory = Path(args.out)
    directory.mkdir(parents=True, exist_ok=True)
    events = sotto_adapter.ideal_events(args.text, args.sotto_root, table=args.oracle_table)
    packets = symbolic.packetize(events, mtu=args.mtu)
    data = b"".join(packets)
    wire = directory / "message.pl2"
    wire.write_bytes(data)
    report = event_report(events, data)
    report["packet_file"] = str(wire)
    recovered = symbolic.recover(symbolic.scan_stream(wire.read_bytes()).frames)
    assert recovered.complete and recovered.events == events
    report["phoneme_events_match"] = recovered.events == events
    outputs = {}
    for table in ("robot", "diphone"):
        path = directory / f"sotto-{table}.wav"
        outputs[table] = sotto_adapter.decode_packet_file(
            wire, args.sotto_root, path, table=table,
            output_sot=directory / f"sotto-{table}.sot")
    # Sotto-TTS text input baseline. Its acoustic frames are comparison data,
    # NEVER handed to the symbolic receiver.
    synth = load_sotto(args.sotto_root)
    tab = synth.load_table(Path(args.sotto_root) / "tts" / "data" / "diphone.stt")
    p, _ = synth.synth_params(args.text, tab)
    bits = synth.encode(p)
    baseline_sot = np.packbits(np.asarray(bits, dtype=np.uint8).reshape(-1,48), axis=1).tobytes()
    (directory / "sotto-original-tts.sot").write_bytes(baseline_sot)
    baseline_pcm = synth.decode_c(bits, str(Path(args.sotto_root) / "build" / "c37" / "fixed" / "sotto_dec_fx"))
    with wave.open(str(directory / "sotto-original-tts.wav"), "wb") as wav:
        wav.setnchannels(1); wav.setsampwidth(2); wav.setframerate(8000)
        wav.writeframes(np.asarray(baseline_pcm, dtype="<i2").tobytes())
    report.update(
        reconstructed=outputs,
        sotto_tts_baseline=dict(acoustic_bytes=len(baseline_sot),
                                speech_seconds=round(len(baseline_pcm)/8000, 3),
                                source_bps=round(8*len(baseline_sot)/(len(baseline_pcm)/8000), 2)),
        disclaimer="Oracular text->phonemes and rule-derived prosody. No live microphone encoder, neural voice rendering, human listening scores or ASR accuracy established.",
    )
    (directory / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sotto-root", type=Path, default=Path("build/sotto-upstream"),
                        help="EXTERNAL read-only Sotto checkout with make c37 built")
    sub = parser.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("encode", help="known text -> Sotto phone oracle -> v2 symbol packets")
    e.add_argument("--text", required=True)
    e.add_argument("-o", "--output", required=True)
    e.add_argument("--table", choices=("robot","diphone"), default="diphone")
    e.add_argument("--mtu", type=int, default=64)
    e.set_defaults(func=encode)
    d = sub.add_parser("decode", help="v2 packets -> Sotto-TTS (NO TEXT INPUT)")
    d.add_argument("-i", "--input", required=True)
    d.add_argument("-o", "--output", required=True)
    d.add_argument("--table", choices=("robot","diphone"), default="diphone")
    d.add_argument("--output-sot")
    d.set_defaults(func=decode)
    r = sub.add_parser("roundtrip", help="generate both symbol renderers and direct Sotto-TTS A/B")
    r.add_argument("--text", default="Hello world. This is a test of phoneme radio.")
    r.add_argument("--oracle-table", choices=("robot","diphone"), default="diphone")
    r.add_argument("--mtu", type=int, default=64)
    r.add_argument("--out", default="demo/symbolic-sotto")
    r.set_defaults(func=roundtrip)
    args = parser.parse_args()
    args.sotto_root = args.sotto_root.resolve()
    args.func(args)


if __name__ == "__main__":
    main()
