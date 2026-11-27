#!/usr/bin/env python3
"""Phonelink v3 radio-word proof of concept, offline and receive-only.

    .venv/bin/python scripts/radio_word_demo.py roundtrip \
       --text 'CQ CQ. This is AG7SU. Your signal is five nine.'
    .venv/bin/python scripts/radio_word_demo.py decode \
       -i demo/radio-word/message.pl3 -o demo/radio-word/received.wav

The receiver takes *only* a v3 binary packet file and local Sotto synthesis
tables. Text is accepted by the encoder/benchmark only, not by decode.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phonelink import symbolic_v3 as v3, symbolic, sotto_adapter


def duration(events, sotto_root):
    synth = sotto_adapter.load_sotto(sotto_root)
    words = synth.load_words()
    return sum((len(words["words"][e.word]) * synth.FRAME
                if isinstance(e, v3.WordEvent) else e.seconds)
               for e in events)


def encode(text, sotto_root: Path, output: Path, mtu: int = 64):
    events = sotto_adapter.ideal_events_v3(text, sotto_root)
    packets = v3.packetize(events, mtu=mtu)
    data = b"".join(packets)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(data)
    sent = v3.scan_stream(data)
    recovered = v3.recover(sent.frames)
    assert recovered.complete and recovered.events == events
    seconds = duration(events, sotto_root)
    words = [e.word for e in events if isinstance(e, v3.WordEvent)]
    return dict(format="Phonelink v3: phonemes plus explicit radio words",
                text_oracle=True, source_text_not_in_wire=(text.encode() not in data),
                event_count=len(events), radio_word_units=len(words),
                radio_words=words, payload_bytes=len(events)*3,
                packet_count=len(packets), framing_bytes=len(data)-len(events)*3,
                wire_bytes=len(data),
                wire_bits=len(data)*8,
                speaking_seconds=round(seconds, 3),
                source_bps=round(8*len(events)*3/seconds, 2),
                wire_bps=round(8*len(data)/seconds, 2),
                exact_event_recovery=True, output_packet=str(output),
                no_radio_overhead="No FEC, sync/acquisition, link preamble, modem overhead")


def decode(input_path, output, sotto_root, table="diphone"):
    return sotto_adapter.decode_packet_file_v3(
        input_path, sotto_root, output, table=table)


def compare(args):
    import numpy as np
    import wave
    root = args.sotto_root
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = dict(v3=encode(args.text, root, out / "message.pl3", args.mtu))
    recovered = v3.recover(v3.scan_stream((out / "message.pl3").read_bytes()).frames)
    for kind in ("diphone", "robot"):
        report[f"v3_{kind}"] = decode(out / "message.pl3",
                                      out / f"radio-word-{kind}.wav", root, kind)
    # Unmodified v2 baseline under equivalent MTU, same known sentence
    v2_events = sotto_adapter.ideal_events(args.text, root)
    v2_data = b"".join(symbolic.packetize(v2_events, mtu=args.mtu))
    (out / "message.pl2").write_bytes(v2_data)
    report["v2"] = dict(event_count=len(v2_events), payload_bytes=len(v2_events)*3,
                        wire_bytes=len(v2_data), packet_count=len(symbolic.scan_stream(v2_data).frames))
    for kind in ("diphone", "robot"):
        report[f"v2_{kind}"] = sotto_adapter.decode_packet_file(
            out / "message.pl2", root, out / f"phonemes-only-{kind}.wav", table=kind)
    synth = sotto_adapter.load_sotto(root)
    tab = synth.load_table(root / "tts" / "data" / "diphone.stt")
    parameters, _ = synth.synth_params(args.text, tab)
    bits = synth.encode(parameters)
    baseline_pcm = synth.decode_c(bits, str(root / "build" / "c37" / "fixed" / "sotto_dec_fx"))
    with wave.open(str(out / "sotto-direct-tts.wav"), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(8000)
        wav.writeframes(np.asarray(baseline_pcm, dtype="<i2").tobytes())
    report["direct_sotto_tts"] = dict(acoustic_bytes=len(bits)*6,
                                       speech_seconds=round(len(baseline_pcm)/8000,3))
    report["limitations"] = ("Known-text ideal sender. No microphone/phoneme recognition; "
                             "no FEC/airtime; exact event recovery is not intelligibility. "
                             "Sotto word-unit tables are used *only* at receiver. "
                             "No callsign or speaker identity in payload.")
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sotto-root", type=Path, default=Path("build/sotto-upstream"))
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("encode")
    a.add_argument("--text", required=True)
    a.add_argument("-o", "--output", required=True)
    a.add_argument("--mtu", type=int, default=64)
    d = sub.add_parser("decode")
    d.add_argument("-i", "--input", required=True)
    d.add_argument("-o", "--output", required=True)
    d.add_argument("--table", choices=("robot","diphone"), default="diphone")
    r = sub.add_parser("roundtrip")
    r.add_argument("--text", default="CQ CQ. This is AG7SU. Your signal is five nine.")
    r.add_argument("--mtu", type=int, default=64)
    r.add_argument("--out", default="demo/radio-word")
    args = p.parse_args()
    args.sotto_root = args.sotto_root.resolve()
    if args.cmd == "encode":
        print(json.dumps(encode(args.text, args.sotto_root, Path(args.output), args.mtu), indent=2))
    elif args.cmd == "decode":
        print(json.dumps(decode(args.input, args.output, args.sotto_root, args.table), indent=2))
    else:
        compare(args)


if __name__ == "__main__":
    main()
