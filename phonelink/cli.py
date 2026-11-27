"""Command-line interface for semantic phoneme packets and impairment tests."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shlex
import subprocess
from . import __version__, codebook, wire
from .channel import impair
from .espeak import Espeak
from .ham import expand_callsigns
from .voice_profiles import VoiceProfile


def transcript(args) -> str:
    if getattr(args, "text", None) is not None:
        return args.text
    if getattr(args, "text_file", None):
        return Path(args.text_file).read_text(encoding="utf-8")
    raise ValueError("provide --text or --text-file")


def frames_from_text(text: str, mtu: int, voice: str, *, ham_callsigns: bool = False):
    engine = Espeak(voice=voice)
    phones = engine.phonemize(expand_callsigns(text) if ham_callsigns else text)
    frames = wire.packetize(phones, mtu=mtu)
    return engine, phones, frames


def statistics(text: str, phones: str, packets: list[bytes], duration: float) -> dict:
    wire_bytes = sum(map(len, packets))
    payload_bytes = sum(len(x) - wire.OVERHEAD for x in packets)
    return {
        "text": text, "phonemes": phones,
        "codebook_tag": f"{codebook.codebook_tag():04x}",
        "frames": len(packets), "phoneme_characters": len(phones),
        "token_bytes": payload_bytes, "wire_bytes": wire_bytes,
        "wire_bits": 8*wire_bytes,
        "synthetic_speech_seconds": round(duration, 3),
        "wire_bps_realtime": round(8*wire_bytes/duration, 1) if duration else None,
        "wire_bps_with_rate_half_fec": round(16*wire_bytes/duration, 1) if duration else None,
        "note": "No modem preamble, synchronization, ARQ or actual FEC included",
    }


def cmd_encode(args):
    text = transcript(args)
    engine, phones, packets = frames_from_text(text, args.mtu, args.voice,
                                              ham_callsigns=args.ham_callsigns)
    Path(args.output).write_bytes(b"".join(packets))
    duration = len(engine.render(phones)) / (2*engine.sample_rate)
    if args.reference_wav:
        engine.render_wav(phones, args.reference_wav)
    print(json.dumps({"output": args.output, **statistics(text, phones, packets, duration)}, indent=2))


def cmd_decode(args):
    scanned = wire.scan_stream(Path(args.input).read_bytes())
    if scanned.codebook_rejects:
        raise ValueError("frames use a mismatched codebook")
    if not scanned.frames:
        raise ValueError("no valid frames")
    decoded = wire.recover(scanned.frames)
    preset = VoiceProfile.load(args.voice_pack).preset if args.voice_pack else args.voice
    if args.output:
        Espeak(voice=preset).render_wav(decoded.phonemes, args.output)
    print(json.dumps({
        "phonemes": decoded.phonemes, "complete": decoded.complete,
        "good_frames": decoded.good_frames, "missing_frames": decoded.missing_frames,
        "duplicates": decoded.duplicate_frames, "crc_rejects": scanned.crc_rejects,
        "truncated_frames": scanned.truncated, "version_rejects": scanned.version_rejects,
        "output_wav": args.output, "playback_preset": preset,
        "voice_pack": args.voice_pack,
    }, indent=2))


def cmd_channel(args):
    scanned = wire.scan_stream(Path(args.input).read_bytes())
    if not scanned.frames or scanned.crc_rejects or scanned.codebook_rejects:
        raise ValueError("channel input must be valid packetized speech")
    input_packets = [f.to_bytes() for f in scanned.frames]
    result = impair(input_packets, loss=args.loss, ber=args.ber, seed=args.seed,
                    burst_start=args.burst_start, burst_continue=args.burst_continue)
    Path(args.output).write_bytes(result.data)
    print(json.dumps({"sent": result.sent, "dropped": result.dropped,
                      "burst_dropped": result.burst_dropped, "bit_corrupted": result.corrupted,
                      "remaining_bytes": len(result.data), "output": args.output}, indent=2))


def cmd_benchmark(args):
    text = transcript(args)
    engine, phones, packets = frames_from_text(text, args.mtu, args.voice,
                                              ham_callsigns=args.ham_callsigns)
    duration = len(engine.render(phones)) / (2*engine.sample_rate)
    channel = impair(packets, loss=args.loss, ber=args.ber, seed=args.seed,
                     burst_start=args.burst_start, burst_continue=args.burst_continue)
    scanned = wire.scan_stream(channel.data)
    received = wire.recover(scanned.frames)
    if args.output_wav and received.phonemes:
        engine.render_wav(received.phonemes, args.output_wav)
    print(json.dumps({
        **statistics(text, phones, packets, duration),
        "channel": {
            "loss_probability": args.loss, "ber": args.ber,
            "burst_start_probability": args.burst_start,
            "burst_continue_probability": args.burst_continue,
            "dropped": channel.dropped, "corrupted": channel.corrupted,
            "crc_rejects": scanned.crc_rejects,
            "recovered": received.good_frames, "missing": received.missing_frames,
            "complete": received.complete,
            "exact_phoneme_recovery": phones == received.phonemes,
            "received_phonemes": received.phonemes,
        }
    }, indent=2))


def cmd_encode_audio(args):
    """Optional external speech recognizer outputs a transcript on stdout.

    This is an honest baseline. Running ASR on the K6 is NOT implemented.
    """
    if "{input}" not in args.stt_command:
        raise ValueError("--stt-command must include {input}")
    argv = [part.replace("{input}", str(Path(args.input).resolve()))
            for part in shlex.split(args.stt_command)]
    out = subprocess.run(argv, capture_output=True, text=True, check=True)
    text = out.stdout.strip()
    if not text:
        raise ValueError("ASR command emitted an empty transcript")
    engine, phones, packets = frames_from_text(text, args.mtu, args.voice,
                                              ham_callsigns=args.ham_callsigns)
    Path(args.output).write_bytes(b"".join(packets))
    duration = len(engine.render(phones)) / (2*engine.sample_rate)
    print(json.dumps({"transcript": text, "output": args.output,
                      **statistics(text, phones, packets, duration)}, indent=2))


def parser():
    p = argparse.ArgumentParser(prog="phonelink",
                                description="Experimental phoneme speech codec for radio data channels")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    def add_text(s):
        group = s.add_mutually_exclusive_group(required=True)
        group.add_argument("--text")
        group.add_argument("--text-file")
        s.add_argument("--mtu", type=int, default=64)
        s.add_argument("--voice", default="en-us")
        s.add_argument("--ham-callsigns", action="store_true",
                       help="spell transcript callsigns using the phonetic alphabet")

    e = sub.add_parser("encode", help="transcript -> phonemes -> binary packets")
    add_text(e)
    e.add_argument("-o", "--output", required=True)
    e.add_argument("--reference-wav")
    e.set_defaults(func=cmd_encode)

    d = sub.add_parser("decode", help="binary packets -> phonemes -> rendered speech")
    d.add_argument("-i", "--input", required=True)
    d.add_argument("-o", "--output")
    d.add_argument("--voice", default="en-us")
    d.add_argument("--voice-pack", help="local opt-in PC playback profile JSON")
    d.set_defaults(func=cmd_decode)

    c = sub.add_parser("channel", help="apply frame erasures and bit errors")
    c.add_argument("-i", "--input", required=True)
    c.add_argument("-o", "--output", required=True)
    c.add_argument("--loss", type=float, default=0)
    c.add_argument("--ber", type=float, default=0)
    c.add_argument("--seed", type=int, default=1)
    c.add_argument("--burst-start", type=float, default=0)
    c.add_argument("--burst-continue", type=float, default=0.8)
    c.set_defaults(func=cmd_channel)

    b = sub.add_parser("benchmark", help="bitrate and impairments over known words")
    add_text(b)
    b.add_argument("--loss", type=float, default=0)
    b.add_argument("--ber", type=float, default=0)
    b.add_argument("--seed", type=int, default=1)
    b.add_argument("--burst-start", type=float, default=0)
    b.add_argument("--burst-continue", type=float, default=0.8)
    b.add_argument("--output-wav")
    b.set_defaults(func=cmd_benchmark)

    a = sub.add_parser("encode-audio", help="WAV -> external ASR -> phoneme packets")
    a.add_argument("-i", "--input", required=True)
    a.add_argument("-o", "--output", required=True)
    a.add_argument("--stt-command", required=True,
                   help='e.g. "python3 scripts/transcribe.py {input}" (text on stdout)')
    a.add_argument("--mtu", type=int, default=64)
    a.add_argument("--voice", default="en-us")
    a.add_argument("--ham-callsigns", action="store_true")
    a.set_defaults(func=cmd_encode_audio)
    return p


def main():
    p = parser()
    try:
        args = p.parse_args()
        args.func(args)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as e:
        p.exit(2, f"phonelink: {e}\n")


if __name__ == "__main__":
    main()
