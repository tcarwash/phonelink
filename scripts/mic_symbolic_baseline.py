#!/usr/bin/env python3
"""Offline microphone -> ASR text -> phonetic events -> Sotto-TTS diagnostic.

This is an honest MULTISTAGE BASELINE, NOT speech-to-phoneme recognition.
Whisper may make irreversible mistakes before the symbolic wire sees anything.
The sender uses no manual transcript unless --oracle-text is supplied, and
the receiver is given only packet bytes. No audio leaves the workstation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phonelink import symbolic_v3 as v3, sotto_adapter
from phonelink.ham import normalize_hyphenated_callsign, radio_aware_words_for_scoring


def transcribe(wav: Path, python: Path) -> str:
    tool = Path(__file__).resolve().parent / "tts_transcribe.py"
    proc = subprocess.run([str(python), str(tool), str(wav)],
                          capture_output=True, text=True, check=True, timeout=240)
    data = json.loads(proc.stdout)
    if data.get("asr_model") != "base.en":
        raise RuntimeError("unexpected ASR model")
    return " ".join(p["text"].strip() for p in data["recordings"][0]).strip()


def normalized_words(text: str) -> list[str]:
    # Word-level consistency proxy. This normalization is NOT an accuracy
    # guarantee, especially on callsigns (e.g. Alpha vs Alfa, 7 vs seven).
    return re.findall(r"[a-z0-9]+", text.casefold())


def edit_distance(a: list[str], b: list[str]) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(new[-1] + 1, row[j] + 1,
                           row[j-1] + int(x != y)))
        row = new
    return row[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("-i", "--input", type=Path, required=True)
    ap.add_argument("--sotto-root", type=Path, default=Path("build/sotto-upstream"))
    ap.add_argument("--asr-python", type=Path, default=Path(".voice-venv/bin/python"))
    ap.add_argument("--out", type=Path, default=Path("demo/microphone-symbolic"))
    ap.add_argument("--oracle-text", default=None,
                    help="OPTIONAL manually verified transcript; NEVER treated as microphone ASR")
    ap.add_argument("--mtu", type=int, default=64)
    ap.add_argument("--known-callsign", default=None,
                    help="explicit sender hint; only remove inserted hyphens if exact "
                         "letters and digits already match this callsign")
    args = ap.parse_args()
    audio, root, out = args.input.resolve(), args.sotto_root.resolve(), args.out
    # Keep the venv entrypoint path: resolve() follows its interpreter
    # symlink and silently disables the installed environment packages.
    asr = args.asr_python.absolute()
    if not audio.is_file() or not asr.is_file():
        ap.error("missing private WAV input or local ASR Python")
    out.mkdir(parents=True, exist_ok=True)
    raw_transcript = (args.oracle_text if args.oracle_text is not None
                      else transcribe(audio, asr))
    if not raw_transcript:
        raise ValueError("ASR returned no speech; refusing to create an empty packet")
    transcript = (normalize_hyphenated_callsign(raw_transcript, args.known_callsign)
                  if args.known_callsign else raw_transcript)
    events = sotto_adapter.ideal_events_v3(transcript, root)
    packets = v3.packetize(events, mtu=args.mtu)
    raw = b"".join(packets)
    packet_file = out / "received-message.pl3"
    packet_file.write_bytes(raw)
    rendered = out / "reconstructed.wav"
    receiver = sotto_adapter.decode_packet_file_v3(packet_file, root, rendered)
    received_text = transcribe(rendered, asr)
    words_in, words_out = normalized_words(transcript), normalized_words(received_text)
    aware_in = radio_aware_words_for_scoring(transcript, args.known_callsign)
    aware_out = radio_aware_words_for_scoring(received_text, args.known_callsign)
    with wave.open(str(audio)) as wav:
        duration = wav.getnframes() / wav.getframerate()
    report = {
        "source_audio": str(audio), "audio_duration_seconds": round(duration, 3),
        "sender_pipeline": ("manually specified oracle transcript -> phoneme events"
                            if args.oracle_text is not None else
                            "recorded WAV -> local faster-whisper base.en ASR (UNVERIFIED) -> phoneme events"),
        "sender_asr_candidate_before_hint": raw_transcript,
        "sender_text": transcript, "receiver_asr_text": received_text,
        "known_callsign_hint": args.known_callsign,
        "hyphenated_callsign_normalized": transcript != raw_transcript,
        "reference_is_human_verified": False if args.oracle_text is None else None,
        "asr_consistency_word_error_rate": round(edit_distance(words_in, words_out) /
                                                 max(1, len(words_in)), 3),
        "radio_aware_asr_consistency_word_error_rate": round(
            edit_distance(aware_in, aware_out)/max(1, len(aware_in)), 3),
        "radio_aware_scoring_uses_known_callsign": bool(args.known_callsign),
        "word_error_measure_is_not_ground_truth": True,
        "word_units": [e.word for e in events if isinstance(e, v3.WordEvent)],
        "symbolic_events": len(events),
        "symbolic_payload_bytes": 3 * len(events),
        "serialized_wire_bytes": len(raw),
        "wire_bits_per_second_of_original_audio": round(8*len(raw)/duration, 2),
        "received_speaking_seconds": receiver["output_seconds"],
        "recovered_exact_event_stream": receiver["complete"],
        "receiver": receiver,
        "warning": ("No end-to-end direct audio->phoneme recognizer. "
                    "ASR substitutions, normalization mistakes, punctuation and callsign "
                    "errors cannot be recovered by the Phonelink decoder. "
                    "No human transcript verification, listener scores, RF FEC, "
                    "synchronization, or physical radio tests."),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
