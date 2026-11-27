"""Read-only, optional Sotto-TTS renderer for Phonelink v2 phoneme events.

The receiver takes ONLY decoded Event objects, no plaintext. It uses Sotto's
phoneme/diphone tables to construct acoustic superframes, then its decoder to
reconstruct PCM. The external upstream checkout is not modified or vendored.
"""
from __future__ import annotations

import importlib
import math
from pathlib import Path
import sys
import wave

from . import symbolic


def load_sotto(root: str | Path):
    root = Path(root).resolve()
    if not (root / "tts" / "synth.py").is_file():
        raise ValueError("Sotto checkout must contain tts/synth.py")
    # External, explicitly selected dependency; no Sotto code copied into Phonelink.
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    mod = importlib.import_module("tts.synth")
    if Path(mod.__file__).resolve().parents[1] != root:
        raise RuntimeError("another Sotto-TTS installation was already imported")
    from tts.phones import PHONES
    if tuple(PHONES) != symbolic.PHONES:
        raise RuntimeError("external Sotto phone inventory is incompatible with Phonelink v2")
    return mod


def ideal_events(text: str, sotto_root: str | Path, *, table: str = "diphone"
                 ) -> tuple[symbolic.Event, ...]:
    """Use Sotto's TEXT frontend as a controlled ideal/upper-bound encoder.

    NO microphone ASR. Text is used *only here*, not sent to the receiver.
    Sotto's own rule-derived timing and pitch form the ideal oracle, which must
    not be conflated with real microphone speech prosody.
    """
    import numpy as np
    synth = load_sotto(sotto_root)
    root = Path(sotto_root).resolve()
    tab = synth.load_table(root / "tts" / "data" / f"{table}.stt")
    seq, phrases = synth.phone_plan(text, tab)
    n = max(1, int(math.ceil(seq[-1]["t1"] / synth.FRAME)))
    f0 = synth.f0_track(seq, phrases, tab["f0"], n)
    out = []
    for q in seq:
        p = q["p"]
        d = max(1, min(255, int(round(q["dur"] / 0.01))))
        pitch = 0
        if p != "PAU" and synth.is_vowel(p):
            idx = min(n - 1, max(0, int((q["t0"] + q["t1"]) / (2*synth.FRAME))))
            pitch = symbolic.pitch_to_byte(float(np.clip(f0[idx] / tab["f0"], 0.5, 2.0)))
        out.append(symbolic.Event(p, d, int(q["stress"]), pitch))
    return tuple(out)


def render_events(events: tuple[symbolic.Event, ...] | list[symbolic.Event],
                  sotto_root: str | Path, output_wav: str | Path,
                  *, table: str = "diphone", output_sot: str | Path | None = None,
                  decoder_exe: str | Path | None = None) -> dict:
    """Synthesize a received symbolic stream without reading the original text.

    A 20 ms pause is inserted per missing packet by symbolic.recover(). That is
    only an erasure marker, not restoration of the original lost duration.
    """
    import numpy as np
    if not events:
        raise ValueError("cannot synthesize empty phoneme event stream")
    if table not in ("robot", "diphone"):
        raise ValueError("table must be robot or diphone")
    synth = load_sotto(sotto_root)
    root = Path(sotto_root).resolve()
    tab = synth.load_table(root / "tts" / "data" / f"{table}.stt")
    seq = []
    time = 0.0
    for event in events:
        if not isinstance(event, symbolic.Event):
            raise TypeError("decoder must receive symbolic.Event values")
        dur = event.seconds
        seq.append(dict(p=event.phone, stress=event.stress,
                        content=True, word=0, phrase=0,
                        dur=dur, t0=time, t1=time + dur))
        time += dur
    # Ensure diphone tables have PAU->first and last->PAU transitions.
    if seq[0]["p"] != "PAU":
        seq.insert(0, dict(p="PAU", stress=0, content=False, word=-1,
                           phrase=-1, dur=0.10, t0=-0.10, t1=0.0))
    if seq[-1]["p"] != "PAU":
        seq.append(dict(p="PAU", stress=0, content=False, word=-1,
                        phrase=-1, dur=0.10, t0=time, t1=time + 0.10))
        time += 0.10
    n = int(math.ceil(time / synth.FRAME))
    n += n % 2
    if tab["kind"] == "robot":
        keyframes, subs = synth.keyframes_robot(seq, tab), 0
    else:
        keyframes, subs = synth.keyframes_diphone(seq, tab)
    c, ei, code = synth.render(keyframes, n)
    code = synth.fix_voicing(code, ei)
    # A pitch byte is a ratio to the selected voice table's median pitch,
    # NOT an absolute F0 tied to the transmitting speaker.
    anchors = [(0.0, 1.0)]
    for event, q in zip(events, [s for s in seq if s["t0"] >= 0][:len(events)]):
        ratio = symbolic.byte_to_pitch(event.pitch)
        if ratio is not None:
            anchors.append(((q["t0"] + q["t1"]) / 2, ratio))
    anchors.append((time, anchors[-1][1] if len(anchors) > 1 else 1.0))
    tt = np.array([p[0] for p in anchors])
    yy = np.array([p[1] for p in anchors])
    f0 = tab["f0"] * np.interp(np.arange(n) * synth.FRAME, tt, yy)
    import sotto_lr
    import vocoder_lab as vl
    lr = sotto_lr.Sotto1200()
    wi = np.array([lr.wo_index(2 * np.pi * f / 8000) for f in f0])
    shape = np.hstack([np.zeros((n, 1)), c]) @ vl.DCT
    params = dict(code=code, wi=wi, ei=np.clip(ei, 0, 31), shape=shape)
    bits = synth.encode(params)
    sot = np.packbits(np.asarray(bits, np.uint8).reshape(-1, 48), axis=1).tobytes()
    if output_sot is not None:
        Path(output_sot).write_bytes(sot)
    if decoder_exe is None:
        decoder_exe = root / "build" / "c37" / "fixed" / "sotto_dec_fx"
    if not Path(decoder_exe).is_file():
        raise RuntimeError(f"build Sotto's fixed-point decoder with 'make c37': {decoder_exe}")
    samples = synth.decode_c(bits, str(decoder_exe))
    with wave.open(str(output_wav), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(8000)
        wav.writeframes(np.asarray(samples, dtype="<i2").tobytes())
    return dict(renderer=f"sotto-tts-{table}", input_events=len(events),
                output_seconds=len(samples) / 8000, output_samples=len(samples),
                sotto_superframes=len(bits), sotto_internal_bytes=len(sot),
                substituted_diphones=int(subs),
                output_wav=str(output_wav), output_sot=str(output_sot) if output_sot else None)


def decode_packet_file(packet_file: str | Path, sotto_root: str | Path,
                       output_wav: str | Path, *, table: str = "diphone",
                       output_sot: str | Path | None = None) -> dict:
    """Receiver path: takes only a packet file plus installed synthesis tables."""
    scan = symbolic.scan_stream(Path(packet_file).read_bytes())
    if (scan.crc_rejects or scan.version_rejects or scan.dictionary_rejects
            or scan.malformed_rejects or scan.truncated):
        raise ValueError(f"input contains invalid or truncated v2 frames: {scan}")
    recovered = symbolic.recover(scan.frames)
    if not recovered.events:
        raise ValueError("no phoneme events received")
    result = render_events(recovered.events, sotto_root, output_wav,
                           table=table, output_sot=output_sot)
    return dict(result, complete=recovered.complete, good_frames=recovered.good_frames,
                missing_frames=recovered.missing_frames,
                duplicate_frames=recovered.duplicate_frames)
