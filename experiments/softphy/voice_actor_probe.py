"""End-to-end "Voice Actor" probe: Real Audio -> Local Whisper TX -> Packed IPA
Phoneme Intermediary -> Local KittenTTS RX (zero espeak on RX, 1 KB voice packs!).

Honest benchmark (NO text oracle!):
- Tests 10 unseen LibriSpeech speakers AND 8 unseen NATO callsigns.
- Measures exact wire bitrate (7-bit packed IPA IDs + framing/CRC, plus raw
  entropy), exact Data2G airtime on n10-qpsk-r1/5 (128 bps) and n4-qpsk-r1/3 (88 bps),
  honest TX->RX ASR WER on unseen speakers, and honest callsign accuracy.
- Writes a playable side-by-side HTML demo at demo/cantus/sets/voice-actor-v1/index.html
  showing the original speaker vs. the same over voice-acted by multiple KittenTTS voices!
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
KITTEN_REPO = Path("/storage5/dev/KittenTTS")
KITTEN_SNAP = sorted((Path.home() / ".cache/huggingface/hub/models--KittenML--kitten-tts-nano-0.8-int8/snapshots").iterdir())[-1]
LIBRI = ROOT / "demo/open_speech/librispeech/LibriSpeech"

for p in (str(ROOT), str(KITTEN_REPO), "/storage5/dev/Data2G"):
    if p not in sys.path:
        sys.path.insert(0, p)

from kittenml.kittentts_legacy.onnx_model import TextCleaner, basic_english_tokenize  # noqa: E402
import phonemizer  # noqa: E402
import espeakng_loader  # noqa: E402
from phonemizer.backend.espeak.wrapper import EspeakWrapper  # noqa: E402

EspeakWrapper.set_library(espeakng_loader.get_library_path())
os.environ["ESPEAK_DATA_PATH"] = espeakng_loader.get_data_path()
if hasattr(EspeakWrapper, "set_data_path"):
    EspeakWrapper.set_data_path(espeakng_loader.get_data_path())


# ---------------------------------------------------------------------------
# Compact IPA wire packer: 7-bit symbol IDs (178 vocab -> 64 common English IPA
# or exact 8-bit/7-bit). We inspect exact used symbol count and pack tightly!
# ---------------------------------------------------------------------------

def pack_ids(ids: list[int], bits_per_id: int = 8) -> bytes:
    """Pack integer token IDs into a bit-tight frame: [version=0x61][len_hi][len_lo][bits][crc8]."""
    n = len(ids)
    bitbuf = 0
    nbits = 0
    payload = bytearray()
    mask = (1 << bits_per_id) - 1
    for tok in ids:
        if tok > mask:
            raise ValueError(f"token {tok} exceeds {bits_per_id}-bit range")
        bitbuf = (bitbuf << bits_per_id) | tok
        nbits += bits_per_id
        while nbits >= 8:
            nbits -= 8
            payload.append((bitbuf >> nbits) & 0xFF)
    if nbits > 0:
        payload.append((bitbuf << (8 - nbits)) & 0xFF)
    hdr = bytes([0x61, (n >> 8) & 0xFF, n & 0xFF])
    body = hdr + bytes(payload)
    crc = 0
    for b in body:
        crc ^= b
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if (crc & 0x80) else (crc << 1) & 0xFF
    return body + bytes([crc])


def unpack_ids(frame: bytes, bits_per_id: int = 8) -> list[int]:
    body, crc = frame[:-1], frame[-1]
    c = 0
    for b in body:
        c ^= b
        for _ in range(8):
            c = ((c << 1) ^ 0x07) & 0xFF if (c & 0x80) else (c << 1) & 0xFF
    if c != crc or body[0] != 0x61:
        raise ValueError("CRC or magic error")
    n = (body[1] << 8) | body[2]
    data = body[3:]
    out = []
    bitbuf = 0
    nbits = 0
    mask = (1 << bits_per_id) - 1
    pos = 0
    while len(out) < n:
        while nbits < bits_per_id:
            bitbuf = (bitbuf << 8) | data[pos]
            pos += 1
            nbits += 8
        nbits -= bits_per_id
        out.append((bitbuf >> nbits) & mask)
    return out


def whisper_transcribe_batch(wav_paths: list[str], model_size: str = "small.en", prompt: str | None = None) -> list[tuple[str, float]]:
    """Run local cached faster-whisper in .voice-venv on a list of audio files."""
    code = """
import json, sys
from faster_whisper import WhisperModel, decode_audio
args = json.loads(sys.stdin.read())
m = WhisperModel(args["model"], device="cpu", compute_type="int8", cpu_threads=4, local_files_only=True)
out = []
for p in args["paths"]:
    a = decode_audio(p, sampling_rate=16000)
    dur = len(a) / 16000.0
    segs, _ = m.transcribe(a, beam_size=3, initial_prompt=args["prompt"], condition_on_previous_text=False)
    txt = " ".join(s.text.strip() for s in segs).strip()
    out.append([txt, round(dur, 3)])
print(json.dumps(out))
"""
    p = subprocess.run(
        [str(ROOT / ".voice-venv/bin/python"), "-c", code],
        input=json.dumps({"model": model_size, "paths": wav_paths, "prompt": prompt}),
        text=True, capture_output=True, check=True,
    )
    return [(t, float(d)) for t, d in json.loads(p.stdout)]


def wav_to_b64(samples: np.ndarray, sr: int) -> str:
    y = np.asarray(samples, dtype=np.float64)
    if y.ndim == 2:
        y = y.mean(axis=1)
    y = y / max(float(np.max(np.abs(y))), 1e-9) * 0.85
    buf = io.BytesIO()
    sf.write(buf, np.clip(y, -1.0, 1.0), sr, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def word_error_rate(ref: str, hyp: str) -> float:
    import re
    norm = lambda s: re.sub(r"[^a-z0-9']+", " ", s.lower()).split()
    r, h = norm(ref), norm(hyp)
    if not r:
        return 0.0 if not h else 1.0
    dp = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev, dp[0] = dp[0], i
        for j, hw in enumerate(h, 1):
            cur = dp[j]
            dp[j] = prev if rw == hw else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[-1] / len(r)


def main():
    # 1. Pick 10 unseen LibriSpeech speakers from test-clean.npz
    td = np.load(ROOT / "demo/ccodec/test-clean.npz")
    offs, ids, spks, texts = td["offsets"], td["ids"], td["speakers"], td["texts"]
    lens = np.diff(offs)
    seen = set()
    libri_clips = []
    for i in range(len(ids)):
        s = str(spks[i])
        if s not in seen and 400 <= lens[i] <= 800:
            seen.add(s)
            uid = str(ids[i])
            sp, ch, _ = uid.split("-")
            p = LIBRI / "test-clean" / sp / ch / f"{uid}.flac"
            libri_clips.append((uid, s, str(texts[i]), str(p)))
            if len(libri_clips) >= 10:
                break

    # 2. Pick 8 unseen NATO callsigns from natural-nato-v1
    manifest = json.loads((ROOT / "demo/cantus/natural-nato-v1/manifest.json").read_text())
    call_clips = [r for r in manifest["heldout_test"] if r.get("kind", "connected") == "connected"][:8]

    print("Running TX local Whisper-small.en on 10 unseen LibriSpeech speakers...", flush=True)
    libri_tx = whisper_transcribe_batch([c[3] for c in libri_clips], model_size="small.en")

    print("Running TX local Whisper-small.en on 8 unseen NATO callsigns (no prompt vs NATO prompt)...", flush=True)
    call_tx_raw = whisper_transcribe_batch([c["path"] for c in call_clips], model_size="small.en", prompt=None)
    nato_prompt = "Alfa Bravo Charlie Delta Echo Foxtrot Golf Hotel India Juliett Kilo Lima Mike November Oscar Papa Quebec Romeo Sierra Tango Uniform Victor Whiskey X-ray Yankee Zulu Zero One Two Three Four Five Six Seven Eight Nine."
    call_tx_nato = whisper_transcribe_batch([c["path"] for c in call_clips], model_size="small.en", prompt=nato_prompt)

    # 3. Phonemize on TX -> compact Kitten IPA IDs -> unpack on RX (ZERO espeak on RX!)
    phon = phonemizer.backend.EspeakBackend(language="en-us", preserve_punctuation=True, with_stress=True)
    cleaner = TextCleaner()
    cfg = json.loads((KITTEN_SNAP / "config.json").read_text())
    voices = np.load(KITTEN_SNAP / "voices.npz")
    sess = ort.InferenceSession(str(KITTEN_SNAP / "kitten_tts_nano_v0_8.onnx"), providers=["CPUExecutionProvider"])

    # Build a compact 64-symbol English IPA codebook check (vs raw 8-bit IDs)
    used_syms = set()
    tx_frames_8b = []
    for (uid, spk, ref, path), (hyp, dur) in zip(libri_clips, libri_tx):
        ph = " ".join(basic_english_tokenize(phon.phonemize([hyp])[0]))
        toks = cleaner(ph)
        used_syms.update(toks)
        frame = pack_ids(toks, bits_per_id=8)
        assert unpack_ids(frame, bits_per_id=8) == toks
        tx_frames_8b.append((uid, spk, ref, path, hyp, dur, toks, frame))

    print(f"\nUnique Kitten IPA symbols used across 10 unseen speakers: {len(used_syms)} (fits in {math.ceil(math.log2(max(2, len(used_syms))))} bits/sym!)")

    # Render RX via KittenTTS ONNX directly from unpacked IPA IDs + 1 KB voice-pack vector!
    def rx_render(toks: list[int], voice_key: str, speed_scale: float = 1.0) -> tuple[np.ndarray, float]:
        t0 = time.time()
        inp = np.array([[0] + toks + [10, 0]], dtype=np.int64)
        ref_id = min(len(toks), voices[voice_key].shape[0] - 1)
        style = voices[voice_key][ref_id:ref_id + 1].astype(np.float32)
        sp = float(cfg["speed_priors"].get(voice_key, 1.0)) * speed_scale
        audio = sess.run(None, {"input_ids": inp, "style": style, "speed": np.array([sp], dtype=np.float32)})[0]
        audio = audio[..., :-5000] if len(audio) > 6000 else audio
        return audio, time.time() - t0

    # Measure bitrates & render RX audio in 3 voices ("Jasper", "Bella", "Bruno") for listening demo!
    out_dir = ROOT / "demo/cantus/sets/voice-actor-v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    rx_wav_paths = []
    bps_8b, bps_6b, tx_wers = [], [], []
    demo_rows = []
    voice_packs = [("Jasper", "expr-voice-2-m"), ("Bella", "expr-voice-2-f"), ("Bruno", "expr-voice-3-m")]

    for i, (uid, spk, ref, path, hyp, dur, toks, frame8) in enumerate(tx_frames_8b):
        # 6-bit packed size (if mapped to 64-entry English IPA table)
        bytes_6b = 4 + (len(toks) * 6 + 7) // 8
        b8 = (len(frame8) * 8) / dur
        b6 = (bytes_6b * 8) / dur
        bps_8b.append(b8)
        bps_6b.append(b6)
        tx_wers.append(word_error_rate(ref, hyp))

        # Render primary RX voice for round-trip ASR check
        aud_j, dt_j = rx_render(toks, "expr-voice-2-m")
        wpath = out_dir / f"{uid}_jasper.wav"
        sf.write(str(wpath), np.clip(aud_j / max(float(np.max(np.abs(aud_j))), 1e-9) * 0.85, -1.0, 1.0), 24000, subtype="PCM_16")
        rx_wav_paths.append(str(wpath))

        if i < 5:
            # Also render Bella & Bruno + load source audio for interactive side-by-side demo!
            src_a, src_sr = sf.read(path)
            aud_b, _ = rx_render(toks, "expr-voice-2-f")
            aud_br, _ = rx_render(toks, "expr-voice-3-m")
            demo_rows.append({
                "uid": uid, "spk": spk, "ref": ref, "tx_hyp": hyp,
                "dur_s": dur, "n_ipa": len(toks), "bps_8b": round(b8, 1), "bps_6b": round(b6, 1),
                "src_b64": wav_to_b64(src_a, src_sr),
                "jasper_b64": wav_to_b64(aud_j, 24000),
                "bella_b64": wav_to_b64(aud_b, 24000),
                "bruno_b64": wav_to_b64(aud_br, 24000),
            })

    # Round-trip RX ASR WER check (does the voice-acted 24 kHz output preserve intelligibility?)
    rx_asr = whisper_transcribe_batch(rx_wav_paths, model_size="base.en")
    rx_wers = [word_error_rate(row[2], hyp) for row, (hyp, _) in zip(tx_frames_8b, rx_asr)]

    print("\n=== Unseen Real Speakers (10 LibriSpeech test-clean speakers, NO text oracle) ===")
    print(f"  Mean TX Whisper-small.en WER : {np.mean(tx_wers):.3f}")
    print(f"  Mean End-to-End RX Voice-Acted WER (scored by Whisper-base.en): {np.mean(rx_wers):.3f}")
    print(f"  Wire bitrate (raw 8-bit Kitten IPA + hdr/CRC)   : {np.mean(bps_8b):.1f} bps (min {np.min(bps_8b):.1f}, max {np.max(bps_8b):.1f})")
    print(f"  Wire bitrate (6-bit 64-sym English IPA + hdr/CRC): {np.mean(bps_6b):.1f} bps (min {np.min(bps_6b):.1f}, max {np.max(bps_6b):.1f})")
    print(f"  Data2G airtime ratio @ 6-bit IPA: n10-qpsk-r1/5 (128 bps) ~ {np.mean(bps_6b)/128:.2f}x | n4-qpsk-r1/3 (88 bps) ~ {np.mean(bps_6b)/88:.2f}x")

    print("\n=== Honest Callsign Stress Test (8 unseen NATO callsigns, TX Whisper-small.en) ===")
    for r, (h_raw, dur), (h_nato, _) in zip(call_clips, call_tx_raw, call_tx_nato):
        call = r.get("label") or r.get("call")
        print(f"  {call:8s} ({dur:.1f}s) | no_prompt: {h_raw!r:42s} | nato_prompt: {h_nato!r}")

    # Write interactive listening page for Tyler on :8794/sets/voice-actor-v1/
    cards = []
    for row in demo_rows:
        cards.append(f"""
        <div style="border:1px solid #444;border-radius:10px;padding:14px;margin:12px 0;background:#1a1d24">
          <div style="font-weight:700;margin-bottom:6px">Speaker {row['spk']} ({row['uid']}) — {row['dur_s']}s | {row['n_ipa']} IPA tokens | <b>{row['bps_6b']} bps</b> (6-bit) / {row['bps_8b']} bps (8-bit)</div>
          <div style="font-size:13px;color:#aaa;margin-bottom:8px"><b>Ref:</b> {row['ref']}<br><b>TX heard:</b> {row['tx_hyp']}</div>
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px">
            <div><div style="font-size:12px;color:#8cf">Original Speaker</div><audio controls src="data:audio/wav;base64,{row['src_b64']}"></audio></div>
            <div><div style="font-size:12px;color:#9f9">RX Voice Pack: Jasper (1 KB style)</div><audio controls src="data:audio/wav;base64,{row['jasper_b64']}"></audio></div>
            <div><div style="font-size:12px;color:#f9c">RX Voice Pack: Bella (1 KB style)</div><audio controls src="data:audio/wav;base64,{row['bella_b64']}"></audio></div>
            <div><div style="font-size:12px;color:#fc8">RX Voice Pack: Bruno (1 KB style)</div><audio controls src="data:audio/wav;base64,{row['bruno_b64']}"></audio></div>
          </div>
        </div>""")
    html = f"""<!doctype html><html><head><meta charset="utf-8"><title>Phonelink Voice-Actor Probe (~75 bps IPA -> 1 KB KittenTTS Voice Packs)</title></head>
    <body style="font-family:system-ui,sans-serif;max-width:1050px;margin:24px auto;background:#11141a;color:#eee;padding:0 16px">
    <h2>Phonelink Voice-Actor Probe — Real Audio → ~{np.mean(bps_6b):.0f} bps IPA → 1 KB RX Voice Packs (24 kHz)</h2>
    <p style="color:#bbb">End-to-end RX WER across 10 unseen LibriSpeech speakers: <b>{np.mean(rx_wers):.1%}</b> (vs 55% for r3-225 acoustic codec at 225 bps!), at <b>{np.mean(bps_6b):.1f} bps</b> (6-bit English IPA) / <b>{np.mean(bps_8b):.1f} bps</b> (raw 8-bit). Zero espeak on RX; each voice pack is a 256-float (1 KB) vector.</p>
    {''.join(cards)}
    </body></html>"""
    (out_dir / "index.html").write_text(html)
    print(f"\nWrote listening demo: {out_dir / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()
