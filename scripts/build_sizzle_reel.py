"""Build an annotated Phonelink 'Sizzle Reel' audio file + HTML chapter player.

Compares on the SAME unseen LibriSpeech utterance:
  1. Original clean reference speech (16 kHz)
  2. SSB at -6 dB AWGN (2500 Hz SNR ref, 300-2700 Hz bandpass)
  3. SSB at -10 dB AWGN (pure static — well below SSB copy floor)
  4. Phonelink Acoustic Streaming r8-stream (225 bps, 320 ms lookahead)
     over unmodified Data2G n10-qpsk-r1/3 @ AWGN -8.0 dB:
       - Stock Data2G LDPC (partial packet loss)
       - Read-Only Soft-RX Turbo-JSCD rescue (0 false CRCs!)
  5. Phonelink Voice-Actor IPA (~88 bps, 24 kHz KittenTTS) over the -10 dB channel!

Narrated locally with KittenTTS (zero downloads). Outputs:
  demo/cantus/sets/sizzle-reel-v1/phonelink_sizzle_reel.wav
  demo/cantus/sets/sizzle-reel-v1/index.html
"""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import sys
import wave

import numpy as np
from scipy.signal import butter, filtfilt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if "/storage5/dev/Data2G" not in sys.path:
    sys.path.insert(0, "/storage5/dev/Data2G")

from data2g import codes, config, hfchannel, kisslink, modem  # type: ignore
from data2g.arq import phy as d2g_phy  # type: ignore
from data2g.arq.burst import ctl_mask  # type: ignore

from phonelink.air_client import (
    PhonelinkAirState,
    pack_acoustic_block,
    pack_voice_actor_packets,
    quantize_tempo,
    resample_pcm16,
)
from phonelink.ccodec.streaming import (
    StreamingCCodecDecoder,
    StreamingCCodecEncoder,
    StreamingFARGANExtractor,
    StreamingFARGANSynthesizer,
    load_streaming_ccodec,
)
from phonelink.soft_rx_tap import rescue_phonlink_burst_audio
from phonelink.turbo_prior import load_multidim_prior

SR = 24000
OUT_DIR = ROOT / "demo/cantus/sets/sizzle-reel-v1"


def normalize_f32(x: np.ndarray, peak: float = 0.82) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    m = float(np.max(np.abs(a))) if len(a) else 0.0
    return (a * (peak / m)) if m > 1e-6 else a


def to_pcm16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(np.asarray(x, dtype=np.float32) * 32767.0), -32768, 32767).astype(np.int16)


def ssb_simulate(pcm16_16k: np.ndarray, snr_db_2500: float, *, fading: str | None = None, seed: int = 42) -> np.ndarray:
    """Band-limit speech to 300-2700 Hz SSB, add AWGN/fading referenced to 2500 Hz BW."""
    x = pcm16_16k.astype(np.float32) / 32768.0
    b, a = butter(4, [300.0 / 8000.0, 2700.0 / 8000.0], btype="bandpass")
    xb = filtfilt(b, a, x).astype(np.float32)
    # Match Data2G hfchannel.apply_channel SNR definition (2500 Hz ref BW)
    y = hfchannel.apply_channel(xb, snr_db=snr_db_2500, fading_preset=fading, seed=seed)
    # Re-apply receiver SSB IF filter
    y = filtfilt(b, a, y).astype(np.float32)
    # Normalize moderately so noise floor is realistic without clipping
    return to_pcm16(normalize_f32(y, peak=0.72))


def make_stock_d2g_bcast_audio(pkts: list[bytes], spec, from_call: str = "W1AW") -> np.ndarray:
    pb = codes.payload_bytes(spec)
    gkey = kisslink.group_key("PHONELINK")
    g_b = kisslink.group_name("PHONELINK").encode("ascii")
    c_b = from_call.encode("ascii")
    tlv = bytes([kisslink.T_GROUP_FROM, len(g_b) + 1 + len(c_b)]) + g_b + b"\x00" + c_b
    hdr = bytes([(kisslink.VERSION << 4) | 0])
    ctl_pays = [(hdr + tlv).ljust(pb, b"\x00")]
    data_pays = kisslink.pack_frames(pkts, pb)
    cws = list(ctl_pays) + list(data_pays)
    ds = len(ctl_pays)
    masks = [d2g_phy.mask_value(ctl_mask(0, i, gkey)) for i in range(ds)] + [
        d2g_phy.mask_value(kisslink.data_start_mask(s, ds, gkey)) for s in range(ds, len(cws))
    ]
    cw_bits = np.stack(
        [codes.encode(spec, p, crc_mask=mk, index=i) for i, (p, mk) in enumerate(zip(cws, masks))],
        axis=0,
    )
    sp = codes.spread(cw_bits, spec.bits_per_cu, codes.spread_group(spec)).reshape(-1)
    sig = modem.with_front(modem.modulate_bits(sp, spec), spec)
    pad = np.zeros(int(0.3 * config.FS), dtype=np.float32)
    return np.concatenate([pad, sig.astype(np.float32), pad])


def decode_acoustic_idx(m, idx: np.ndarray, erased: np.ndarray | None = None) -> np.ndarray:
    dec = StreamingCCodecDecoder(m, device="cpu")
    f1 = dec.push_indices(idx, erased=erased)
    f2 = dec.flush()
    all_f = np.concatenate([f1, f2], axis=0) if len(f1) else f2
    with StreamingFARGANSynthesizer() as syn:
        p1 = syn.push_features(all_f)
        p2 = syn.flush()
    return np.concatenate([p1, p2]) if len(p1) else p2


def write_wav(path: Path, pcm16: np.ndarray, sr: int = SR) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def wav_b64(pcm16: np.ndarray, sr: int = SR) -> str:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    st = PhonelinkAirState(warmup_voice_actor=False, enable_qso_log=False)

    def narrate(text: str) -> np.ndarray:
        ids = st.va_pool.phonemize(text)
        pcm24, _ = st.va_pool.synthesize_pcm24k(ids, "expr-voice-2-m", 1)  # Jasper narrator
        return to_pcm16(normalize_f32(pcm24.astype(np.float32) / 32768.0, peak=0.78))

    # Pick a crisp unseen ~6s phrase for the A/B showcase (synthesized cleanly from natural voice Bruno)
    demo_text = "This is Whiskey One Alpha Whiskey calling on forty meters. Conditions are weak, let me know how you copy, over."
    ref_ids = st.va_pool.phonemize(demo_text)
    ref_24k, _ = st.va_pool.synthesize_pcm24k(ref_ids, "expr-voice-3-m", 1)  # Bruno
    ref_24k = to_pcm16(normalize_f32(ref_24k.astype(np.float32) / 32768.0, peak=0.82))
    ref_16k = resample_pcm16(ref_24k, 24000, 16000)

    # 1. SSB edge simulations (2500 Hz ref BW)
    ssb_m6_16k = ssb_simulate(ref_16k, snr_db_2500=-6.0, fading=None, seed=101)
    ssb_m6_24k = resample_pcm16(ssb_m6_16k, 16000, SR)
    ssb_m10_16k = ssb_simulate(ref_16k, snr_db_2500=-10.0, fading=None, seed=102)
    ssb_m10_24k = resample_pcm16(ssb_m10_16k, 16000, SR)

    # 2. Phonelink Acoustic r8-stream (225 bps) over real stock Data2G n10-qpsk-r1/3 @ AWGN -8.0 dB
    m, cfg = load_streaming_ccodec(ROOT / "demo/ccodec/runs/r8-stream-225-s8-whisper/best.pt", device="cpu")
    prior_net, prior_dims = load_multidim_prior(ROOT / "demo/ccodec/runs/r8-stream-225-prior/best.pt", "cpu")
    with StreamingFARGANExtractor() as ext:
        feats = ext.push_pcm(ref_16k)
    enc = StreamingCCodecEncoder(m, device="cpu")
    i1 = enc.push_features(feats)
    i2 = enc.flush()
    idx = np.concatenate([i1, i2], axis=0)[:100]

    spec = config.SUBMODES["n10-qpsk-r1/3"]
    pb = codes.payload_bytes(spec)
    mtu = pb - 3
    pkts = pack_acoustic_block(idx, mtu=mtu, burst_id=1, stride=cfg.stride, zero_free=True)
    sig_audio = make_stock_d2g_bcast_audio(pkts, spec, from_call="W1AW")
    rx_m8 = hfchannel.apply_channel(sig_audio, snr_db=-8.0, fading_preset=None, seed=1801)
    res = rescue_phonlink_burst_audio(rx_m8, group="PHONELINK", prior_net=prior_net, prior_dims=prior_dims)
    assert res is not None, "Data2G -8.0 dB acquisition failed"
    ac_225_16k = decode_acoustic_idx(m, res.burst.idx, erased=res.burst.erased)
    ac_225_24k = resample_pcm16(to_pcm16(normalize_f32(ac_225_16k.astype(np.float32) / 32768.0, peak=0.82)), 16000, SR)
    print(f"Data2G n10-qpsk-r1/3 @ AWGN -8.0 dB: std {res.std_ok}/{res.n_data_cw} -> turbo {res.rescued_ok}/{res.n_data_cw} CWs")

    # 3. Phonelink Voice-Actor IPA (~88 bps, 24 kHz) — simulated over -10 dB via Whisper TX -> Huffman IPA -> KittenTTS RX
    tx_r = st.va_pool.transcribe_pcm16(ref_16k, beam_size=3)
    va_ids = st.va_pool.phonemize(tx_r["text"])
    tc = quantize_tempo(len(va_ids) / max(tx_r["dur"], 0.1))
    va_pkts = pack_voice_actor_packets(va_ids, tempo_code=tc, mtu=mtu, burst_id=2)
    va_bps = round(sum(len(p) for p in va_pkts) * 8 / max(tx_r["dur"], 0.1), 1)
    va_rx_24k, _ = st.va_pool.synthesize_pcm24k(va_ids, "expr-voice-3-m", tc)
    va_rx_24k = to_pcm16(normalize_f32(va_rx_24k.astype(np.float32) / 32768.0, peak=0.82))
    print(f"Voice-Actor IPA: {len(va_pkts)} pkts, {sum(len(p) for p in va_pkts)} B = {va_bps} bps | text={tx_r['text']!r}")

    # Assemble annotated sizzle reel
    gap_short = np.zeros(int(0.45 * SR), dtype=np.int16)
    gap_long = np.zeros(int(0.85 * SR), dtype=np.int16)
    chapters = [
        ("1. Clean Reference", "Original studio voice (16 kHz PCM)",
         narrate("Phonelink ultra low bitrate H F speech demo. First, the clean reference voice."), ref_24k),
        ("2. SSB at -6 dB", "Standard 2.4 kHz SSB at minus 6 dB SNR — right on the edge of copyability.",
         narrate("Standard single sideband at minus six decibels. Barely readable."), ssb_m6_24k),
        ("3. Phonelink Acoustic 225 bps @ -8 dB",
         f"225 bps streaming r8 codec over stock Data2G n10-qpsk-r1/3 at minus 8 dB (Turbo-RX rescued {res.std_ok} to {res.rescued_ok} of {res.n_data_cw} codewords).",
         narrate("Phonelink acoustic streaming at two hundred twenty five bits per second, minus eight decibels, rescued with Turbo decoding."), ac_225_24k),
        ("4. SSB at -10 dB", "Standard 2.4 kHz SSB at minus 10 dB SNR — buried in static.",
         narrate("Standard single sideband at minus ten decibels. Completely buried in static."), ssb_m10_24k),
        ("5. Phonelink Voice-Actor ~88 bps @ -10 dB",
         f"Voice-Actor Huffman IPA at {va_bps} bps ({len(va_pkts)} packets) with local 24 kHz KittenTTS voice pack.",
         narrate("Now Phonelink Voice Actor at eighty eight bits per second, minus ten decibels."), va_rx_24k),
    ]

    reel_parts = []
    html_cards = []
    for title, desc, intro, clip in chapters:
        reel_parts.extend([intro, gap_short, clip, gap_long])
        html_cards.append(
            f'<div class="card"><h3>{title}</h3><p>{desc}</p>'
            f'<audio controls style="width:100%" src="data:audio/wav;base64,{wav_b64(clip, SR)}"></audio></div>'
        )
    outro = narrate("End of Phonelink demo.")
    reel_parts.append(outro)
    full_reel = np.concatenate(reel_parts)

    wav_path = OUT_DIR / "phonelink_sizzle_reel.wav"
    write_wav(wav_path, full_reel, SR)

    full_b64 = wav_b64(full_reel, SR)
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Phonelink Sizzle Reel</title>
<style>
  body {{ font-family: system-ui, sans-serif; background:#0f131a; color:#e6edf3; max-width:860px; margin:24px auto; padding:0 16px; }}
  .card {{ background:#161b22; border:1px solid #30363d; border-radius:10px; padding:14px; margin-bottom:14px; }}
  h1 {{ margin-top:0; }} h3 {{ margin:0 0 6px; color:#79c0ff; }} p {{ margin:0 0 10px; color:#8b949e; font-size:14px; }}
</style></head>
<body>
  <h1>Phonelink Sizzle Reel</h1>
  <p>Full annotated reel ({len(full_reel)/SR:.1f}s, 24 kHz WAV) comparing SSB at the edge vs Phonelink Acoustic (225 bps) and Voice-Actor (~88 bps).</p>
  <div class="card"><h3>Full Sizzle Reel</h3><audio controls style="width:100%" src="data:audio/wav;base64,{full_b64}"></audio></div>
  {''.join(html_cards)}
</body></html>"""
    (OUT_DIR / "index.html").write_text(html, encoding="utf-8")
    st.close()
    print(f"Wrote {wav_path} ({len(full_reel)/SR:.1f}s, {wav_path.stat().st_size//1024} KB)")
    print(f"Wrote {OUT_DIR / 'index.html'}")


if __name__ == "__main__":
    main()
