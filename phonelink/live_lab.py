"""Interactive Live Voice Lab for the Phonelink Workbench (`/live-lab`).

Provides a fast local browser UI to audition the new Voice-Actor models
(Direct-IPA CTC + Whisper IPA + 0x64 Bigram Arithmetic vs 0x62 Huffman) and
acoustic streaming codecs with:
  - Local KittenTTS text-to-speech input (any voice pack)
  - Live encoding -> packet-loss / SNR simulation -> streaming decode
  - Real-time interactive sliders for Packet Loss % and SNR (dB)
"""
from __future__ import annotations

import base64
import io
import time
import wave
import numpy as np

from .air_client import (
    KITTEN_VOICES,
    pcm16_to_wav_b64,
    resample_pcm16,
    voice_actor_available,
    voice_actor_ctc_available,
)
from .air_proto import (
    BurstReassembler,
    MAGIC_ACOUSTIC_ZFREE,
    pack_acoustic_block,
    pack_ipa_inner,
    pack_ipa_inner_v2,
    pack_voice_actor_packets,
    quantize_tempo,
    unpack_acoustic_packets,
    unpack_ipa_inner,
    unpack_ipa_inner_v2,
)


def _apply_rf_noise(pcm_16k: np.ndarray, snr_db: float, seed: int = 42) -> np.ndarray:
    """Apply band-limited (300-3000 Hz) shack/RF AWGN at the requested SNR (dB)."""
    x = pcm_16k.astype(np.float32) / 32768.0
    if len(x) == 0 or snr_db >= 20.0:
        return pcm_16k
    rng = np.random.default_rng(seed)
    n = len(x)
    noise = rng.standard_normal(n).astype(np.float32)
    sig_p = float(np.mean(x * x)) + 1e-12
    noi_p = float(np.mean(noise * noise)) + 1e-12
    gain = np.sqrt(sig_p / (noi_p * (10.0 ** (snr_db / 10.0))))
    y = np.clip(x + gain * noise, -1.0, 1.0)
    return np.round(y * 32767.0).astype(np.int16)


def _snr_to_loss_prob(snr_db: float) -> float:
    """Approximate Data2G n10-qpsk-r1/5 CW erasure curve for interactive slider feedback."""
    if snr_db >= 0.0:
        return 0.0
    if snr_db <= -14.0:
        return 0.95
    # Smooth sigmoid centered around -9.5 dB
    return float(1.0 / (1.0 + np.exp((snr_db + 9.5) * 0.85)))


def _run_real_data2g_frames(
    frames: list[bytes],
    *,
    mode_name: str,
    channel: str,
    snr_db: float,
    seed: int = 42,
    repeats: int = 1,
) -> dict:
    """Modulate, pass through Data2G HF channel, and soft-decode each codeword.

    Leaves Data2G 100% read-only. Returns actual acquired status, per-frame
    CRC pass mask, demodulated codeword counts, and exact modem airtime.
    """
    import math
    import sys
    from .paths import find_data2g_root

    d2g_root = find_data2g_root()
    if d2g_root is not None and str(d2g_root) not in sys.path:
        sys.path.insert(0, str(d2g_root))
    from data2g import codes, config, hfchannel, modem  # type: ignore
    from data2g.waveform.sync import SyncError  # type: ignore

    spec = config.SUBMODES[mode_name]
    pb = codes.payload_bytes(spec)
    preset = None
    if channel != "awgn":
        preset = hfchannel.FADING_PRESETS.get(channel) or hfchannel.ITU_PRESETS.get(channel)

    # Pack each packet into 1 codeword (padded to pb) so 1 lost CW = 1 lost packet
    data_pays = [f[:pb].ljust(pb, b"\x00") for f in frames]
    n_data = len(data_pays)
    n_cw = n_data + 1
    air_1 = float(modem.burst_seconds(spec, n_cw))

    soft_acc = None
    acq_any = False
    for rep in range(max(1, int(repeats))):
        s_rep = int(seed) + rep * 1009
        rng = np.random.default_rng([s_rep, n_cw])
        ctrl_pay = rng.bytes(pb)
        cfo = float(rng.uniform(-50.0, 50.0))
        x = modem.modulate([ctrl_pay] + data_pays, spec)
        x = np.concatenate([np.zeros(config.FS // 2), x, np.zeros(config.FS)])
        y = hfchannel.apply_channel(
            x, snr_db=float(snr_db), freq_offset_hz=cfo, ppm=20.0,
            fading_preset=preset, seed=s_rep,
        )
        try:
            r = modem.receive(y)
            if r["spec"].name == spec.name and r["n_cw"] == n_cw:
                acq_any = True
                sd = modem.burst_soft(r)[1:]  # (n_data, coded_bits)
                soft_acc = sd.copy() if soft_acc is None else (soft_acc + sd)
        except SyncError:
            pass

    if not acq_any or soft_acc is None:
        return {
            "acquired": False,
            "ok_mask": [False] * n_data,
            "cw_ok": 0,
            "cw_total": n_data,
            "airtime_s": round(air_1 * max(1, int(repeats)), 2),
            "mode": mode_name,
            "channel": channel,
            "snr_db": snr_db,
            "seed": seed,
            "repeats": repeats,
        }

    decoded = codes.decode_many(spec, soft_acc, index=np.arange(1, n_data + 1))
    ok_mask = [bool(ok and got == sent) for (got, ok), sent in zip(decoded, data_pays)]
    return {
        "acquired": True,
        "ok_mask": ok_mask,
        "cw_ok": sum(ok_mask),
        "cw_total": n_data,
        "airtime_s": round(air_1 * max(1, int(repeats)), 2),
        "mode": mode_name,
        "channel": channel,
        "snr_db": snr_db,
        "seed": seed,
        "repeats": repeats,
    }


def _pcm16_to_wav_bytes_local(pcm: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(np.asarray(pcm, dtype=np.int16).tobytes())
    return buf.getvalue()


class LiveLabService:
    """Lazy wrapper around PhonelinkAirState for interactive workbench testing."""

    def __init__(self):
        self._state = None

    def _get_state(self):
        if self._state is None:
            from .air_client import PhonelinkAirState
            self._state = PhonelinkAirState(warmup_voice_actor=False, enable_qso_log=False)
        return self._state

    def status(self) -> dict:
        codecs = []
        if voice_actor_ctc_available():
            codecs.append({"id": "voice_actor_ctc", "label": "Voice-Actor Direct IPA CTC (~224x RT, zero Whisper)"})
        if voice_actor_available():
            codecs.append({"id": "voice_actor", "label": "Voice-Actor Whisper IPA (best clean WER)"})
        st = self._get_state()
        for k in sorted(st.codec_by_key.keys()):
            codecs.append({"id": k, "label": f"Acoustic {k} (streaming Conformer + FARGAN)"})
        return {
            "codecs": codecs,
            "voices": list(KITTEN_VOICES.keys()),
            "wire_formats": [
                {"id": "v3_neural", "label": "0x65 TinyIPALM Neural (~2.48 b/sym, -58%)"},
                {"id": "v2_bigram", "label": "0x64 Bigram Arithmetic (~3.65 b/sym, -37%)"},
                {"id": "v1_huffman", "label": "0x62 Legacy Static Huffman (~5.84 b/sym)"},
            ],
        }

    def run(self, payload: dict) -> dict:
        text = str(payload.get("text", "")).strip()
        if not text:
            raise ValueError("Enter a phrase to synthesize.")
        codec = str(payload.get("codec", "voice_actor_ctc"))
        voice = str(payload.get("voice", "Jasper"))
        wire_fmt = str(payload.get("wire_fmt", "v2_bigram"))
        loss_pct = max(0.0, min(90.0, float(payload.get("loss_pct", 0.0))))
        snr_db = max(-20.0, min(20.0, float(payload.get("snr_db", 15.0))))
        seed = int(payload.get("seed", 42))
        sim_mode = str(payload.get("sim_mode", "fast"))
        rf_channel = str(payload.get("rf_channel", "mpp"))
        d2g_mode = str(payload.get("d2g_mode", "n10-qpsk-r1/5"))
        repeats = max(1, min(3, int(payload.get("repeats", 1))))
        vkey = KITTEN_VOICES.get(voice, "expr-voice-2-m")

        st = self._get_state()
        t0 = time.perf_counter()

        # 1. Synthesize source TTS via local KittenTTS (24 kHz)
        src_ids = st.va_pool.phonemize(text)
        src_pcm24k, sr24 = st.va_pool.synthesize_pcm24k(src_ids, vkey, 1)
        src_pcm16k = resample_pcm16(src_pcm24k, sr24, 16000)
        dur_s = max(len(src_pcm16k) / 16000.0, 0.1)
        src_b64 = pcm16_to_wav_b64(src_pcm24k, sr24)

        # 2. Keep mic/TTS audio clean going into the encoder; Channel SNR applies to the RF transmit path.
        tx_in16k = src_pcm16k
        tx_b64 = pcm16_to_wav_b64(tx_in16k, 16000)

        # RF transmit path erasure probability from explicit loss slider + SNR curve
        snr_loss = _snr_to_loss_prob(snr_db) if snr_db < 0 else 0.0
        eff_loss = max(loss_pct / 100.0, snr_loss)
        rng = np.random.default_rng(seed + 101)
        t_enc = time.perf_counter()

        if codec in ("voice_actor_ctc", "voice_actor"):
            if codec == "voice_actor_ctc":
                ipa_ids, tc = st._encode_ipa_ctc_pcm16(tx_in16k)
                tx_text = "(direct IPA CTC)"
            else:
                tx_r = st.va_pool.transcribe_pcm16(tx_in16k, beam_size=3)
                tx_text = str(tx_r.get("text", "")).strip()
                ipa_ids = st.va_pool.phonemize(tx_text) if tx_text else []
                tc = quantize_tempo(len(ipa_ids) / dur_s) if ipa_ids else 1

            if not ipa_ids:
                return {
                    "ok": True,
                    "dropped": True,
                    "reason": "No speech phonemes detected in input audio.",
                    "src_wav_b64": src_b64,
                    "tx_wav_b64": tx_b64,
                    "rx_wav_b64": None,
                    "dur_s": round(dur_s, 2),
                }

            if wire_fmt == "v3_neural":
                from pathlib import Path
                from .ipa_neural_coder import NeuralIPACoder
                from .air_proto import MAGIC_VOICE_ACTOR
                import math
                if not hasattr(self, "_neural_coder"):
                    self._neural_coder = NeuralIPACoder(Path(__file__).resolve().parent.parent / "demo/ccodec/runs/ipa-lm-tiny/best.pt")
                inner = self._neural_coder.encode(ipa_ids, tempo_code=tc)
                chunk_cap = 33
                n_segs = max(1, int(math.ceil(len(inner) / chunk_cap)))
                pkts = [bytes([MAGIC_VOICE_ACTOR, 7, i, n_segs]) + inner[i * chunk_cap:(i + 1) * chunk_cap] for i in range(n_segs)]
            else:
                v2 = (wire_fmt == "v2_bigram")
                inner = pack_ipa_inner_v2(ipa_ids, tempo_code=tc) if v2 else pack_ipa_inner(ipa_ids, tempo_code=tc)
                pkts = pack_voice_actor_packets(ipa_ids, tempo_code=tc, mtu=37, burst_id=7, v2_bigram=v2)
            enc_ms = round((time.perf_counter() - t_enc) * 1000.0, 1)

            # Packet erasure simulation (50-FSK JSCD, real Data2G HF, Deep-DV M-FSK, OR fast curve)
            rf_info = None
            if sim_mode == "fsk50_jscd":
                from .fsk50_jscd import FSK50JSCDModem
                if not hasattr(self, "_fsk50"):
                    self._fsk50 = FSK50JSCDModem()
                fr = self._fsk50.tx_rx(
                    ipa_ids, sym_dur_s=0.120, guard_s=0.013,
                    channel=rf_channel, snr_db=snr_db, repeats=repeats, seed=seed,
                )
                t_dec = time.perf_counter()
                rx_pcm24k, _ = st.va_pool.synthesize_pcm24k(fr["ipa_ids"], vkey, tc)
                dec_ms = round((time.perf_counter() - t_dec) * 1000.0, 1)
                return {
                    "ok": True,
                    "dropped": False,
                    "src_wav_b64": src_b64,
                    "tx_wav_b64": tx_b64,
                    "rx_wav_b64": pcm16_to_wav_b64(rx_pcm24k, 24000),
                    "codec": codec,
                    "wire_fmt": "50fsk_jscd",
                    "tx_text": f"50-FSK JSCD: hard SER {fr['hard_ser']*100:.1f}% -> JSCD SER {fr['jscd_ser']*100:.1f}%",
                    "ipa_syms": fr["n_syms"],
                    "wire_bytes": fr["n_syms"],
                    "wire_bps": round(fr["n_syms"] * 5.64 / dur_s, 1),
                    "bits_per_sym": round(fr["jscd_ser"] * 100.0, 1),
                    "pkts_sent": fr["n_syms"],
                    "pkts_rx": fr["n_syms"],
                    "eff_loss_pct": round(fr["jscd_ser"] * 100.0, 1),
                    "airtime_s": fr["airtime_s"],
                    "sim_mode": sim_mode,
                    "enc_ms": enc_ms,
                    "decode_ms": dec_ms,
                    "dur_s": round(dur_s, 2),
                    "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                }
            if sim_mode in ("mfsk64", "mfsk16"):
                from .mfsk_dv import tx_rx_mfsk
                if sim_mode == "mfsk64":
                    mr = tx_rx_mfsk(inner, M=64, sym_dur_s=0.150, snr_db_2500=snr_db, repeats=repeats, fec=True, seed=seed)
                else:
                    mr = tx_rx_mfsk(inner, M=16, sym_dur_s=0.100, snr_db_2500=snr_db, repeats=repeats, fec=True, seed=seed)
                rf_info = {
                    "acquired": True,
                    "ok_mask": [mr["ok"]],
                    "cw_ok": int(mr["ok"]),
                    "cw_total": 1,
                    "airtime_s": mr["airtime_s"],
                    "ber": mr["ber"],
                    "bw_hz": mr["bw_hz"],
                }
                kept = pkts if mr["ok"] else []
            elif sim_mode == "data2g":
                rf_info = _run_real_data2g_frames(
                    pkts, mode_name=d2g_mode, channel=rf_channel,
                    snr_db=snr_db, seed=seed, repeats=repeats,
                )
                kept = [p for p, ok in zip(pkts, rf_info["ok_mask"]) if ok]
            else:
                kept = [p for p in pkts if rng.random() >= eff_loss]
            t_dec = time.perf_counter()
            if len(kept) < len(pkts):
                why = (
                    f"Deep-DV {sim_mode.upper()} {snr_db:+.0f} dB: "
                    f"CRC failed (BER={rf_info['ber']:.4f}, BW={rf_info['bw_hz']} Hz, {rf_info['airtime_s']}s air)."
                    if sim_mode in ("mfsk64", "mfsk16") else
                    (
                        f"Real Data2G {d2g_mode} {rf_channel} {snr_db:+.0f} dB: "
                        f"{'acq OK' if rf_info['acquired'] else 'sync missed'}, "
                        f"{rf_info['cw_ok']}/{rf_info['cw_total']} CWs passed CRC ({rf_info['airtime_s']}s air)."
                        if rf_info is not None else
                        f"Packet loss ({len(kept)}/{len(pkts)} segments arrived; {codec} needs all segments unless Chase-combined)."
                    )
                )
                return {
                    "ok": True,
                    "dropped": True,
                    "reason": why,
                    "src_wav_b64": src_b64,
                    "tx_wav_b64": tx_b64,
                    "rx_wav_b64": None,
                    "codec": codec,
                    "wire_fmt": wire_fmt,
                    "tx_text": tx_text,
                    "ipa_syms": len(ipa_ids),
                    "wire_bytes": len(inner),
                    "wire_bps": round(len(inner) * 8.0 / dur_s, 1),
                    "bits_per_sym": round(len(inner) * 8.0 / max(len(ipa_ids), 1), 3),
                    "pkts_sent": len(pkts),
                    "pkts_rx": len(kept),
                    "eff_loss_pct": round(100.0 * (1.0 - len(kept) / max(len(pkts), 1)), 1) if rf_info else round(eff_loss * 100.0, 1),
                    "airtime_s": rf_info["airtime_s"] if rf_info else None,
                    "sim_mode": sim_mode,
                    "enc_ms": enc_ms,
                    "decode_ms": 0.0,
                    "dur_s": round(dur_s, 2),
                }

            if wire_fmt == "v3_neural":
                dec_ids, dec_tc = self._neural_coder.decode(inner)
            else:
                dec_ids, dec_tc = unpack_ipa_inner_v2(inner) if wire_fmt == "v2_bigram" else unpack_ipa_inner(inner)
            rx_pcm24k, _ = st.va_pool.synthesize_pcm24k(dec_ids, vkey, dec_tc)
            dec_ms = round((time.perf_counter() - t_dec) * 1000.0, 1)
            return {
                "ok": True,
                "dropped": False,
                "src_wav_b64": src_b64,
                "tx_wav_b64": tx_b64,
                "rx_wav_b64": pcm16_to_wav_b64(rx_pcm24k, 24000),
                "codec": codec,
                "wire_fmt": wire_fmt,
                "tx_text": tx_text,
                "ipa_syms": len(ipa_ids),
                "wire_bytes": len(inner),
                "wire_bps": round(len(inner) * 8.0 / dur_s, 1),
                "bits_per_sym": round(len(inner) * 8.0 / max(len(ipa_ids), 1), 3),
                "pkts_sent": len(pkts),
                "pkts_rx": len(kept),
                "eff_loss_pct": round(100.0 * (1.0 - len(kept) / max(len(pkts), 1)), 1) if rf_info else round(eff_loss * 100.0, 1),
                "airtime_s": rf_info["airtime_s"] if rf_info else None,
                "sim_mode": sim_mode,
                "enc_ms": enc_ms,
                "decode_ms": dec_ms,
                "dur_s": round(dur_s, 2),
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

        # Acoustic streaming codecs (r8_225 / r9_150)
        entry = st.codec_by_key.get(codec)
        if entry is None:
            raise ValueError(f"Codec {codec!r} not available")
        from .ccodec.streaming import StreamingCCodecDecoder, StreamingCCodecEncoder
        from .audio_io import StreamingFARGANExtractor, StreamingFARGANSynthesizer

        m, cfg = entry
        with StreamingFARGANExtractor() as ext:
            feats = ext.push_pcm(tx_in16k)
        enc = StreamingCCodecEncoder(m, device="cpu")
        i1 = enc.push_features(feats)
        i2 = enc.flush()
        idx = np.concatenate([i1, i2], axis=0) if len(i1) else i2
        pkts = pack_acoustic_block(idx[:120], mtu=37, burst_id=1, stride=cfg.stride, zero_free=True)
        enc_ms = round((time.perf_counter() - t_enc) * 1000.0, 1)
        wb = sum(len(p) for p in pkts)

        kept = [p for p in pkts if rng.random() >= eff_loss]
        if not kept:
            return {
                "ok": True,
                "dropped": True,
                "reason": f"All {len(pkts)} acoustic packets lost.",
                "src_wav_b64": src_b64,
                "tx_wav_b64": tx_b64,
                "rx_wav_b64": None,
                "codec": codec,
                "wire_bytes": wb,
                "pkts_sent": len(pkts),
                "pkts_rx": 0,
                "dur_s": round(dur_s, 2),
            }
        burst = unpack_acoustic_packets(kept)
        t_dec = time.perf_counter()
        dec = StreamingCCodecDecoder(m, device="cpu")
        f1 = dec.push_indices(burst.idx, erased=burst.erased)
        f2 = dec.flush()
        all_f = np.concatenate([f1, f2], axis=0) if len(f1) else f2
        with StreamingFARGANSynthesizer() as syn:
            p1 = syn.push_features(all_f)
            p2 = syn.flush()
        rx_pcm = np.concatenate([p1, p2]) if len(p1) else p2
        dec_ms = round((time.perf_counter() - t_dec) * 1000.0, 1)
        return {
            "ok": True,
            "dropped": False,
            "src_wav_b64": src_b64,
            "tx_wav_b64": tx_b64,
            "rx_wav_b64": pcm16_to_wav_b64(rx_pcm, 16000),
            "codec": codec,
            "wire_fmt": "0xA3_zfree",
            "tx_text": "(acoustic FSQ stream)",
            "ipa_syms": int(len(idx)),
            "wire_bytes": wb,
            "wire_bps": round(wb * 8.0 / dur_s, 1),
            "bits_per_sym": round(wb * 8.0 / max(len(idx), 1), 2),
            "pkts_sent": len(pkts),
            "pkts_rx": len(kept),
            "eff_loss_pct": round(eff_loss * 100.0, 1),
            "enc_ms": enc_ms,
            "decode_ms": dec_ms,
            "dur_s": round(dur_s, 2),
            "total_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }


LIVE_LAB_CSS = """
:root { color-scheme: dark; }
body { font-family: system-ui, -apple-system, sans-serif; background:#0d1117; color:#e6edf3; max-width:960px; margin:20px auto; padding:0 14px; }
a { color:#58a6ff; text-decoration:none; }
.top { display:flex; justify-content:space-between; align-items:center; gap:12px; margin-bottom:16px; flex-wrap:wrap; }
.card { background:#161b22; border:1px solid #30363d; border-radius:10px; padding:16px; margin-bottom:14px; }
.row { display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:12px; }
.row-top { margin-top:12px; }
.row-sliders { margin-top:14px; }
.actions { display:flex; gap:12px; align-items:center; margin-top:14px; flex-wrap:wrap; }
.auto-lbl { margin:0; display:flex; align-items:center; gap:6px; font-size:13px; color:#c9d1d9; }
label { display:block; font-size:12px; color:#8b949e; margin-bottom:4px; }
input[type=text], textarea, select { width:100%; box-sizing:border-box; padding:8px 10px; border-radius:6px; border:1px solid #30363d; background:#0d1117; color:#e6edf3; font-size:14px; }
input[type=range] { width:100%; }
button { padding:10px 16px; border-radius:8px; border:1px solid #388bfd; background:#1f6feb; color:#fff; font-weight:600; cursor:pointer; }
button:disabled { opacity:0.6; cursor:wait; }
.metrics { display:grid; grid-template-columns:repeat(auto-fit,minmax(120px,1fr)); gap:10px; margin-top:12px; }
.m { background:#0d1117; border:1px solid #30363d; border-radius:8px; padding:10px; }
.m .k { font-size:11px; color:#8b949e; }
.m .v { font-size:17px; font-weight:700; margin-top:2px; }
.err { color:#f85149; font-weight:600; margin-top:8px; }
.sub { font-size:13px; color:#8b949e; }
.title { margin:0; }
.hidden { display:none; }
audio { width:100%; margin-top:6px; }
"""

LIVE_LAB_JS = """
const $ = id => document.getElementById(id);
let timer = null;
const blobUrls = {};

function b64ToBlobUrl(key, b64) {
  if (blobUrls[key]) URL.revokeObjectURL(blobUrls[key]);
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const url = URL.createObjectURL(new Blob([bytes], {type: 'audio/wav'}));
  blobUrls[key] = url;
  return url;
}

async function init() {
  try {
    const r = await fetch('/api/live-lab/status');
    const d = await r.json();
    $('codec').innerHTML = d.codecs.map(c => `<option value="${c.id}">${c.label}</option>`).join('');
    $('voice').innerHTML = d.voices.map(v => `<option value="${v}">${v}</option>`).join('');
    $('wire_fmt').innerHTML = d.wire_formats.map(w => `<option value="${w.id}">${w.label}</option>`).join('');
  } catch (e) {
    $('err').textContent = 'Failed to load models: ' + e.message;
  }
}

async function runLab() {
  $('err').textContent = '';
  $('runBtn').disabled = true;
  $('status').textContent = 'Encoding & decoding...';
  try {
    const r = await fetch('/api/live-lab/run', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        text: $('text').value,
        codec: $('codec').value,
        voice: $('voice').value,
        wire_fmt: $('wire_fmt').value,
        loss_pct: Number($('loss').value),
        snr_db: Number($('snr').value),
        sim_mode: $('sim_mode').value,
        rf_channel: $('rf_channel').value,
        d2g_mode: $('d2g_mode').value,
        repeats: Number($('repeats').value),
      }),
    });
    const d = await r.json();
    if (!r.ok || d.error) throw new Error(d.error || 'Request failed');
    $('outCard').classList.remove('hidden');
    if (d.src_wav_b64) $('srcAud').src = b64ToBlobUrl('src', d.src_wav_b64);
    if (d.tx_wav_b64) $('txAud').src = b64ToBlobUrl('tx', d.tx_wav_b64);
    if (d.rx_wav_b64) {
      $('rxAud').src = b64ToBlobUrl('rx', d.rx_wav_b64);
      $('status').textContent = d.total_ms ? `Done in ${d.total_ms} ms` : 'Done';
    } else {
      $('rxAud').removeAttribute('src');
      $('err').textContent = d.reason || 'Burst dropped';
      $('status').textContent = 'Dropped';
    }
    const items = [
      ['Wire Bytes', d.wire_bytes != null ? d.wire_bytes + ' B' : '—'],
      ['Bitrate', d.wire_bps != null ? d.wire_bps + ' bps' : '—'],
      ['Bits / Sym', d.bits_per_sym != null ? d.bits_per_sym : '—'],
      ['Packets', d.pkts_sent != null ? `${d.pkts_rx}/${d.pkts_sent}` : '—'],
      ['Encode', d.enc_ms != null ? d.enc_ms + ' ms' : '—'],
      ['Decode', d.decode_ms != null ? d.decode_ms + ' ms' : '—'],
      ['Duration', d.dur_s != null ? d.dur_s + ' s' : '—'],
      ['Airtime', d.airtime_s != null ? d.airtime_s + ' s' : '—'],
      ['Eff. Loss', d.eff_loss_pct != null ? d.eff_loss_pct + '%' : '—'],
    ];
    $('metrics').innerHTML = items.map(([k, v]) => `<div class="m"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('');
  } catch (e) {
    $('err').textContent = e.message;
    $('status').textContent = '';
  } finally {
    $('runBtn').disabled = false;
  }
}

function scheduleRun() {
  if (!$('autoRun').checked) return;
  clearTimeout(timer);
  timer = setTimeout(runLab, 260);
}

$('loss').addEventListener('input', () => { $('lossLbl').textContent = $('loss').value + '%'; scheduleRun(); });
$('snr').addEventListener('input', () => {
  const v = Number($('snr').value);
  $('snrLbl').textContent = (v >= 0 ? '+' : '') + v + ' dB';
  scheduleRun();
});
$('runBtn').addEventListener('click', runLab);
init();
"""

LIVE_LAB_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Phonelink · Live Voice Lab</title>
<link rel="stylesheet" href="/assets/live-lab.css">
</head>
<body>
  <div class="top">
    <div><h2 class="title">Phonelink Live Voice Lab</h2><div class="sub">TTS input → live encode → packet loss / SNR sim → streaming decode</div></div>
    <a href="/">← Back to Workbench</a>
  </div>

  <div class="card">
    <label for="text">Input phrase (synthesized locally via KittenTTS)</label>
    <textarea id="text" rows="2">This is Alpha Golf Seven Sierra Uniform testing Phonelink Voice Actor over narrowband HF.</textarea>
    <div class="row row-top">
      <div><label for="codec">Model</label><select id="codec"></select></div>
      <div><label for="voice">Voice Pack (1 KB OOB)</label><select id="voice"></select></div>
      <div><label for="wire_fmt">Wire Coding</label><select id="wire_fmt"></select></div>
    </div>
    <div class="row row-top">
      <div><label for="sim_mode">RF Simulation</label><select id="sim_mode">
        <option value="fsk50_jscd">50-FSK Phoneme + TinyIPALM JSCD (no cliff, HF -14/-18 dB)</option>
        <option value="data2g">Real Data2G HF Modem (actual OFDM + LDPC)</option>
        <option value="mfsk64">Deep-DV 64-FSK + Soft FEC (150ms — reaches -18 dB)</option>
        <option value="mfsk16">Deep-DV 16-FSK + Soft FEC (100ms — reaches -16 dB)</option>
        <option value="fast">Fast Analytical Curve (instant)</option>
      </select></div>
      <div><label for="d2g_mode">Data2G Mode</label><select id="d2g_mode">
        <option value="n4-qpsk-r1/5">n4-qpsk-r1/5 (200 Hz, best Data2G -12 dB)</option>
        <option value="n10-qpsk-r1/5">n10-qpsk-r1/5 (500 Hz, 128 bps)</option>
        <option value="n10-qpsk-r1/3">n10-qpsk-r1/3 (500 Hz, 222 bps)</option>
        <option value="n4-qpsk-r1/3">n4-qpsk-r1/3 (200 Hz, 88 bps)</option>
      </select></div>
      <div><label for="rf_channel">HF Channel</label><select id="rf_channel">
        <option value="mpp">mpp (ITU moderate multipath)</option>
        <option value="mps">mps (slow fading)</option>
        <option value="nvis-d">nvis-d (NVIS 7 ms echo)</option>
        <option value="awgn">awgn (white noise)</option>
      </select></div>
      <div><label for="repeats">Burst Repeats (Chase)</label><select id="repeats">
        <option value="1">1× single burst</option>
        <option value="2">2× soft Chase combine</option>
      </select></div>
    </div>
    <div class="row row-sliders">
      <div>
        <label for="loss">Packet Loss: <strong id="lossLbl">0%</strong></label>
        <input id="loss" type="range" min="0" max="60" step="5" value="0">
      </div>
      <div>
        <label for="snr">RF Channel SNR: <strong id="snrLbl">+15 dB</strong></label>
        <input id="snr" type="range" min="-20" max="20" step="1" value="15">
      </div>
    </div>
    <div class="actions">
      <button id="runBtn">Synthesize, Encode &amp; Decode</button>
      <label class="auto-lbl"><input id="autoRun" type="checkbox" checked> Re-run automatically when sliders change</label>
      <span id="status" class="sub"></span>
    </div>
    <div id="err" class="err"></div>
  </div>

  <div class="card hidden" id="outCard">
    <div class="row">
      <div><label>1. Source TTS (Clean 24 kHz)</label><audio id="srcAud" controls></audio></div>
      <div><label>2. TX Input (Clean 16 kHz)</label><audio id="txAud" controls></audio></div>
      <div><label>3. RX Decoded Output</label><audio id="rxAud" controls autoplay></audio></div>
    </div>
    <div class="metrics" id="metrics"></div>
  </div>

<script src="/assets/live-lab.js"></script>
</body>
</html>
"""
