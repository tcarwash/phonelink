"""Phonelink On-Air Test Client (Data2G v1.0 KISS `PHONELINK` + Loopback Dry-Run).

Launch (Desktop UI):
  bash scripts/phonelink_desktop.sh
  # or: python -m phonelink.desktop_app

Launch (Headless / Local Web UI):
  python -m phonelink.air_client --port 8795

Features:
- Connects to unmodified local Data2G v1.0 (TCP 127.0.0.1:8300 cmd + 8100 KISS)
  using named broadcast group `PHONELINK` (`BCAST OPEN PHONELINK FROM <CALL>`),
  OR runs in safe `Loopback (Dry Run)` mode with adjustable packet loss %.
- True real-time streaming encode & streaming decode for BOTH codec families:
  1. Voice-Actor IPA (`~88 bps`, 24 kHz KittenTTS + 1 KB OOB voice packs):
     * Persistent warm Whisper-small.en TX & KittenTTS RX workers (~300 ms/phrase).
     * Pause-triggered phrase streaming (`LiveVoiceActorTxSession`): detects natural
       pauses while you speak, packs each phrase into ~1 Data2G codeword (`0x63`),
       and streams live out of the receiver's speaker!
  2. Acoustic Streaming (`r8_225` 225 bps, `r9_150` 150 bps):
     * Frame-level streaming (`LiveStreamTxSession` / `LiveStreamRxSession`):
       320 ms lookahead Conformer + persistent FARGAN vocoder (~7x RT on CPU).
- Optional read-only `SoftRxAudioTap`: passively taps RX radio audio at 12 kHz
  and runs Turbo-JSCD rescue on failed `0xA3` codewords without modifying Data2G.
- Human-authorized TX only (never transmits automatically).
"""
from __future__ import annotations

import argparse
import base64
from collections import deque
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import wave
from typing import Callable

import numpy as np

from .air_proto import (
    AcousticBurst,
    BurstReassembler,
    VoiceActorBurst,
    pack_acoustic_block,
    pack_voice_actor_packets,
    quantize_tempo,
)
from .ccodec.model import CCodec, Config
from .ccodec.streaming import (
    StreamingCCodecDecoder,
    StreamingCCodecEncoder,
    StreamingFARGANExtractor,
    StreamingFARGANSynthesizer,
    load_streaming_ccodec,
)
from .data2g_kiss import (
    Data2GKissClient,
    LoopbackKissTransport,
    RxFrameEvent,
    StatusEvent,
)
from .paths import (
    find_codec_checkpoints,
    find_ipa_ctc_checkpoint,
    find_kitten_python,
    find_kitten_snapshot,
    find_prior_checkpoints,
    find_voice_python,
)
from .settings import append_qso_log
from .soft_rx_tap import SoftRescueResult, SoftRxAudioTap, data2g_available
from .voice_actor_workers import WarmVoiceActorPool

NATO_PROMPT = (
    "Alfa Bravo Charlie Delta Echo Foxtrot Golf Hotel India Juliett Kilo Lima "
    "Mike November Oscar Papa Quebec Romeo Sierra Tango Uniform Victor Whiskey "
    "X-ray Yankee Zulu Zero One Two Three Four Five Six Seven Eight Nine."
)

KITTEN_VOICES = {
    "Jasper": "expr-voice-2-m",
    "Bella": "expr-voice-2-f",
    "Bruno": "expr-voice-3-m",
    "Luna": "expr-voice-3-f",
    "Hugo": "expr-voice-4-m",
    "Rosie": "expr-voice-4-f",
    "Leo": "expr-voice-5-m",
    "Kiki": "expr-voice-5-f",
}


def voice_actor_available() -> bool:
    """True when optional local Whisper TX + KittenTTS RX components are present."""
    return bool(find_voice_python() and find_kitten_python() and find_kitten_snapshot())


def voice_actor_ctc_available() -> bool:
    """True when direct causal CTC phoneme encoder (`ipa-ctc-stream-v1`) + KittenTTS RX are present."""
    return bool(find_ipa_ctc_checkpoint() and find_kitten_python() and find_kitten_snapshot())


def pcm16_to_wav_bytes(pcm: np.ndarray, sr: int) -> bytes:
    arr = np.asarray(pcm, dtype=np.int16).reshape(-1)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(arr.tobytes())
    return buf.getvalue()


def pcm16_to_wav_b64(pcm: np.ndarray, sr: int) -> str:
    return base64.b64encode(pcm16_to_wav_bytes(pcm, sr)).decode("ascii")


def resample_pcm16(pcm: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    arr = np.asarray(pcm, dtype=np.int16).reshape(-1)
    if src_sr == dst_sr or len(arr) == 0:
        return arr
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(src_sr, dst_sr)
    y = resample_poly(arr.astype(np.float32) / 32768.0, dst_sr // g, src_sr // g)
    return np.clip(np.round(y * 32767.0), -32768, 32767).astype(np.int16)


def wav_bytes_to_16k_int16(wav_bytes: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2 and sr == 16000 and ch == 1:
        return np.frombuffer(raw, dtype=np.int16).copy()
    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if ch > 1:
            arr = arr.reshape(-1, ch).mean(axis=1)
        pcm = np.clip(np.round(arr * 32767.0), -32768, 32767).astype(np.int16)
        return resample_pcm16(pcm, sr, 16000)
    if shutil.which("sox"):
        with tempfile.NamedTemporaryFile(suffix=".wav") as f_in:
            f_in.write(wav_bytes)
            f_in.flush()
            p = subprocess.run(
                ["sox", f_in.name, "-r", "16000", "-c", "1", "-b", "16", "-e", "signed-integer", "-t", "raw", "-"],
                check=True, capture_output=True,
            )
            return np.frombuffer(p.stdout, dtype=np.int16).copy()
    raise RuntimeError(f"Unsupported WAV format (sr={sr}, ch={ch}, sw={sw})")


# ---------------------------------------------------------------------------
# 1. Real-time Acoustic Streaming TX & RX Sessions (Frame-level, 320 ms)
# ---------------------------------------------------------------------------

class LiveStreamTxSession:
    """Real-time acoustic streaming encoder driven by live 16 kHz mic PCM chunks."""

    def __init__(
        self,
        codec_key: str,
        model: CCodec,
        cfg: Config,
        *,
        mtu: int,
        live_tx: bool,
        block_cws: int,
        next_burst_id: Callable[[], int],
        on_send_block: Callable[[list[bytes], int], None],
    ):
        self.codec_key = codec_key
        self.cfg = cfg
        self.dims = len(cfg.levels)
        self.stride = cfg.stride
        self.mtu = int(mtu)
        self.live_tx = bool(live_tx)
        self.next_burst_id = next_burst_id
        self.on_send_block = on_send_block

        pay_cap = max(3, self.mtu - 6)
        lats_per_cw = max(1, (pay_cap * 7) // (self.dims * 3))
        self.block_lats = min(120, max(4, int(block_cws) * lats_per_cw))

        self._ext = StreamingFARGANExtractor()
        self._enc = StreamingCCodecEncoder(model, device="cpu")
        self._q: queue.Queue[np.ndarray | None] = queue.Queue()
        self._cancel = threading.Event()
        self._lock = threading.Lock()
        self._pcm_pending = np.zeros(0, dtype=np.int16)
        self._lat_pending: list[np.ndarray] = []
        self._lat_energy_pending: list[float] = []
        self._floor_rms = 0.008
        self._all_latents: list[np.ndarray] = []
        self._error: Exception | None = None
        self.pause_cuts = 0

        self.samples_in = 0
        self.latents_encoded = 0
        self.blocks_sent = 0
        self.pkts_sent = 0
        self.wire_bytes = 0
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    def push_pcm(self, pcm_int16: np.ndarray) -> None:
        if self._cancel.is_set():
            return
        arr = np.asarray(pcm_int16, dtype=np.int16).reshape(-1)
        if len(arr):
            with self._lock:
                self.samples_in += len(arr)
            self._q.put(arr)

    def _emit_latents(self, idx: np.ndarray, chunk_rms: float = 0.0) -> None:
        if len(idx) == 0:
            return
        with self._lock:
            self.latents_encoded += len(idx)
        self._all_latents.append(idx)
        if not self.live_tx:
            return
        self._lat_pending.append(idx)
        self._lat_energy_pending.extend([chunk_rms] * len(idx))
        merged = np.concatenate(self._lat_pending, axis=0)

        # Adaptive noise floor for pause-aware Data2G burst boundaries
        if chunk_rms < self._floor_rms * 2.0:
            self._floor_rms = 0.92 * self._floor_rms + 0.08 * chunk_rms
        is_pause = chunk_rms <= max(0.015, self._floor_rms * 2.2)

        # Wait past block_lats for a natural speech pause (up to +20 latents = +1.6s grace, max 120)
        max_wait_lats = min(120, self.block_lats + 20)
        should_cut = (
            (len(merged) >= self.block_lats and is_pause)
            or (len(merged) >= max_wait_lats)
        )
        while should_cut and len(merged) > 0:
            cut_n = min(len(merged), 120 if len(merged) >= max_wait_lats else len(merged))
            blk = merged[:cut_n]
            merged = merged[cut_n:]
            self._lat_energy_pending = self._lat_energy_pending[cut_n:]
            bid = self.next_burst_id()
            pkts = pack_acoustic_block(blk, mtu=self.mtu, burst_id=bid, stride=self.stride, zero_free=True)
            wb = sum(len(p) for p in pkts)
            self.on_send_block(pkts, len(blk))
            with self._lock:
                self.blocks_sent += 1
                self.pkts_sent += len(pkts)
                self.wire_bytes += wb
                if is_pause:
                    self.pause_cuts += 1
            should_cut = len(merged) >= max_wait_lats
        self._lat_pending = [merged] if len(merged) else []

    def _run(self) -> None:
        step_samples = max(160 * self.stride, 5120)
        try:
            while not self._cancel.is_set():
                item = self._q.get()
                if item is None:
                    break
                self._pcm_pending = np.concatenate([self._pcm_pending, item]) if len(self._pcm_pending) else item
                if len(self._pcm_pending) >= step_samples:
                    f = self._pcm_pending.astype(np.float32) / 32768.0
                    chunk_rms = float(np.sqrt(np.mean(f * f)))
                    feats = self._ext.push_pcm(self._pcm_pending)
                    self._pcm_pending = np.zeros(0, dtype=np.int16)
                    if len(feats):
                        self._emit_latents(self._enc.push_features(feats), chunk_rms=chunk_rms)
            if not self._cancel.is_set():
                if len(self._pcm_pending):
                    f = self._pcm_pending.astype(np.float32) / 32768.0
                    chunk_rms = float(np.sqrt(np.mean(f * f)))
                    feats = self._ext.push_pcm(self._pcm_pending)
                    self._pcm_pending = np.zeros(0, dtype=np.int16)
                    if len(feats):
                        self._emit_latents(self._enc.push_features(feats), chunk_rms=chunk_rms)
                self._emit_latents(self._enc.flush(), chunk_rms=0.0)
                if self.live_tx and self._lat_pending:
                    rem = np.concatenate(self._lat_pending, axis=0)
                    self._lat_pending = []
                    for s in range(0, len(rem), 120):
                        sub = rem[s:s + 120]
                        bid = self.next_burst_id()
                        pkts = pack_acoustic_block(sub, mtu=self.mtu, burst_id=bid, stride=self.stride, zero_free=True)
                        wb = sum(len(p) for p in pkts)
                        self.on_send_block(pkts, len(sub))
                        with self._lock:
                            self.blocks_sent += 1
                            self.pkts_sent += len(pkts)
                            self.wire_bytes += wb
        except Exception as e:
            self._error = e
        finally:
            self._ext.close()

    def stats(self) -> dict:
        with self._lock:
            return {
                "kind": "acoustic",
                "dur_s": round(self.samples_in / 16000.0, 1),
                "latents": self.latents_encoded,
                "blocks_sent": self.blocks_sent,
                "pkts_sent": self.pkts_sent,
                "wire_bytes": self.wire_bytes,
                "live_tx": self.live_tx,
                "block_lats": self.block_lats,
            }

    def finish(self) -> tuple[list[bytes], dict]:
        t0 = time.perf_counter()
        self._q.put(None)
        self._worker.join(timeout=15.0)
        flush_ms = round((time.perf_counter() - t0) * 1000, 1)
        if self._error is not None:
            raise self._error
        dur_s = self.samples_in / 16000.0
        if self.latents_encoded == 0:
            raise RuntimeError("Recording too short (< 80 ms)")

        if self.live_tx:
            return [], {
                "codec": self.codec_key, "dur_s": round(dur_s, 2),
                "n_pkts": self.pkts_sent, "blocks": self.blocks_sent,
                "wire_bytes": self.wire_bytes,
                "wire_bps": round(self.wire_bytes * 8 / max(dur_s, 0.1), 1),
                "enc_ms": flush_ms, "streamed": True, "transmitted": True,
            }

        all_idx = np.concatenate(self._all_latents, axis=0)
        all_pkts: list[bytes] = []
        for s in range(0, len(all_idx), 120):
            bid = self.next_burst_id()
            all_pkts.extend(
                pack_acoustic_block(all_idx[s:s + 120], mtu=self.mtu, burst_id=bid, stride=self.stride, zero_free=True)
            )
        wb = sum(len(p) for p in all_pkts)
        return all_pkts, {
            "codec": self.codec_key, "dur_s": round(dur_s, 2),
            "n_pkts": len(all_pkts), "blocks": (len(all_idx) + 119) // 120,
            "wire_bytes": wb, "wire_bps": round(wb * 8 / max(dur_s, 0.1), 1),
            "enc_ms": flush_ms, "streamed": True, "transmitted": False,
        }

    def cancel(self) -> None:
        self._cancel.set()
        self._q.put(None)
        self._worker.join(timeout=3.0)


# ---------------------------------------------------------------------------
# 2. Real-time Voice-Actor Phrase Streaming TX Session (~88 bps, warm workers)
# ---------------------------------------------------------------------------

class LiveVoiceActorTxSession:
    """Pause-triggered phrase-level streaming TX for Voice-Actor IPA (~88 bps).

    Listens to live 40 ms 16 kHz mic chunks while PTT is held. Whenever the
    operator pauses briefly (~360 ms after >=1.4 s of speech) or reaches 5.5 s
    continuous speech, transcribes that phrase via the warm Whisper worker,
    phonemizes & Huffman-packs it into `0x63` KISS frames (~1 codeword/phrase!),
    and transmits live mid-over (or pre-buffers for instant Preview on stop).
    """

    def __init__(
        self,
        pool: WarmVoiceActorPool,
        *,
        mtu: int,
        live_tx: bool,
        nato: bool,
        next_burst_id: Callable[[], int],
        on_send_phrase: Callable[[list[bytes], str, dict], None],
        min_phrase_s: float = 1.4,
        max_phrase_s: float = 5.5,
        pause_s: float = 0.36,
        finish_timeout_s: float = 30.0,
    ):
        self.finish_timeout_s = float(finish_timeout_s)
        self._send_lock = threading.Lock()
        self.pool = pool
        self.mtu = int(mtu)
        self.live_tx = bool(live_tx)
        self.nato = bool(nato)
        self.next_burst_id = next_burst_id
        self.on_send_phrase = on_send_phrase
        self.min_phrase_samples = int(min_phrase_s * 16000)
        self.max_phrase_samples = int(max_phrase_s * 16000)
        self.pause_samples = int(pause_s * 16000)

        self._q: queue.Queue[np.ndarray | None] = queue.Queue()
        self._cancel = threading.Event()
        self._lock = threading.Lock()
        self._error: Exception | None = None

        self.samples_in = 0
        self.phrases_encoded = 0
        self.pkts_sent = 0
        self.wire_bytes = 0
        self.texts: list[str] = []
        self.mean_probs: list[float] = []
        self.min_prob = 1.0
        self.low_conf = 0
        self.ipa_count = 0
        self._preview_pkts: list[bytes] = []

        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    def push_pcm(self, pcm_int16: np.ndarray) -> None:
        if self._cancel.is_set():
            return
        arr = np.asarray(pcm_int16, dtype=np.int16).reshape(-1)
        if len(arr):
            with self._lock:
                self.samples_in += len(arr)
            self._q.put(arr)

    def _build_prompt(self) -> str | None:
        parts = []
        if self.nato:
            parts.append(NATO_PROMPT)
        if self.texts:
            tail_words = " ".join(self.texts).split()[-18:]
            if tail_words:
                parts.append(" ".join(tail_words))
        return " ".join(parts) if parts else None

    def _process_phrase(self, pcm: np.ndarray) -> None:
        if len(pcm) < 3200:  # < 200 ms
            return
        # Skip pure silence segments
        rms = float(np.sqrt(np.mean((pcm.astype(np.float32) / 32768.0) ** 2)))
        if rms < 0.004:
            return
        tx_r = self.pool.transcribe_pcm16(pcm, prompt=self._build_prompt(), beam_size=3)
        text = str(tx_r.get("text", "")).strip()
        if not text:
            return
        dur_s = max(float(tx_r.get("dur", len(pcm) / 16000.0)), 0.1)
        ipa_ids = self.pool.phonemize(text)
        if not ipa_ids:
            return
        tc = quantize_tempo(len(ipa_ids) / dur_s)
        bid = self.next_burst_id()
        pkts = pack_voice_actor_packets(ipa_ids, tempo_code=tc, mtu=self.mtu, burst_id=bid)
        wb = sum(len(p) for p in pkts)

        # Held through the send so that finish() cannot give up in between.
        with self._send_lock:
            if self._cancel.is_set():
                return
            self._record_and_send(pkts, wb, text, tx_r, ipa_ids)

    def _record_and_send(self, pkts: list[bytes], wb: int, text: str, tx_r: dict, ipa_ids: list[int]) -> None:
        with self._lock:
            self.phrases_encoded += 1
            self.texts.append(text)
            self.mean_probs.append(float(tx_r.get("mean_prob", 0.0)))
            self.min_prob = min(self.min_prob, float(tx_r.get("min_prob", 1.0)))
            self.low_conf += int(tx_r.get("low_conf", 0))
            self.ipa_count += len(ipa_ids)
            if self.live_tx:
                self.pkts_sent += len(pkts)
                self.wire_bytes += wb
            else:
                self._preview_pkts.extend(pkts)

        if self.live_tx:
            self.on_send_phrase(pkts, text, tx_r)

    def _run(self) -> None:
        seg_chunks: list[np.ndarray] = []
        seg_len = 0
        speech_samples = 0
        silence_samples = 0
        floor_rms = 0.008
        try:
            while not self._cancel.is_set():
                item = self._q.get()
                if item is None:
                    break
                f = item.astype(np.float32) / 32768.0
                rms = float(np.sqrt(np.mean(f * f))) if len(f) else 0.0
                thresh = max(0.012, floor_rms * 2.4)
                if rms >= thresh:
                    speech_samples += len(item)
                    silence_samples = 0
                else:
                    floor_rms = 0.96 * floor_rms + 0.04 * rms
                    if speech_samples > 0:
                        silence_samples += len(item)

                # Trim excessive leading silence before speech starts (keep <=320 ms lead-in)
                seg_chunks.append(item)
                seg_len += len(item)
                if speech_samples == 0 and seg_len > 6400:
                    merged = np.concatenate(seg_chunks)[-5120:]
                    seg_chunks = [merged]
                    seg_len = len(merged)

                hit_pause = (
                    speech_samples >= 4800
                    and seg_len >= self.min_phrase_samples
                    and silence_samples >= self.pause_samples
                )
                hit_max = speech_samples >= 4800 and seg_len >= self.max_phrase_samples
                if hit_pause or hit_max:
                    phrase_pcm = np.concatenate(seg_chunks)
                    seg_chunks = []
                    seg_len = 0
                    speech_samples = 0
                    silence_samples = 0
                    self._process_phrase(phrase_pcm)

            if not self._cancel.is_set() and seg_chunks:
                self._process_phrase(np.concatenate(seg_chunks))
        except Exception as e:
            self._error = e

    def stats(self) -> dict:
        with self._lock:
            return {
                "kind": "voice_actor",
                "dur_s": round(self.samples_in / 16000.0, 1),
                "phrases": self.phrases_encoded,
                "pkts_sent": self.pkts_sent,
                "wire_bytes": self.wire_bytes,
                "live_tx": self.live_tx,
                "text": " ".join(self.texts),
                "min_prob": round(self.min_prob, 3),
            }

    def finish(self) -> tuple[list[bytes], dict]:
        t0 = time.perf_counter()
        self._q.put(None)
        self._worker.join(timeout=self.finish_timeout_s)
        if self._worker.is_alive():
            # Never key the radio after the caller has been told the over is finished.
            with self._send_lock:
                self._cancel.set()
            raise RuntimeError(
                f"Transcription took over {self.finish_timeout_s:.0f} s; "
                f"the unsent end of this over was dropped ({self.pkts_sent} pkts already sent)"
            )
        flush_ms = round((time.perf_counter() - t0) * 1000, 1)
        if self._error is not None:
            raise self._error
        dur_s = max(self.samples_in / 16000.0, 0.1)
        full_text = " ".join(self.texts).strip()
        if not full_text:
            raise RuntimeError("No speech recognized on TX mic")
        mean_p = round(float(np.mean(self.mean_probs)), 3) if self.mean_probs else 0.0

        if self.live_tx:
            return [], {
                "codec": "voice_actor", "dur_s": round(dur_s, 2),
                "n_pkts": self.pkts_sent, "blocks": self.phrases_encoded,
                "wire_bytes": self.wire_bytes,
                "wire_bps": round(self.wire_bytes * 8 / dur_s, 1),
                "enc_ms": flush_ms, "text": full_text,
                "mean_prob": mean_p, "min_prob": round(self.min_prob, 3),
                "low_conf": self.low_conf, "ipa_count": self.ipa_count,
                "streamed": True, "transmitted": True,
            }

        wb = sum(len(p) for p in self._preview_pkts)
        return list(self._preview_pkts), {
            "codec": "voice_actor", "dur_s": round(dur_s, 2),
            "n_pkts": len(self._preview_pkts), "blocks": self.phrases_encoded,
            "wire_bytes": wb, "wire_bps": round(wb * 8 / dur_s, 1),
            "enc_ms": flush_ms, "text": full_text,
            "mean_prob": mean_p, "min_prob": round(self.min_prob, 3),
            "low_conf": self.low_conf, "ipa_count": self.ipa_count,
            "streamed": True, "transmitted": False,
        }

    def cancel(self) -> None:
        self._cancel.set()
        self._q.put(None)
        self._worker.join(timeout=3.0)


class LiveStreamRxSession:
    """Stateful streaming acoustic decoder + FARGAN synthesizer for one active over."""

    def __init__(
        self,
        from_call: str,
        model: CCodec,
        cfg: Config,
        *,
        on_pcm: Callable[[np.ndarray], None] | None = None,
    ):
        self.from_call = from_call
        self.cfg = cfg
        self.dec = StreamingCCodecDecoder(model, device="cpu")
        self.syn = StreamingFARGANSynthesizer()
        self.on_pcm = on_pcm
        self.pcm_parts: list[np.ndarray] = []
        self.blocks = 0
        self.rx_pkts = 0
        self.n_pkts = 0
        self.total_frames = 0
        self.erased_frames = 0
        self.decode_ms = 0.0
        self.snr_db: float | None = None
        self.last_ts = time.time()
        self.streamed_live = on_pcm is not None
        self._lock = threading.Lock()
        self._closed = False

    def push_burst(self, burst: AcousticBurst) -> None:
        with self._lock:
            if self._closed:
                return
            t0 = time.perf_counter()
            L = len(burst.idx)
            for s in range(0, L, 4):  # 320 ms chunks -> first audio <50 ms!
                feats = self.dec.push_indices(burst.idx[s:s + 4], erased=burst.erased[s:s + 4])
                if len(feats):
                    pcm = self.syn.push_features(feats)
                    if len(pcm):
                        self.pcm_parts.append(pcm)
                        if self.on_pcm is not None:
                            self.on_pcm(pcm)
            self.decode_ms += (time.perf_counter() - t0) * 1000.0
            self.blocks += 1
            self.rx_pkts += burst.rx_pkts
            self.n_pkts += burst.n_pkts
            self.total_frames += L
            self.erased_frames += int(burst.erased.sum())
            if burst.snr_db is not None:
                self.snr_db = burst.snr_db
            self.last_ts = time.time()

    def flush(self) -> tuple[np.ndarray, dict]:
        with self._lock:
            if self._closed:
                return np.zeros(0, dtype=np.int16), {}
            self._closed = True
            t0 = time.perf_counter()
            tail_f = self.dec.flush()
            tail_pcms: list[np.ndarray] = []
            if len(tail_f):
                p1 = self.syn.push_features(tail_f)
                if len(p1):
                    tail_pcms.append(p1)
            p2 = self.syn.flush()
            if len(p2):
                tail_pcms.append(p2)
            for tp in tail_pcms:
                self.pcm_parts.append(tp)
                if self.on_pcm is not None:
                    self.on_pcm(tp)
            self.decode_ms += (time.perf_counter() - t0) * 1000.0
            full_pcm = np.concatenate(self.pcm_parts) if self.pcm_parts else np.zeros(0, dtype=np.int16)
            rec_frac = self.erased_frames / max(self.total_frames, 1)
            return full_pcm, {
                "from_call": self.from_call, "bps": self.cfg.bps,
                "blocks": self.blocks, "rx_pkts": self.rx_pkts, "n_pkts": self.n_pkts,
                "reconstructed_frac": round(rec_frac, 3),
                "decode_ms": round(self.decode_ms, 1),
                "snr_db": self.snr_db, "streamed_live": self.streamed_live,
            }

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self.syn.close()


class LiveVoiceActorRxSession:
    """Stitches consecutive streamed Voice-Actor phrases from one sender into one archived over."""

    def __init__(self, from_call: str, voice_name: str, *, on_pcm_16k: Callable[[np.ndarray], None] | None = None):
        self.from_call = from_call
        self.voice_name = voice_name
        self.on_pcm_16k = on_pcm_16k
        self.pcm24_parts: list[np.ndarray] = []
        self.phrases = 0
        self.ipa_syms = 0
        self.rx_pkts = 0
        self.decode_ms = 0.0
        self.snr_db: float | None = None
        self.last_ts = time.time()
        self.streamed_live = on_pcm_16k is not None
        self._lock = threading.Lock()
        self._closed = False

    def push_phrase(self, pcm24k: np.ndarray, *, ipa_count: int, n_segs: int, dt_ms: float, snr_db: float | None) -> None:
        with self._lock:
            if self._closed:
                return
            self.pcm24_parts.append(pcm24k)
            self.phrases += 1
            self.ipa_syms += ipa_count
            self.rx_pkts += n_segs
            self.decode_ms += dt_ms
            if snr_db is not None:
                self.snr_db = snr_db
            self.last_ts = time.time()
        if self.on_pcm_16k is not None and len(pcm24k):
            # Stream smoothly into the shared 16 kHz NativeAudioPlayer queue + 80 ms inter-phrase breath
            pcm16 = resample_pcm16(pcm24k, 24000, 16000)
            pad = np.zeros(1280, dtype=np.int16)
            self.on_pcm_16k(np.concatenate([pcm16, pad]))

    def flush(self) -> tuple[np.ndarray, dict]:
        with self._lock:
            if self._closed:
                return np.zeros(0, dtype=np.int16), {}
            self._closed = True
            gap24 = np.zeros(1920, dtype=np.int16)  # 80 ms breath between phrases
            stitched = []
            for i, p in enumerate(self.pcm24_parts):
                if i > 0:
                    stitched.append(gap24)
                stitched.append(p)
            full_24k = np.concatenate(stitched) if stitched else np.zeros(0, dtype=np.int16)
            return full_24k, {
                "from_call": self.from_call,
                "voice_name": self.voice_name,
                "phrases": self.phrases,
                "ipa_syms": self.ipa_syms,
                "rx_pkts": self.rx_pkts,
                "decode_ms": round(self.decode_ms, 1),
                "snr_db": self.snr_db,
                "streamed_live": self.streamed_live,
            }


# ---------------------------------------------------------------------------
# Main Controller
# ---------------------------------------------------------------------------

class PhonelinkAirState:
    """Thread-safe controller owning codecs, Data2G KISS / Loopback transport, streaming TX/RX, and Soft-RX tap."""

    def __init__(
        self,
        *,
        on_rx_pcm: Callable[[np.ndarray], None] | None = None,
        on_rx_stream_end: Callable[[], None] | None = None,
        warmup_voice_actor: bool = False,
        enable_qso_log: bool = True,
    ):
        self.lock = threading.Lock()
        self.models: dict[tuple[int, int], tuple[CCodec, Config]] = {}
        self.codec_by_key: dict[str, tuple[CCodec, Config]] = {}
        self.codec_paths: dict[str, Path] = {}
        self._load_available_codecs()

        self.va_pool = WarmVoiceActorPool()
        if warmup_voice_actor and (voice_actor_available() or voice_actor_ctc_available()):
            self.va_pool.warmup_async()

        self._ipa_ctc_model = None
        self._ipa_ctc_vocab: list[int] = []
        self._load_ipa_ctc()

        self.enable_qso_log = bool(enable_qso_log)
        self.transport_kind = "loopback"
        self.from_call = "N0CALL"
        self.d2g_host = "127.0.0.1"
        self.d2g_cmd_port = 8300
        self.d2g_kiss_port = 8100
        self.d2g_mode = "n10-qpsk-r1/3"
        self.dup_ctrl = False
        self.loopback_loss = 0.0
        self.default_voice = "Jasper"
        self.call_voice_map: dict[str, str] = {}

        # Live streaming hooks & active sessions
        self.on_rx_pcm = on_rx_pcm
        self.on_rx_stream_end = on_rx_stream_end
        self.stream_block_cws = 2
        self._active_tx: LiveStreamTxSession | LiveVoiceActorTxSession | None = None
        self._rx_sessions: dict[tuple[str, int, int], LiveStreamRxSession] = {}
        self._va_rx_sessions: dict[str, LiveVoiceActorRxSession] = {}

        self.soft_rx_tap: SoftRxAudioTap | None = None
        self.soft_rx_enabled = False
        self.soft_rx_device: str | None = None
        self._best_burst_pkts: dict[int, tuple[float, int]] = {}
        self.last_heard_call: str | None = None
        self.last_heard_snr: float | None = None

        self.reassembler = BurstReassembler(flush_timeout_s=0.9)
        self.burst_seq = 0
        self.events: deque[dict] = deque(maxlen=100)
        self.rx_items: deque[dict] = deque(maxlen=60)
        self.next_item_id = 1
        self.pending_preview: dict | None = None

        self.transport: Data2GKissClient | LoopbackKissTransport = self._make_loopback()
        if not self.codec_by_key and not voice_actor_available():
            self._log("WARN", "No acoustic checkpoints in ./models/ and Voice-Actor not installed")
        threading.Thread(target=self._flush_loop, daemon=True).start()

    def _load_available_codecs(self) -> None:
        self.refresh_codecs()

    def _load_ipa_ctc(self) -> None:
        if self._ipa_ctc_model is not None:
            return
        ck = find_ipa_ctc_checkpoint()
        if ck is None:
            return
        try:
            import torch
            from scripts.train_ipa_ctc import CausalIPACTCEncoder
            d = torch.load(ck, map_location="cpu", weights_only=False)
            m = CausalIPACTCEncoder(**d["cfg"])
            m.load_state_dict(d["state"], strict=False)
            m.eval()
            self._ipa_ctc_model = m
            self._ipa_ctc_vocab = [int(v) for v in d["vocab"]]
        except Exception as e:
            print(f"[air_client] failed to load ipa-ctc ({ck}): {e}", file=sys.stderr)

    def _encode_ipa_ctc_pcm16(self, pcm_16k: np.ndarray) -> tuple[list[int], int]:
        """Run direct causal CTC phoneme encoder with 400 ms trailing silence pad (zero retraining)."""
        import torch
        from scripts.train_ipa_ctc import ctc_greedy_decode
        self._load_ipa_ctc()
        if self._ipa_ctc_model is None:
            raise RuntimeError("ipa-ctc-stream-v1 checkpoint not found in ./models/ or $PHONELINK_MODELS_DIR")
        arr = np.asarray(pcm_16k, dtype=np.int16).reshape(-1)
        dur_s = max(len(arr) / 16000.0, 0.1)
        pad = np.zeros(int(0.4 * 16000), dtype=np.int16)
        with StreamingFARGANExtractor() as ext:
            feats = ext.push_pcm(np.concatenate([arr, pad]))
        with torch.inference_mode():
            lp = self._ipa_ctc_model(torch.from_numpy(feats.astype(np.float32)).unsqueeze(0))
            seq_cls = ctc_greedy_decode(lp)[0]
        ipa_ids = [self._ipa_ctc_vocab[c - 1] for c in seq_cls]
        tc = quantize_tempo(len(ipa_ids) / dur_s)
        return ipa_ids, tc

    def refresh_codecs(self) -> None:
        for key, path in find_codec_checkpoints().items():
            if key not in self.codec_by_key and path.is_file():
                try:
                    m, cfg = load_streaming_ccodec(path, device="cpu")
                    self.codec_by_key[key] = (m, cfg)
                    self.codec_paths[key] = path
                    self.models[(len(cfg.levels), cfg.stride)] = (m, cfg)
                except Exception as e:
                    print(f"[air_client] failed to load {key} ({path}): {e}", file=sys.stderr)

    def _next_burst_id(self) -> int:
        with self.lock:
            self.burst_seq = (self.burst_seq + 1) & 0x7F
            return self.burst_seq

    def _make_loopback(self) -> LoopbackKissTransport:
        return LoopbackKissTransport(
            from_call=self.from_call, mode=self.d2g_mode, loss_rate=self.loopback_loss,
            on_rx_frame=self._on_rx_frame, on_status=self._on_status,
        )

    def _log(self, kind: str, msg: str) -> None:
        self.events.append({"ts": round(time.time(), 2), "kind": kind, "msg": msg})

    def _qso_log(self, direction: str, callsign: str, codec: str, snr_db: float | None, packets: str, notes: str = "") -> None:
        if not self.enable_qso_log or self.transport_kind != "data2g":
            return
        try:
            append_qso_log({
                "direction": direction, "callsign": callsign, "codec": codec,
                "mode": self.d2g_mode, "snr_db": snr_db, "packets": packets, "notes": notes,
            })
        except Exception:
            pass

    def _on_status(self, ev: StatusEvent) -> None:
        with self.lock:
            if ev.kind == "HEARD":
                if ev.from_call:
                    self.last_heard_call = ev.from_call
                if ev.snr_db is not None:
                    self.last_heard_snr = ev.snr_db
            self._log(ev.kind, ev.detail)

    def _on_rx_frame(self, ev: RxFrameEvent) -> None:
        with self.lock:
            burst = self.reassembler.push(ev.payload, from_call=ev.from_call, snr_db=ev.snr_db)
        if burst is not None:
            self._decode_rx_burst(burst)

    def _on_soft_rescue(self, res: SoftRescueResult) -> None:
        tag = f"Turbo-RX {res.std_ok}->{res.rescued_ok}/{res.n_data_cw}"
        if res.soft_bit_llrs is not None:
            tag += " + soft fade"
        self._decode_rx_burst(res.burst, rescue_tag=tag, soft_bit_llrs=res.soft_bit_llrs)

    def _flush_loop(self) -> None:
        while True:
            time.sleep(0.25)
            with self.lock:
                expired = self.reassembler.flush_expired(force=False)
            for b in expired:
                self._decode_rx_burst(b)
            idle_limit = 3.2 if self.transport_kind == "loopback" else 5.5
            now = time.time()
            to_flush: list[LiveStreamRxSession] = []
            va_to_flush: list[LiveVoiceActorRxSession] = []
            with self.lock:
                for key in list(self._rx_sessions):
                    sess = self._rx_sessions[key]
                    if (now - sess.last_ts) >= idle_limit:
                        to_flush.append(self._rx_sessions.pop(key))
                for key in list(self._va_rx_sessions):
                    vsess = self._va_rx_sessions[key]
                    if (now - vsess.last_ts) >= idle_limit:
                        va_to_flush.append(self._va_rx_sessions.pop(key))
            for sess in to_flush:
                self._finalize_rx_session(sess)
            for vsess in va_to_flush:
                self._finalize_va_rx_session(vsess)

    def flush_active_rx_streams(self) -> None:
        """Immediately flush any open streaming RX sessions (e.g. right after loopback PTT ends)."""
        with self.lock:
            rem = self.reassembler.flush_expired(force=True)
        for b in rem:
            self._decode_rx_burst(b)
        with self.lock:
            sessions = list(self._rx_sessions.values())
            self._rx_sessions.clear()
            va_sessions = list(self._va_rx_sessions.values())
            self._va_rx_sessions.clear()
        for sess in sessions:
            self._finalize_rx_session(sess)
        for vsess in va_sessions:
            self._finalize_va_rx_session(vsess)

    def _finalize_rx_session(self, sess: LiveStreamRxSession) -> None:
        try:
            full_pcm, meta = sess.flush()
            if not meta or len(full_pcm) == 0:
                return
            if self.on_rx_stream_end is not None:
                try:
                    self.on_rx_stream_end()
                except Exception:
                    pass
            wav_b64 = pcm16_to_wav_b64(full_pcm, 16000)
            blk_s = f" ({meta['blocks']} blks)" if meta["blocks"] > 1 else ""
            kind_lbl = f"Acoustic {meta['bps']:g} bps Stream{blk_s}"
            with self.lock:
                iid = self.next_item_id
                self.next_item_id += 1
                self.rx_items.append({
                    "id": iid, "ts": round(time.time(), 2),
                    "kind": kind_lbl,
                    "from_call": meta["from_call"],
                    "snr_db": meta["snr_db"],
                    "rx_pkts": meta["rx_pkts"], "n_pkts": meta["n_pkts"],
                    "reconstructed_frac": meta["reconstructed_frac"],
                    "decode_ms": meta["decode_ms"],
                    "voice_used": "Neutral 0-bit RX (Live)" if meta["streamed_live"] else "Neutral 0-bit RX",
                    "streamed_live": meta["streamed_live"],
                    "wav_b64": wav_b64,
                })
            self._qso_log("RX", meta["from_call"], kind_lbl, meta["snr_db"], f"{meta['rx_pkts']}/{meta['n_pkts']}")
        except Exception as e:
            with self.lock:
                self._log("ERROR", f"RX stream finalize error: {e}")

    def _finalize_va_rx_session(self, vsess: LiveVoiceActorRxSession) -> None:
        try:
            full_24k, meta = vsess.flush()
            if not meta or len(full_24k) == 0:
                return
            if self.on_rx_stream_end is not None:
                try:
                    self.on_rx_stream_end()
                except Exception:
                    pass
            wav_b64 = pcm16_to_wav_b64(full_24k, 24000)
            phr_s = f", {meta['phrases']} phr" if meta["phrases"] > 1 else ""
            kind_lbl = f"Voice-Actor IPA ({meta['ipa_syms']} syms{phr_s})"
            with self.lock:
                iid = self.next_item_id
                self.next_item_id += 1
                self.rx_items.append({
                    "id": iid, "ts": round(time.time(), 2),
                    "kind": kind_lbl,
                    "from_call": meta["from_call"],
                    "snr_db": meta["snr_db"],
                    "rx_pkts": meta["rx_pkts"], "n_pkts": meta["rx_pkts"],
                    "reconstructed_frac": 0.0,
                    "decode_ms": meta["decode_ms"],
                    "voice_used": f"{meta['voice_name']} (1 KB OOB, Live)" if meta["streamed_live"] else f"{meta['voice_name']} (1 KB OOB)",
                    "streamed_live": meta["streamed_live"],
                    "wav_b64": wav_b64,
                })
            self._qso_log("RX", meta["from_call"], kind_lbl, meta["snr_db"], f"{meta['rx_pkts']}/{meta['rx_pkts']}", meta["voice_name"])
        except Exception as e:
            with self.lock:
                self._log("ERROR", f"Voice-Actor RX finalize error: {e}")

    def _should_accept_burst(self, burst_id: int, rx_pkts: int) -> bool:
        now = time.time()
        with self.lock:
            stale = [k for k, (ts, _) in self._best_burst_pkts.items() if (now - ts) > 15.0]
            for k in stale:
                self._best_burst_pkts.pop(k, None)
            prev = self._best_burst_pkts.get(burst_id)
            if prev is not None and rx_pkts <= prev[1]:
                return False
            self._best_burst_pkts[burst_id] = (now, rx_pkts)
            return True

    def _decode_rx_burst(self, burst, *, rescue_tag: str | None = None, soft_bit_llrs: np.ndarray | None = None) -> None:
        try:
            if isinstance(burst, AcousticBurst):
                if not self._should_accept_burst(burst.burst_id, burst.rx_pkts):
                    return
                self.refresh_codecs()
                entry = self.models.get((burst.dims, burst.stride))
                if entry is None:
                    with self.lock:
                        self._log("ERROR", f"No local codec loaded for dims={burst.dims}, stride={burst.stride}")
                    return
                m, cfg = entry

                if rescue_tag is not None:
                    import torch
                    t0 = time.perf_counter()
                    if soft_bit_llrs is not None:
                        from .turbo_prior import bit_llrs_to_dim_probs_nd
                        probs = bit_llrs_to_dim_probs_nd(soft_bit_llrs).reshape(len(soft_bit_llrs), burst.dims, 8)
                        fsq_vals = m.fsq.from_indices(
                            torch.arange(8).view(8, 1).expand(8, burst.dims)
                        )[:, 0].cpu().numpy()
                        q_soft = (probs * fsq_vals[None, None, :]).sum(axis=-1).astype(np.float32)
                        var_q = (probs * (fsq_vals[None, None, :] - q_soft[:, :, None]) ** 2).sum(axis=-1)
                        uncert = np.clip(var_q.mean(axis=-1) / 0.33, 0.0, 1.0).astype(np.float32)
                        # Exact 0.0 uncertainty for CRC-verified frames
                        uncert[~burst.erased] = 0.0
                        all_f = m.decode_soft(
                            torch.from_numpy(q_soft).unsqueeze(0),
                            torch.from_numpy(uncert).unsqueeze(0),
                        )[0].cpu().numpy()
                    else:
                        dec = StreamingCCodecDecoder(m, device="cpu")
                        feats = dec.push_indices(burst.idx, erased=burst.erased)
                        tail = dec.flush()
                        all_f = np.concatenate([feats, tail], axis=0) if len(feats) else tail
                    with StreamingFARGANSynthesizer() as syn:
                        p1 = syn.push_features(all_f)
                        p2 = syn.flush()
                    pcm = np.concatenate([p1, p2]) if len(p1) else p2
                    wav_b64 = pcm16_to_wav_b64(pcm, 16000)
                    dt_ms = round((time.perf_counter() - t0) * 1000, 1)
                    kind_lbl = f"Acoustic {cfg.bps:g} bps [{rescue_tag}]"
                    with self.lock:
                        iid = self.next_item_id
                        self.next_item_id += 1
                        self.rx_items.append({
                            "id": iid, "ts": round(time.time(), 2),
                            "kind": kind_lbl,
                            "from_call": burst.from_call or "UNKNOWN",
                            "snr_db": burst.snr_db,
                            "rx_pkts": burst.rx_pkts, "n_pkts": burst.n_pkts,
                            "reconstructed_frac": round(burst.reconstructed_frac, 3),
                            "decode_ms": dt_ms,
                            "voice_used": "Neutral 0-bit RX (Soft Fade)" if soft_bit_llrs is not None else "Neutral 0-bit RX",
                            "streamed_live": False,
                            "wav_b64": wav_b64,
                        })
                    self._qso_log("RX", burst.from_call or "UNKNOWN", kind_lbl, burst.snr_db, f"{burst.rx_pkts}/{burst.n_pkts}")
                    return

                sender = (burst.from_call or "UNKNOWN").upper()
                skey = (sender, burst.dims, burst.stride)
                with self.lock:
                    sess = self._rx_sessions.get(skey)
                    if sess is None:
                        sess = LiveStreamRxSession(sender, m, cfg, on_pcm=self.on_rx_pcm)
                        self._rx_sessions[skey] = sess
                sess.push_burst(burst)

            elif isinstance(burst, VoiceActorBurst):
                t0 = time.perf_counter()
                call = (burst.from_call or "UNKNOWN").upper()
                vname = self.call_voice_map.get(call, self.default_voice)
                vkey = KITTEN_VOICES.get(vname, "expr-voice-2-m")
                pcm24k, _sr = self.va_pool.synthesize_pcm24k(burst.ipa_ids, vkey, burst.tempo_code)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                with self.lock:
                    vsess = self._va_rx_sessions.get(call)
                    if vsess is None:
                        vsess = LiveVoiceActorRxSession(call, vname, on_pcm_16k=self.on_rx_pcm)
                        self._va_rx_sessions[call] = vsess
                    else:
                        vsess.voice_name = vname
                vsess.push_phrase(pcm24k, ipa_count=len(burst.ipa_ids), n_segs=burst.n_segs, dt_ms=dt_ms, snr_db=burst.snr_db)
        except Exception as e:
            with self.lock:
                self._log("ERROR", f"RX decode error: {e}")

    def audition_voice(self, voice_name: str, sample_text: str | None = None) -> bytes:
        """Synthesize a quick local 24 kHz WAV sample of any built-in OOB voice pack."""
        txt = sample_text or f"This is {self.from_call} testing Phonelink Voice Actor using the {voice_name} voice pack."
        vkey = KITTEN_VOICES.get(voice_name, "expr-voice-2-m")
        ids = self.va_pool.phonemize(txt)
        pcm24k, sr = self.va_pool.synthesize_pcm24k(ids, vkey, 1)
        return pcm16_to_wav_bytes(pcm24k, sr)

    # --- Live Streaming TX API (Acoustic frame-stream + Voice-Actor phrase-stream) ---

    def start_stream_tx(
        self,
        codec: str,
        *,
        live_tx: bool = True,
        block_cws: int | None = None,
        nato: bool = True,
    ):
        """Start a real-time streaming TX session (Acoustic OR Voice-Actor) while PTT is active."""
        self.cancel_stream_tx()
        if codec == "voice_actor_ctc":
            class _FastCtcTx:
                """Live clause-streaming Direct-IPA CTC TX (zero Whisper, ~224x RT)."""

                def __init__(self, outer):
                    self.outer = outer
                    self._q: queue.Queue[np.ndarray | None] = queue.Queue()
                    self._cancel = threading.Event()
                    self._lock = threading.Lock()
                    self._error: Exception | None = None
                    self.samples_in = 0
                    self.phrases_encoded = 0
                    self.pkts_sent = 0
                    self.wire_bytes = 0
                    self.ipa_count = 0
                    self._preview_pkts: list[bytes] = []
                    self._worker = threading.Thread(target=self._run, daemon=True)
                    self._worker.start()

                def push_pcm(self, chunk):
                    if self._cancel.is_set():
                        return
                    arr = np.asarray(chunk, dtype=np.int16).reshape(-1)
                    if len(arr):
                        with self._lock:
                            self.samples_in += len(arr)
                        self._q.put(arr.copy())

                def _emit_phrase(self, pcm: np.ndarray) -> None:
                    if len(pcm) < 3200:
                        return
                    rms = float(np.sqrt(np.mean((pcm.astype(np.float32) / 32768.0) ** 2)))
                    if rms < 0.004:
                        return
                    ipa_ids, tc = self.outer._encode_ipa_ctc_pcm16(pcm)
                    if not ipa_ids:
                        return
                    bid = self.outer._next_burst_id()
                    pkts = pack_voice_actor_packets(
                        ipa_ids, tempo_code=tc, mtu=self.outer.transport.current_mtu(), burst_id=bid
                    )
                    wb = sum(len(p) for p in pkts)
                    with self._lock:
                        self.phrases_encoded += 1
                        self.ipa_count += len(ipa_ids)
                        if live_tx:
                            self.pkts_sent += len(pkts)
                            self.wire_bytes += wb
                        else:
                            self._preview_pkts.extend(pkts)
                    if live_tx:
                        self.outer.transport.send_frames(pkts)
                        with self.outer.lock:
                            self.outer._log("TX-VA", f"Sent Direct-IPA phrase ({len(pkts)} pkts, {wb} B, {len(ipa_ids)} syms)")
                        self.outer._qso_log("TX", self.outer.from_call, "voice_actor_ctc", None, f"{len(pkts)}/{len(pkts)}")

                def _run(self) -> None:
                    seg_chunks: list[np.ndarray] = []
                    seg_len = 0
                    speech_samples = 0
                    silence_samples = 0
                    floor_rms = 0.008
                    min_phrase = int(1.6 * 16000)
                    max_phrase = int(5.0 * 16000)
                    pause_needed = int(0.38 * 16000)
                    try:
                        while not self._cancel.is_set():
                            item = self._q.get()
                            if item is None:
                                break
                            f = item.astype(np.float32) / 32768.0
                            rms = float(np.sqrt(np.mean(f * f))) if len(f) else 0.0
                            thresh = max(0.012, floor_rms * 2.4)
                            if rms >= thresh:
                                speech_samples += len(item)
                                silence_samples = 0
                            else:
                                floor_rms = 0.96 * floor_rms + 0.04 * rms
                                if speech_samples > 0:
                                    silence_samples += len(item)
                            seg_chunks.append(item)
                            seg_len += len(item)
                            if speech_samples == 0 and seg_len > 6400:
                                merged = np.concatenate(seg_chunks)[-5120:]
                                seg_chunks = [merged]
                                seg_len = len(merged)
                            hit_pause = speech_samples >= 4800 and seg_len >= min_phrase and silence_samples >= pause_needed
                            hit_max = speech_samples >= 4800 and seg_len >= max_phrase
                            if hit_pause or hit_max:
                                pcm = np.concatenate(seg_chunks)
                                seg_chunks = []
                                seg_len = 0
                                speech_samples = 0
                                silence_samples = 0
                                self._emit_phrase(pcm)
                        if not self._cancel.is_set() and seg_chunks:
                            self._emit_phrase(np.concatenate(seg_chunks))
                    except Exception as e:
                        self._error = e

                def stats(self):
                    with self._lock:
                        return {
                            "kind": "voice_actor_ctc",
                            "dur_s": round(self.samples_in / 16000.0, 1),
                            "phrases": self.phrases_encoded,
                            "pkts_sent": self.pkts_sent,
                            "wire_bytes": self.wire_bytes,
                            "live_tx": live_tx,
                            "text": "(direct IPA live stream — zero Whisper)",
                            "min_prob": 1.0,
                        }

                def finish(self):
                    t0 = time.perf_counter()
                    self._q.put(None)
                    self._worker.join(timeout=30.0)
                    enc_ms = round((time.perf_counter() - t0) * 1000, 1)
                    if self._error is not None:
                        raise self._error
                    dur_s = max(self.samples_in / 16000.0, 0.1)
                    if self.phrases_encoded == 0:
                        raise RuntimeError("No speech phonemes detected on TX mic")
                    if live_tx:
                        return [], {
                            "codec": "voice_actor_ctc", "dur_s": round(dur_s, 2),
                            "n_pkts": self.pkts_sent, "blocks": self.phrases_encoded,
                            "wire_bytes": self.wire_bytes,
                            "wire_bps": round(self.wire_bytes * 8 / dur_s, 1), "enc_ms": enc_ms,
                            "ipa_count": self.ipa_count, "streamed": True, "transmitted": True,
                        }
                    wb = sum(len(p) for p in self._preview_pkts)
                    return list(self._preview_pkts), {
                        "codec": "voice_actor_ctc", "dur_s": round(dur_s, 2),
                        "n_pkts": len(self._preview_pkts), "blocks": self.phrases_encoded,
                        "wire_bytes": wb, "wire_bps": round(wb * 8 / dur_s, 1), "enc_ms": enc_ms,
                        "ipa_count": self.ipa_count, "streamed": True, "transmitted": False,
                    }

                def cancel(self):
                    self._cancel.set()
                    self._q.put(None)
                    self._worker.join(timeout=3.0)

            csess = _FastCtcTx(self)
            self._active_tx = csess
            return csess

        if codec == "voice_actor":
            def _send_phrase(pkts: list[bytes], text: str, tx_r: dict) -> None:
                self.transport.send_frames(pkts)
                wb = sum(len(p) for p in pkts)
                warn = " [LOW CONF]" if tx_r.get("min_prob", 1.0) < 0.35 else ""
                with self.lock:
                    self._log("TX-VA", f"Sent phrase ({len(pkts)} pkts, {wb} B){warn}: {text!r}")
                self._qso_log("TX", self.from_call, "voice_actor", None, f"{len(pkts)}/{len(pkts)}", text)

            vsess = LiveVoiceActorTxSession(
                self.va_pool,
                mtu=self.transport.current_mtu(),
                live_tx=live_tx,
                nato=nato,
                next_burst_id=self._next_burst_id,
                on_send_phrase=_send_phrase,
            )
            self._active_tx = vsess
            return vsess

        self.refresh_codecs()
        entry = self.codec_by_key.get(codec)
        if entry is None:
            raise RuntimeError(f"Codec {codec} checkpoint not found in ./models/ or $PHONELINK_MODELS_DIR")
        m, cfg = entry
        if block_cws is None:
            block_cws = self.stream_block_cws

        def _send_block(pkts: list[bytes], n_lats: int) -> None:
            self.transport.send_frames(pkts)
            wb = sum(len(p) for p in pkts)
            with self.lock:
                self._log("TX-STREAM", f"Sent live {codec} block ({len(pkts)} pkts, {wb} B, {n_lats * cfg.stride * 10 / 1000:.2f}s)")
            if self.transport_kind == "loopback":
                with self.lock:
                    rem = self.reassembler.flush_expired(force=True)
                for b in rem:
                    self._decode_rx_burst(b)

        sess = LiveStreamTxSession(
            codec, m, cfg,
            mtu=self.transport.current_mtu(),
            live_tx=live_tx,
            block_cws=block_cws,
            next_burst_id=self._next_burst_id,
            on_send_block=_send_block,
        )
        self._active_tx = sess
        return sess

    def push_stream_tx_pcm(self, pcm_int16: np.ndarray) -> None:
        sess = self._active_tx
        if sess is not None:
            sess.push_pcm(pcm_int16)

    def stream_tx_stats(self) -> dict | None:
        sess = self._active_tx
        return sess.stats() if sess is not None else None

    def finish_stream_tx(self) -> dict:
        sess = self._active_tx
        self._active_tx = None
        if sess is None:
            raise RuntimeError("No active streaming TX session")
        preview_pkts, info = sess.finish()
        if not info["transmitted"]:
            self.pending_preview = {"frames": preview_pkts, "info": info}
        else:
            with self.lock:
                extra = f" | {info['text']!r}" if info.get("text") else ""
                self._log(
                    "TX",
                    f"Finished live {info['codec']} stream ({info['blocks']} blks, {info['n_pkts']} pkts, "
                    f"{info['wire_bytes']} B, {info['wire_bps']} bps, {info['dur_s']:.1f}s){extra}",
                )
            if info["codec"] != "voice_actor":
                self._qso_log("TX", self.from_call, info["codec"], None, f"{info['n_pkts']}/{info['n_pkts']}")
            if self.transport_kind == "loopback":
                self.flush_active_rx_streams()
        return info

    def cancel_stream_tx(self) -> None:
        sess = self._active_tx
        self._active_tx = None
        if sess is not None:
            sess.cancel()

    def configure_soft_rx(self, enabled: bool, device_id: str | None = None) -> None:
        with self.lock:
            if self.soft_rx_tap is not None:
                self.soft_rx_tap.stop()
                self.soft_rx_tap = None
            self.soft_rx_enabled = False
            self.soft_rx_device = device_id

        if not enabled:
            with self.lock:
                self._log("INFO", "Soft-RX Turbo Tap stopped")
            return

        tap = SoftRxAudioTap(
            device_id=device_id,
            group="PHONELINK",
            on_rescue=self._on_soft_rescue,
            on_log=lambda m: self._log("SOFT-RX", m),
        )
        tap.start()
        with self.lock:
            self.soft_rx_tap = tap
            self.soft_rx_enabled = True

    def configure(self, cfg: dict) -> dict:
        with self.lock:
            self.from_call = str(cfg.get("from_call", self.from_call)).strip().upper() or "N0CALL"
            self.d2g_mode = str(cfg.get("mode", self.d2g_mode)).strip()
            self.dup_ctrl = bool(cfg.get("dup_ctrl", self.dup_ctrl))
            self.loopback_loss = max(0.0, min(0.8, float(cfg.get("loopback_loss", self.loopback_loss))))
            self.default_voice = str(cfg.get("default_voice", self.default_voice))
            if "stream_block_cws" in cfg:
                self.stream_block_cws = max(1, min(6, int(cfg["stream_block_cws"])))
            if "call_voice_map" in cfg and isinstance(cfg["call_voice_map"], dict):
                self.call_voice_map = {str(k).upper(): str(v) for k, v in cfg["call_voice_map"].items()}
            kind = str(cfg.get("transport", self.transport_kind))
            self.d2g_host = str(cfg.get("d2g_host", self.d2g_host)).strip() or "127.0.0.1"
            self.d2g_cmd_port = int(cfg.get("d2g_cmd_port", self.d2g_cmd_port))
            self.d2g_kiss_port = int(cfg.get("d2g_kiss_port", self.d2g_kiss_port))

            self.transport.close()
            if kind == "data2g":
                cli = Data2GKissClient(
                    host=self.d2g_host, cmd_port=self.d2g_cmd_port, kiss_port=self.d2g_kiss_port,
                    group="PHONELINK", from_call=self.from_call, mode=self.d2g_mode, dup_ctrl=self.dup_ctrl,
                    on_rx_frame=self._on_rx_frame, on_status=self._on_status,
                )
                port_num = cli.connect(timeout=4.0)
                self.transport = cli
                self.transport_kind = "data2g"
                self._log("INFO", f"Connected to Data2G {self.d2g_host}:{self.d2g_cmd_port}/{self.d2g_kiss_port} | PHONELINK port {port_num} | mode {self.d2g_mode}")
            else:
                self.transport_kind = "loopback"
                self.transport = self._make_loopback()
                self._log("INFO", f"Loopback dry-run active | FROM {self.from_call} | mode {self.d2g_mode} | loss {self.loopback_loss:.0%}")

        if "soft_rx_enabled" in cfg:
            self.configure_soft_rx(bool(cfg["soft_rx_enabled"]), cfg.get("soft_rx_device"))
        return self.status_dict()

    def encode_and_maybe_tx(self, wav_bytes: bytes, codec: str, *, nato: bool = False, preview_only: bool = False) -> dict:
        self.refresh_codecs()
        mtu = self.transport.current_mtu()
        if codec in ("r8_225", "r9_150"):
            entry = self.codec_by_key.get(codec)
            if entry is None:
                raise RuntimeError(f"Codec {codec} checkpoint not found in ./models/ or $PHONELINK_MODELS_DIR")
            m, cfg = entry
            t0 = time.perf_counter()
            pcm = wav_bytes_to_16k_int16(wav_bytes)
            dur_s = len(pcm) / 16000.0
            with StreamingFARGANExtractor() as ext:
                feats = ext.push_pcm(pcm)
            enc = StreamingCCodecEncoder(m, device="cpu")
            idx1 = enc.push_features(feats)
            idx2 = enc.flush()
            idx = np.concatenate([idx1, idx2], axis=0) if len(idx1) else idx2
            if len(idx) == 0:
                raise RuntimeError("Recording too short (< 80 ms)")
            all_pkts: list[bytes] = []
            for s in range(0, len(idx), 120):
                bid = self._next_burst_id()
                all_pkts.extend(
                    pack_acoustic_block(idx[s:s + 120], mtu=mtu, burst_id=bid, stride=cfg.stride, zero_free=True)
                )
            enc_ms = round((time.perf_counter() - t0) * 1000, 1)
            wire_bytes = sum(len(p) for p in all_pkts)
            info = {
                "codec": codec, "dur_s": round(dur_s, 2), "n_pkts": len(all_pkts),
                "wire_bytes": wire_bytes, "wire_bps": round(wire_bytes * 8 / max(dur_s, 0.1), 1),
                "enc_ms": enc_ms, "transmitted": not preview_only,
            }
            if preview_only:
                self.pending_preview = {"frames": all_pkts, "info": info}
                return info
            self.transport.send_frames(all_pkts)
            with self.lock:
                self._log("TX", f"Sent {codec} ({len(all_pkts)} KISS pkts, {wire_bytes} B, {info['wire_bps']} bps, {dur_s:.1f}s audio)")
            if self.transport_kind == "loopback":
                self.flush_active_rx_streams()
            return info

        if codec == "voice_actor_ctc":
            t0 = time.perf_counter()
            pcm = wav_bytes_to_16k_int16(wav_bytes)
            dur_s = max(len(pcm) / 16000.0, 0.1)
            ipa_ids, tc = self._encode_ipa_ctc_pcm16(pcm)
            if not ipa_ids:
                raise RuntimeError("No speech phonemes detected on TX mic")
            bid = self._next_burst_id()
            pkts = pack_voice_actor_packets(ipa_ids, tempo_code=tc, mtu=mtu, burst_id=bid)
            enc_ms = round((time.perf_counter() - t0) * 1000, 1)
            wire_bytes = sum(len(p) for p in pkts)
            info = {
                "codec": "voice_actor_ctc", "dur_s": round(dur_s, 2), "n_pkts": len(pkts),
                "wire_bytes": wire_bytes, "wire_bps": round(wire_bytes * 8 / dur_s, 1),
                "enc_ms": enc_ms, "ipa_count": len(ipa_ids),
                "transmitted": not preview_only,
            }
            if preview_only:
                self.pending_preview = {"frames": pkts, "info": info}
                return info
            self.transport.send_frames(pkts)
            with self.lock:
                self._log("TX", f"Sent Direct-IPA CTC ({len(pkts)} pkts, {wire_bytes} B, {info['wire_bps']} bps, {enc_ms}ms)")
            if self.transport_kind == "loopback":
                self.flush_active_rx_streams()
            return info

        if codec == "voice_actor":
            t0 = time.perf_counter()
            pcm = wav_bytes_to_16k_int16(wav_bytes)
            tx_r = self.va_pool.transcribe_pcm16(pcm, prompt=NATO_PROMPT if nato else None, beam_size=3)
            text = str(tx_r.get("text", "")).strip()
            dur_s = max(float(tx_r.get("dur", len(pcm) / 16000.0)), 0.1)
            if not text:
                raise RuntimeError("No speech recognized on TX mic")
            ipa_ids = self.va_pool.phonemize(text)
            tc = quantize_tempo(len(ipa_ids) / dur_s)
            bid = self._next_burst_id()
            pkts = pack_voice_actor_packets(ipa_ids, tempo_code=tc, mtu=mtu, burst_id=bid)
            enc_ms = round((time.perf_counter() - t0) * 1000, 1)
            wire_bytes = sum(len(p) for p in pkts)
            info = {
                "codec": "voice_actor", "dur_s": round(dur_s, 2), "n_pkts": len(pkts),
                "wire_bytes": wire_bytes, "wire_bps": round(wire_bytes * 8 / dur_s, 1),
                "enc_ms": enc_ms, "text": text,
                "mean_prob": tx_r["mean_prob"], "min_prob": tx_r["min_prob"],
                "low_conf": tx_r["low_conf"], "ipa_count": len(ipa_ids),
                "transmitted": not preview_only,
            }
            if preview_only:
                self.pending_preview = {"frames": pkts, "info": info}
                return info
            self.transport.send_frames(pkts)
            with self.lock:
                self._log("TX", f"Sent Voice-Actor ({len(pkts)} pkts, {wire_bytes} B, {info['wire_bps']} bps): {text!r}")
            if self.transport_kind == "loopback":
                self.flush_active_rx_streams()
            return info
        raise ValueError(f"unknown codec: {codec!r}")

    def confirm_tx(self) -> dict:
        if not self.pending_preview:
            raise RuntimeError("No pending preview to transmit")
        p = self.pending_preview
        self.pending_preview = None
        self.transport.send_frames(p["frames"])
        info = dict(p["info"], transmitted=True)
        with self.lock:
            self._log("TX", f"Confirmed & sent {info['codec']} ({info['n_pkts']} pkts, {info['wire_bytes']} B)")
        self._qso_log("TX", self.from_call, info["codec"], None, f"{info['n_pkts']}/{info['n_pkts']}", info.get("text", ""))
        if self.transport_kind == "loopback":
            self.flush_active_rx_streams()
        return info

    def close(self) -> None:
        self.cancel_stream_tx()
        with self.lock:
            for sess in self._rx_sessions.values():
                sess.close()
            self._rx_sessions.clear()
            self._va_rx_sessions.clear()
        if self.soft_rx_tap is not None:
            self.soft_rx_tap.stop()
            self.soft_rx_tap = None
        self.va_pool.close()
        self.transport.close()

    def status_dict(self) -> dict:
        self.refresh_codecs()
        va_ok = voice_actor_available()
        ctc_ok = voice_actor_ctc_available()
        codecs = (
            (["voice_actor_ctc"] if ctc_ok else [])
            + (["voice_actor"] if va_ok else [])
            + list(self.codec_by_key.keys())
        )
        return {
            "transport": self.transport_kind,
            "connected": self.transport.connected,
            "from_call": self.from_call,
            "mode": self.d2g_mode,
            "dup_ctrl": self.dup_ctrl,
            "mtu": self.transport.current_mtu(),
            "loopback_loss": self.loopback_loss,
            "d2g_host": self.d2g_host,
            "d2g_cmd_port": self.d2g_cmd_port,
            "d2g_kiss_port": self.d2g_kiss_port,
            "default_voice": self.default_voice,
            "call_voice_map": self.call_voice_map,
            "codecs": codecs,
            "voice_actor_available": va_ok,
            "soft_rx_available": data2g_available(),
            "soft_rx_priors": sorted(find_prior_checkpoints().keys()),
            "soft_rx_enabled": self.soft_rx_enabled,
            "soft_rx_device": self.soft_rx_device,
            "stream_block_cws": self.stream_block_cws,
            "last_heard_call": self.last_heard_call,
            "last_heard_snr": self.last_heard_snr,
            "modes": list(self.transport.modes.keys()),
            "voices": list(KITTEN_VOICES.keys()),
            "events": list(self.events)[-30:],
            "rx_items": list(self.rx_items),
        }


HTML_UI = """<!doctype html>
<html><head><meta charset="utf-8"><title>Phonelink On-Air PTT Client (Data2G KISS)</title>
<style>
  body { font-family: system-ui, sans-serif; background:#0f131a; color:#e6edf3; max-width:980px; margin:20px auto; padding:0 16px; }
  h2 { margin:0 0 12px; display:flex; align-items:center; gap:10px; }
  .pill { font-size:12px; padding:3px 9px; border-radius:99px; background:#1f6feb33; color:#79c0ff; border:1px solid #388bfd55; }
  .pill.warn { background:#d2992233; color:#f2cc60; border-color:#d2992288; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
  .card { background:#161b22; border:1px solid #30363d; border-radius:10px; padding:14px; margin-bottom:14px; }
  label { display:block; font-size:12px; color:#8b949e; margin-top:8px; }
  input, select { width:100%; box-sizing:border-box; padding:7px 9px; border-radius:6px; border:1px solid #30363d; background:#0d1117; color:#e6edf3; margin-top:3px; }
  button { padding:9px 14px; border-radius:8px; border:1px solid #30363d; background:#21262d; color:#e6edf3; cursor:pointer; font-weight:600; }
  button:hover { background:#30363d; }
  button.ptt { width:100%; padding:18px; font-size:17px; background:#1f6feb; border-color:#388bfd; margin-top:10px; }
  button.ptt.rec { background:#da3633; border-color:#f85149; }
  .row { display:flex; gap:10px; align-items:center; }
  .rx-item { border:1px solid #30363d; background:#0d1117; border-radius:8px; padding:10px; margin-top:8px; }
  .log { font-family:monospace; font-size:12px; max-height:160px; overflow:auto; background:#0d1117; padding:8px; border-radius:6px; color:#8b949e; }
  #previewBox { display:none; border:1px solid #d29922; background:#d2992218; padding:10px; border-radius:8px; margin-top:10px; }
</style></head>
<body>
  <h2>Phonelink On-Air PTT Client <span id="badge" class="pill">Loading...</span></h2>
  <div class="grid">
    <div class="card">
      <div style="font-weight:700">1. Transport & Data2G KISS (`PHONELINK` group)</div>
      <label>Transport Mode</label>
      <select id="transport">
        <option value="loopback">Loopback (Safe Offline Dry-Run)</option>
        <option value="data2g">Live Data2G v1.0 KISS (127.0.0.1:8300 / 8100)</option>
      </select>
      <div class="row">
        <div style="flex:1"><label>My Callsign (Data2G FROM metadata)</label><input id="from_call" value="N0CALL"></div>
        <div style="flex:1"><label>Data2G Submode</label><select id="mode"></select></div>
      </div>
      <div class="row">
        <div style="flex:1"><label>Loopback Loss (<span id="lossLbl">0%</span>)</label><input id="loss" type="range" min="0" max="60" value="0"></div>
        <div style="flex:1"><label><input type="checkbox" id="dup_ctrl" style="width:auto"> DUP Control (+3 dB)</label></div>
      </div>
      <div class="row" style="margin-top:8px">
        <div style="flex:1"><label>Data2G Host</label><input id="d2g_host" value="127.0.0.1"></div>
        <div style="width:90px"><label>Cmd</label><input id="d2g_cmd" value="8300"></div>
        <div style="width:90px"><label>KISS</label><input id="d2g_kiss" value="8100"></div>
      </div>
      <button style="margin-top:10px;width:100%" onclick="applyConfig()">Apply / Connect Transport</button>
    </div>

    <div class="card">
      <div style="font-weight:700">2. Codec, Voice Pack & Push-To-Talk</div>
      <div class="row">
        <div style="flex:1"><label>TX Codec</label><select id="codec"></select></div>
        <div style="flex:1"><label>Default RX Voice Pack (1 KB OOB)</label><select id="voice"></select></div>
      </div>
      <div class="row" style="margin-top:8px">
        <label style="margin:0"><input type="checkbox" id="nato" checked style="width:auto"> NATO Callsign Prompt (Voice-Actor)</label>
        <label style="margin:0"><input type="checkbox" id="confirmTx" checked style="width:auto"> Preview before TX</label>
      </div>
      <button id="pttBtn" class="ptt">Hold or Click to Record (Spacebar)</button>
      <div id="txStatus" style="font-size:13px;color:#8b949e;margin-top:8px">Idle. Click PTT to record an over.</div>
      <div id="previewBox">
        <div id="previewText" style="font-size:13px;margin-bottom:8px"></div>
        <div class="row">
          <button style="background:#238636;border-color:#2ea043" onclick="confirmSend()">Transmit Over RF / Loopback</button>
          <button onclick="document.getElementById('previewBox').style.display='none'">Cancel</button>
        </div>
      </div>
    </div>
  </div>

  <div class="card">
    <div class="row" style="justify-content:space-between">
      <div style="font-weight:700">Received Overs (Auto-play enabled)</div>
      <label style="margin:0"><input type="checkbox" id="autoplay" checked style="width:auto"> Auto-play new RX</label>
    </div>
    <div id="rxList" style="margin-top:8px;color:#8b949e">No overs received yet.</div>
  </div>

  <div class="card">
    <div style="font-weight:700;margin-bottom:6px">Data2G / Transport Event Log</div>
    <div id="evLog" class="log"></div>
  </div>

<script>
let audioCtx = null, mediaStream = null, recNode = null, pcmChunks = [], recording = false;
let seenRxIds = new Set();

document.getElementById('loss').oninput = e => { document.getElementById('lossLbl').textContent = e.target.value + '%'; };

async function pollStatus(init=false) {
  const s = await (await fetch('/api/status')).json();
  const b = document.getElementById('badge');
  b.textContent = s.transport === 'data2g' ? `LIVE DATA2G (${s.mode}, MTU ${s.mtu}B)` : `LOOPBACK DRY-RUN (${s.mode}, loss ${Math.round(s.loopback_loss*100)}%)`;
  b.className = s.transport === 'data2g' ? 'pill warn' : 'pill';
  if (init) {
    const ms = document.getElementById('mode'); ms.innerHTML = s.modes.map(m => `<option value="${m}">${m}</option>`).join(''); ms.value = s.mode;
    const cs = document.getElementById('codec');
    const labels = {voice_actor:'Voice-Actor Huffman IPA (~88 bps, 24kHz)', r8_225:'Acoustic r8-stream (225 bps, 320ms)', r9_150:'Acoustic r9-stream (150 bps, 320ms)'};
    cs.innerHTML = s.codecs.map(c => `<option value="${c}">${labels[c]||c}</option>`).join('');
    const vs = document.getElementById('voice'); vs.innerHTML = s.voices.map(v => `<option value="${v}">${v}</option>`).join(''); vs.value = s.default_voice;
    document.getElementById('from_call').value = s.from_call;
    document.getElementById('transport').value = s.transport;
  }
  document.getElementById('evLog').innerHTML = s.events.slice().reverse().map(e => `[${e.kind}] ${e.msg}`).join('<br>');
  const rl = document.getElementById('rxList');
  if (!s.rx_items.length) return;
  const items = s.rx_items.slice().reverse();
  let newAudio = null;
  rl.innerHTML = items.map(it => {
    const recTag = it.reconstructed_frac > 0 ? `<span class="pill warn">infilled ${Math.round(it.reconstructed_frac*100)}%</span>` : '';
    const snr = it.snr_db !== null ? `${it.snr_db >= 0 ? '+' : ''}${Number(it.snr_db).toFixed(1)} dB` : '—';
    if (!seenRxIds.has(it.id)) { seenRxIds.add(it.id); if (!newAudio) newAudio = it.wav_b64; }
    return `<div class="rx-item">
      <div class="row" style="justify-content:space-between;margin-bottom:6px">
        <div><b>FROM ${it.from_call}</b> · ${it.kind} · SNR ${snr} · pkts ${it.rx_pkts}/${it.n_pkts} · ${it.voice_used} · ${it.decode_ms}ms ${recTag}</div>
      </div>
      <audio controls style="width:100%" src="data:audio/wav;base64,${it.wav_b64}"></audio>
    </div>`;
  }).join('');
  if (newAudio && !init && document.getElementById('autoplay').checked) {
    new Audio('data:audio/wav;base64,' + newAudio).play().catch(() => {});
  }
}

async function applyConfig() {
  const body = {
    transport: document.getElementById('transport').value,
    from_call: document.getElementById('from_call').value,
    mode: document.getElementById('mode').value,
    dup_ctrl: document.getElementById('dup_ctrl').checked,
    loopback_loss: Number(document.getElementById('loss').value) / 100.0,
    default_voice: document.getElementById('voice').value,
    d2g_host: document.getElementById('d2g_host').value,
    d2g_cmd_port: Number(document.getElementById('d2g_cmd').value),
    d2g_kiss_port: Number(document.getElementById('d2g_kiss').value),
  };
  const r = await fetch('/api/config', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
  const j = await r.json();
  if (!r.ok) alert('Config error: ' + (j.error || r.statusText));
  pollStatus(false);
}

function encodeWav16k(floatBuf, inRate) {
  const ratio = inRate / 16000;
  const outLen = Math.floor(floatBuf.length / ratio);
  const pcm = new Int16Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const s = Math.max(-1, Math.min(1, floatBuf[Math.floor(i * ratio)]));
    pcm[i] = s < 0 ? s * 32768 : s * 32767;
  }
  const ab = new ArrayBuffer(44 + pcm.byteLength), dv = new DataView(ab);
  const ws = (o, str) => { for (let i = 0; i < str.length; i++) dv.setUint8(o + i, str.charCodeAt(i)); };
  ws(0,'RIFF'); dv.setUint32(4, 36 + pcm.byteLength, true); ws(8,'WAVE'); ws(12,'fmt ');
  dv.setUint32(16,16,true); dv.setUint16(20,1,true); dv.setUint16(22,1,true);
  dv.setUint32(24,16000,true); dv.setUint32(28,32000,true); dv.setUint16(32,2,true); dv.setUint16(34,16,true);
  ws(36,'data'); dv.setUint32(40, pcm.byteLength, true);
  new Int16Array(ab, 44).set(pcm);
  return ab;
}

async function toggleRec() {
  const btn = document.getElementById('pttBtn');
  if (!recording) {
    pcmChunks = [];
    mediaStream = await navigator.mediaDevices.getUserMedia({audio:true});
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const src = audioCtx.createMediaStreamSource(mediaStream);
    recNode = audioCtx.createScriptProcessor(4096, 1, 1);
    recNode.onaudioprocess = e => pcmChunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
    src.connect(recNode); recNode.connect(audioCtx.destination);
    recording = true; btn.classList.add('rec'); btn.textContent = 'Recording... Click or Press Space to Stop';
    document.getElementById('txStatus').textContent = 'Listening to microphone...';
  } else {
    recording = false; btn.classList.remove('rec'); btn.textContent = 'Hold or Click to Record (Spacebar)';
    recNode.disconnect(); mediaStream.getTracks().forEach(t => t.stop());
    const tot = pcmChunks.reduce((a, b) => a + b.length, 0);
    const merged = new Float32Array(tot); let off = 0;
    for (const c of pcmChunks) { merged.set(c, off); off += c.length; }
    const wav = encodeWav16k(merged, audioCtx.sampleRate);
    audioCtx.close();
    const b64 = btoa(String.fromCharCode(...new Uint8Array(wav)));
    document.getElementById('txStatus').textContent = 'Encoding...';
    const codec = document.getElementById('codec').value;
    const preview = document.getElementById('confirmTx').checked;
    const nato = document.getElementById('nato').checked;
    const r = await fetch('/api/tx', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({wav_b64:b64, codec, nato, preview_only:preview})});
    const j = await r.json();
    if (!r.ok) { document.getElementById('txStatus').textContent = 'Error: ' + (j.error || r.statusText); return; }
    if (preview) {
      const warn = (j.min_prob !== undefined && j.min_prob < 0.35) ? ' ⚠️ LOW TX CONFIDENCE — check mic noise!' : '';
      const txt = j.text ? `<b>Heard:</b> "${j.text}" (mean conf ${j.mean_prob}, min ${j.min_prob})${warn}<br>` : '';
      document.getElementById('previewText').innerHTML = `${txt}<b>${j.codec}</b>: ${j.dur_s}s audio → ${j.n_pkts} KISS pkts (${j.wire_bytes} B = <b>${j.wire_bps} bps</b>, encoded in ${j.enc_ms} ms)`;
      document.getElementById('previewBox').style.display = 'block';
      document.getElementById('txStatus').textContent = 'Ready to transmit (awaiting confirmation).';
    } else {
      document.getElementById('txStatus').textContent = `Transmitted ${j.n_pkts} pkts (${j.wire_bytes} B, ${j.wire_bps} bps) in ${j.enc_ms} ms.`;
      pollStatus(false);
    }
  }
}

async function confirmSend() {
  document.getElementById('previewBox').style.display = 'none';
  const r = await fetch('/api/tx_confirm', {method:'POST'});
  const j = await r.json();
  document.getElementById('txStatus').textContent = r.ok ? `Transmitted ${j.n_pkts} pkts (${j.wire_bytes} B, ${j.wire_bps} bps).` : ('Error: ' + j.error);
  pollStatus(false);
}

document.getElementById('pttBtn').onclick = toggleRec;
window.addEventListener('keydown', e => { if (e.code === 'Space' && e.target.tagName !== 'INPUT' && !e.repeat) { e.preventDefault(); toggleRec(); } });
pollStatus(true);
setInterval(() => pollStatus(false), 1500);
</script></body></html>"""


def make_handler(state: PhonelinkAirState):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, obj: dict, code: int = 200):
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = HTML_UI.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/status":
                self._send_json(state.status_dict())
            else:
                self.send_error(404)

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8")) if raw else {}
                if self.path == "/api/config":
                    self._send_json(state.configure(body))
                elif self.path == "/api/tx":
                    wav_bytes = base64.b64decode(body["wav_b64"])
                    res = state.encode_and_maybe_tx(
                        wav_bytes,
                        codec=body.get("codec", "r8_225"),
                        nato=bool(body.get("nato", True)),
                        preview_only=bool(body.get("preview_only", True)),
                    )
                    self._send_json(res)
                elif self.path == "/api/tx_confirm":
                    self._send_json(state.confirm_tx())
                else:
                    self.send_error(404)
            except Exception as e:
                self._send_json({"error": str(e)}, code=400)

    return Handler


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (keep 127.0.0.1 for local trust)")
    ap.add_argument("--port", type=int, default=8795)
    args = ap.parse_args(argv)
    state = PhonelinkAirState(warmup_voice_actor=True)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"Phonelink On-Air PTT Client listening on http://{args.host}:{args.port}/", flush=True)
    print(f"Loaded codecs: {state.status_dict()['codecs']}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        state.close()


if __name__ == "__main__":
    main()
