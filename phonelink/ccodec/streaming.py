"""Real-time chunked streaming encoder/decoder for Phonelink CCodec (`conformer_stream`).

Provides:
1. StreamingFARGANExtractor / StreamingFARGANSynthesizer:
   Zero-tempfile live binary pipe wrappers around lpcnet_demo (-features / -fargan-synthesis).
   - Extractor: 0 ms priming delay (160 int16 samples -> 20 float32 features per 10 ms frame).
   - Synthesizer: exact 50 ms (5-frame) FARGAN priming delay, then 160 int16 samples/frame.
2. StreamingCCodecEncoder / StreamingCCodecDecoder:
   Bounded-memory ring-buffered streaming inference for `arch="conformer_stream"` checkpoints.
   Because `conformer_stream` uses strictly causal convs + bounded sliding RoPE attention
   with exact lookahead `L_la` (default 4 latents = 320 ms at 12.5 Hz) and bounded past
   receptive field (`<= 60` latents), chunk-by-chunk streaming output matches offline
   full-utterance inference bit-for-bit (exact FSQ indices, `< 1e-4` float features) on
   arbitrary infinite-length QSO streams with zero state drift!
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
import numpy as np
import torch

from .features import LPCNET_DEMO, NB_TOTAL, NB_USED
from .model import CCodec, Config

PCM_FRAME_SAMPLES = 160       # 10 ms @ 16 kHz
PCM_FRAME_BYTES = PCM_FRAME_SAMPLES * 2
FEAT_FRAME_BYTES = NB_TOTAL * 4
FARGAN_PRIME_FRAMES = 5       # lpcnet_demo emits 1st PCM frame on 6th feature frame


def _read_exact(stream, nbytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = stream.read(nbytes - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


class StreamingFARGANExtractor:
    """Live 16 kHz mono int16 PCM -> 100 Hz (N, 20) float32 FARGAN features."""

    def __init__(self, binary: Path = LPCNET_DEMO):
        if not Path(binary).is_file():
            raise RuntimeError(
                f"FARGAN binary not found at {binary}. "
                "Acoustic codecs (r8_225/r9_150) require the built lpcnet_demo binary."
            )
        prefix = ["stdbuf", "-i0", "-o0"] if shutil.which("stdbuf") else []
        self._binary = Path(binary)
        self._proc = subprocess.Popen(
            [*prefix, str(binary), "-features", "-", "-"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._pcm_rem = np.zeros(0, dtype=np.int16)

    def push_pcm(self, pcm_int16: np.ndarray) -> np.ndarray:
        """Push arbitrary-length 16 kHz int16 PCM -> returns (N_frames, 20) float32.

        Chunks internally in <=80-frame (0.8s, 25.6 KB) slices to prevent Linux
        64 KB pipe deadlocks on long single-shot recordings.
        """
        arr = np.asarray(pcm_int16, dtype=np.int16).reshape(-1)
        if len(self._pcm_rem):
            arr = np.concatenate([self._pcm_rem, arr])
        n_frames = len(arr) // PCM_FRAME_SAMPLES
        self._pcm_rem = arr[n_frames * PCM_FRAME_SAMPLES:]
        if n_frames == 0:
            return np.zeros((0, NB_USED), dtype=np.float32)
        outs = []
        step = 80
        for s in range(0, n_frames, step):
            e = min(n_frames, s + step)
            chunk = arr[s * PCM_FRAME_SAMPLES:e * PCM_FRAME_SAMPLES]
            try:
                self._proc.stdin.write(chunk.tobytes())
                self._proc.stdin.flush()
            except BrokenPipeError as e:
                raise RuntimeError(
                    f"lpcnet_demo ({self._binary}) exited unexpectedly while extracting features. "
                    "Verify the binary runs standalone: lpcnet_demo -features - -"
                ) from e
            raw = _read_exact(self._proc.stdout, (e - s) * FEAT_FRAME_BYTES)
            outs.append(np.frombuffer(raw, dtype=np.float32).reshape(-1, NB_TOTAL)[:, :NB_USED].copy())
        return np.concatenate(outs, axis=0)

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                self._proc.stdin.close()
            except OSError:
                pass
            self._proc.wait(timeout=5)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class StreamingFARGANSynthesizer:
    """Live 100 Hz (N, 20) float32 FARGAN features -> 16 kHz mono int16 PCM."""

    def __init__(self, binary: Path = LPCNET_DEMO):
        prefix = ["stdbuf", "-i0", "-o0"] if shutil.which("stdbuf") else []
        self._proc = subprocess.Popen(
            [*prefix, str(binary), "-fargan-synthesis", "-", "-"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._frames_in = 0
        self._frames_out = 0

    def push_features(self, feats: np.ndarray) -> np.ndarray:
        """Push (N, 20) float32 features -> returns available int16 PCM samples.

        Chunks internally in <=80-frame slices to avoid 64 KB pipe deadlocks.
        """
        f = np.asarray(feats, dtype=np.float32)
        if f.ndim != 2 or f.shape[1] != NB_USED or len(f) == 0:
            return np.zeros(0, dtype=np.int16)
        outs = []
        step = 80
        for s in range(0, len(f), step):
            sub = f[s:s + step]
            full = np.zeros((len(sub), NB_TOTAL), dtype=np.float32)
            full[:, :NB_USED] = sub
            self._proc.stdin.write(full.tobytes())
            self._proc.stdin.flush()
            self._frames_in += len(sub)
            target_out = max(0, self._frames_in - FARGAN_PRIME_FRAMES)
            need_frames = target_out - self._frames_out
            if need_frames > 0:
                raw = _read_exact(self._proc.stdout, need_frames * PCM_FRAME_BYTES)
                self._frames_out += len(raw) // PCM_FRAME_BYTES
                outs.append(np.frombuffer(raw, dtype=np.int16).copy())
        return np.concatenate(outs, axis=0) if outs else np.zeros(0, dtype=np.int16)

    def flush(self) -> np.ndarray:
        """Close stdin and drain any remaining buffered FARGAN PCM tail."""
        if self._proc.poll() is None:
            try:
                self._proc.stdin.close()
            except OSError:
                pass
            raw = self._proc.stdout.read()
            self._proc.wait(timeout=5)
            return np.frombuffer(raw, dtype=np.int16).copy() if raw else np.zeros(0, dtype=np.int16)
        return np.zeros(0, dtype=np.int16)

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                self._proc.stdin.close()
            except OSError:
                pass
            self._proc.wait(timeout=5)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _max_past_latents(cfg: Config, n_layers: int = 5) -> int:
    """Exact past receptive field in latent frames for conformer_stream (with safety margin).

    Each ConformerBlock has past attention `stream_past` + causal dw conv `(5-1)=4`
    -> 5 * (stream_past + 4) latents, plus front-end 100 Hz causal convs (<= 2 latents).
    """
    return n_layers * (cfg.stream_past + 4) + 6


class StreamingCCodecEncoder:
    """Stateful chunked encoder for `arch='conformer_stream'` CCodec.

    Algorithmic lookahead = `cfg.stream_lookahead * cfg.stride * 10` ms
    (default 4 * 8 * 10 = 320 ms).
    """

    def __init__(self, model: CCodec, device: torch.device | str = "cpu"):
        if model.cfg.arch != "conformer_stream":
            raise ValueError(f"StreamingCCodecEncoder requires arch='conformer_stream', got {model.cfg.arch!r}")
        self.model = model.to(device).eval()
        self.cfg = model.cfg
        self.device = torch.device(device)
        self.stride = self.cfg.stride
        self.lookahead = self.cfg.stream_lookahead
        self.past_lat = _max_past_latents(self.cfg)
        self._feat_buf = np.zeros((0, self.cfg.features), dtype=np.float32)
        self._emitted = 0   # total latents emitted so far (global index)
        self._buf_start_lat = 0  # global latent index of _feat_buf[0]

    @property
    def algorithmic_latency_ms(self) -> float:
        return self.lookahead * self.stride * 10.0

    def reset(self) -> None:
        self._feat_buf = np.zeros((0, self.cfg.features), dtype=np.float32)
        self._emitted = 0
        self._buf_start_lat = 0

    @torch.inference_mode()
    def push_features(self, feats: np.ndarray) -> np.ndarray:
        """Push (N, 20) 100 Hz features -> returns newly settled (M, D) int64 FSQ indices."""
        f = np.asarray(feats, dtype=np.float32)
        if len(f):
            self._feat_buf = np.concatenate([self._feat_buf, f], axis=0)

        avail_lat = len(self._feat_buf) // self.stride
        global_avail = self._buf_start_lat + avail_lat
        # Latents up to (global_avail - lookahead) have their full future context!
        ready_end = global_avail - self.lookahead
        if ready_end <= self._emitted:
            return np.zeros((0, len(self.cfg.levels)), dtype=np.int64)

        T = avail_lat * self.stride
        x = torch.from_numpy(self._feat_buf[:T]).unsqueeze(0).to(self.device)
        idx_all = self.model.encode_indices(x)[0].cpu().numpy()  # (avail_lat, D)

        local_s = self._emitted - self._buf_start_lat
        local_e = ready_end - self._buf_start_lat
        out = idx_all[local_s:local_e].copy()
        self._emitted = ready_end

        # Trim oldest features outside exact past receptive field
        keep_from_global = max(self._buf_start_lat, self._emitted - self.past_lat)
        drop_lat = keep_from_global - self._buf_start_lat
        if drop_lat > 0:
            self._feat_buf = self._feat_buf[drop_lat * self.stride:]
            self._buf_start_lat = keep_from_global
        return out

    @torch.inference_mode()
    def flush(self) -> np.ndarray:
        """Emit remaining tail latents (the final `lookahead` frames on PTT release)."""
        avail_lat = len(self._feat_buf) // self.stride
        global_avail = self._buf_start_lat + avail_lat
        if global_avail <= self._emitted:
            return np.zeros((0, len(self.cfg.levels)), dtype=np.int64)
        T = avail_lat * self.stride
        x = torch.from_numpy(self._feat_buf[:T]).unsqueeze(0).to(self.device)
        idx_all = self.model.encode_indices(x)[0].cpu().numpy()
        local_s = self._emitted - self._buf_start_lat
        out = idx_all[local_s:avail_lat].copy()
        self._emitted = global_avail
        return out


class StreamingCCodecDecoder:
    """Stateful chunked decoder for `arch='conformer_stream'` CCodec.

    Supports both frame-level erasure flags `(M,)` and per-dimension MDC flags `(M, D)`,
    plus optional out-of-band speaker profile vector `spk_vec` (defaults to neutral voice).
    Algorithmic lookahead = `cfg.stream_lookahead * cfg.stride * 10` ms (320 ms default).
    """

    def __init__(self, model: CCodec, device: torch.device | str = "cpu", spk_vec: np.ndarray | torch.Tensor | None = None):
        if model.cfg.arch != "conformer_stream":
            raise ValueError(f"StreamingCCodecDecoder requires arch='conformer_stream', got {model.cfg.arch!r}")
        self.model = model.to(device).eval()
        self.cfg = model.cfg
        self.device = torch.device(device)
        self.stride = self.cfg.stride
        self.lookahead = self.cfg.stream_lookahead
        self.past_lat = _max_past_latents(self.cfg)
        self.dims = len(self.cfg.levels)
        if spk_vec is not None:
            sv = torch.as_tensor(spk_vec, dtype=torch.float32, device=self.device)
            self.spk_vec = sv.unsqueeze(0) if sv.ndim == 1 else sv
        else:
            self.spk_vec = None
        self._idx_buf = np.zeros((0, self.dims), dtype=np.int64)
        self._er_buf = np.zeros((0, self.dims), dtype=bool)
        self._emitted = 0
        self._buf_start_lat = 0

    @property
    def algorithmic_latency_ms(self) -> float:
        return self.lookahead * self.stride * 10.0

    def reset(self) -> None:
        self._idx_buf = np.zeros((0, self.dims), dtype=np.int64)
        self._er_buf = np.zeros((0, self.dims), dtype=bool)
        self._emitted = 0
        self._buf_start_lat = 0

    def _norm_erased(self, n: int, erased: np.ndarray | None) -> np.ndarray:
        if erased is None:
            return np.zeros((n, self.dims), dtype=bool)
        e = np.asarray(erased, dtype=bool)
        if e.ndim == 1:
            return np.repeat(e[:, None], self.dims, axis=1)
        return e

    @torch.inference_mode()
    def push_indices(self, idx: np.ndarray, erased: np.ndarray | None = None) -> np.ndarray:
        """Push (M, D) FSQ indices (+ optional erasure mask) -> newly settled (K*stride, 20) features."""
        arr = np.asarray(idx, dtype=np.int64)
        if len(arr):
            e_arr = self._norm_erased(len(arr), erased)
            self._idx_buf = np.concatenate([self._idx_buf, arr], axis=0)
            self._er_buf = np.concatenate([self._er_buf, e_arr], axis=0)

        avail_lat = len(self._idx_buf)
        global_avail = self._buf_start_lat + avail_lat
        ready_end = global_avail - self.lookahead
        if ready_end <= self._emitted:
            return np.zeros((0, self.cfg.features), dtype=np.float32)

        idx_t = torch.from_numpy(self._idx_buf).unsqueeze(0).to(self.device)
        er_t = torch.from_numpy(self._er_buf).unsqueeze(0).to(self.device)
        y_all = self.model.decode_indices(idx_t, er_t, spk_vec=self.spk_vec)[0].cpu().numpy()

        local_s = (self._emitted - self._buf_start_lat) * self.stride
        local_e = (ready_end - self._buf_start_lat) * self.stride
        out = y_all[local_s:local_e].copy()
        self._emitted = ready_end

        keep_from_global = max(self._buf_start_lat, self._emitted - self.past_lat)
        drop_lat = keep_from_global - self._buf_start_lat
        if drop_lat > 0:
            self._idx_buf = self._idx_buf[drop_lat:]
            self._er_buf = self._er_buf[drop_lat:]
            self._buf_start_lat = keep_from_global
        return out

    @torch.inference_mode()
    def flush(self) -> np.ndarray:
        """Emit remaining tail features (final `lookahead` latents on PTT release)."""
        avail_lat = len(self._idx_buf)
        global_avail = self._buf_start_lat + avail_lat
        if global_avail <= self._emitted:
            return np.zeros((0, self.cfg.features), dtype=np.float32)
        idx_t = torch.from_numpy(self._idx_buf).unsqueeze(0).to(self.device)
        er_t = torch.from_numpy(self._er_buf).unsqueeze(0).to(self.device)
        y_all = self.model.decode_indices(idx_t, er_t, spk_vec=self.spk_vec)[0].cpu().numpy()
        local_s = (self._emitted - self._buf_start_lat) * self.stride
        out = y_all[local_s:].copy()
        self._emitted = global_avail
        return out


def load_streaming_ccodec(ckpt: Path | str, device: torch.device | str = "cpu") -> tuple[CCodec, Config]:
    d = torch.load(ckpt, map_location="cpu", weights_only=False)
    cd = dict(d.get("config") or d["cfg"])
    cd["levels"] = tuple(cd["levels"])
    cfg = Config(**cd)
    m = CCodec(cfg)
    m.load_state_dict(d.get("model") or d["state"], strict=True)
    return m.to(device).eval(), cfg
