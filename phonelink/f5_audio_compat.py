"""ROCm-compatible PCM WAV input for the isolated Phonelink F5-TTS runner.

TorchAudio 2.9 delegates audio reads to TorchCodec. Some published TorchCodec
Linux wheels depend on CUDA libnvrtc even when PyTorch itself is ROCm.
Approved Phonelink clips are integer PCM WAV; use SoundFile (already installed)
to bypass this optional incompatible binary.

The override is opt-in, process-local, and does not edit the upstream F5
checkout, installed libraries, or existing speech recordings.
"""
from __future__ import annotations

import os
from pathlib import Path


def load_pcm_wav(
    filepath: str | os.PathLike[str],
    *,
    frame_offset: int = 0,
    num_frames: int = -1,
    normalize: bool = True,
    channels_first: bool = True,
    format: str | None = None,
    **kwargs,
):
    """Return channel-first float32 tensor and sample rate like torchaudio.load."""
    import numpy as np
    import soundfile as sf
    import torch

    if not isinstance(filepath, (str, os.PathLike)):
        raise TypeError("F5 audio input must be a filesystem WAV path")
    p = Path(filepath)
    if p.suffix.lower() != ".wav" or (format is not None and format.lower() != "wav"):
        raise ValueError("Phonelink F5 expects a WAV file")
    if not normalize:
        raise ValueError("Phonelink F5 requires normalized float32 PCM audio")
    if frame_offset < 0 or num_frames < -1:
        raise ValueError("invalid audio frame range")
    if kwargs:
        raise ValueError("unexpected audio loader options: " + ", ".join(sorted(kwargs)))
    info = sf.info(str(p))
    if info.format != "WAV" or info.subtype not in ("PCM_16", "PCM_24", "PCM_32"):
        raise ValueError(f"expected integer PCM WAV, got {info.format}/{info.subtype}")
    stop = None if num_frames == -1 else frame_offset + num_frames
    samples, sr = sf.read(
        str(p), start=frame_offset, stop=stop, dtype="float32",
        always_2d=True,
    )
    if samples.ndim != 2 or not samples.size:
        raise ValueError("no samples in F5 WAV")
    if channels_first:
        samples = np.ascontiguousarray(samples.T)
    return torch.from_numpy(samples), int(sr)


def install_pcm_wav_backend() -> None:
    """Scope TorchAudio WAV reads to the local PCM reader in this subprocess."""
    import torchaudio
    torchaudio.load = load_pcm_wav
