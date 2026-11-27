#!/usr/bin/env python3
"""Compatibility entrypoint for Phonelink's approved PCM WAV F5 training.

Keep the pinned external F5 checkout untouched. Avoid a CUDA-linked
TorchCodec backend for audio input when running PyTorch under ROCm and cap
worker count to avoid spawning 16 loaders on this workstation.
"""
from __future__ import annotations

import os
import runpy
import sys

from phonelink.f5_audio_compat import install_pcm_wav_backend


def train():
    install_pcm_wav_backend()
    from f5_tts.model.trainer import Trainer

    workers = int(os.environ.get("PHONELINK_F5_NUM_WORKERS", "2"))
    if not 1 <= workers <= 8:
        raise SystemExit("PHONELINK_F5_NUM_WORKERS must be between 1 and 8")
    original_train = Trainer.train

    def train_with_bounded_workers(self, train_dataset, *args, **kwargs):
        kwargs["num_workers"] = workers
        return original_train(self, train_dataset, *args, **kwargs)

    Trainer.train = train_with_bounded_workers
    print(
        "Phonelink ROCm audio compatibility active: SoundFile PCM WAV, "
        f"DataLoader workers={workers}", flush=True
    )
    runpy.run_module("f5_tts.train.finetune_cli", run_name="__main__", alter_sys=True)


def smoke(dataset_name: str) -> None:
    """Exercise actual F5 dataset item, MelSpectrogram and worker fork."""
    install_pcm_wav_backend()
    import torch
    from torch.utils.data import DataLoader
    from f5_tts.model.dataset import load_dataset
    dataset = load_dataset(dataset_name)
    print(f"Loaded F5 dataset metadata, entries={len(dataset)}", flush=True)
    for index in (0, len(dataset) // 2, len(dataset) - 1):
        item = dataset[index]
        mel = item["mel_spec"]
        assert mel.ndim == 2 and torch.isfinite(mel).all().item()
        print(
            f"sample={index} mel={list(mel.shape)} "
            f"text_symbols={len(item['text'])}", flush=True
        )
    # Reproduce the training worker subprocess boundary that failed before.
    loader = DataLoader(dataset, num_workers=2, batch_size=1)
    first = next(iter(loader))
    assert torch.isfinite(first["mel_spec"]).all().item()
    print("F5 loader smoke test PASSED (2 worker subprocesses)", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--smoke-dataset":
        smoke(sys.argv[2])
    else:
        train()
