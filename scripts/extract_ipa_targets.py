"""Extract exact KittenTTS IPA ID target sequences for LibriSpeech train/dev splits.

Reads `texts` already stored inside `demo/ccodec/{train-clean-100,dev-clean}.npz`
(zero downloads!) and runs local espeak-ng + KittenTTS TextCleaner in batches.

Run with `.cantus-tts-venv/bin/python`:
  .cantus-tts-venv/bin/python scripts/extract_ipa_targets.py
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
KITTEN_REPO = Path("/storage5/dev/KittenTTS")
if KITTEN_REPO.is_dir():
    sys.path.insert(0, str(KITTEN_REPO))

import espeakng_loader  # type: ignore
import phonemizer  # type: ignore
from phonemizer.backend.espeak.wrapper import EspeakWrapper  # type: ignore

EspeakWrapper.set_library(espeakng_loader.get_library_path())
os.environ["ESPEAK_DATA_PATH"] = espeakng_loader.get_data_path()
if hasattr(EspeakWrapper, "set_data_path"):
    EspeakWrapper.set_data_path(espeakng_loader.get_data_path())

from kittenml.kittentts_legacy.onnx_model import TextCleaner, basic_english_tokenize  # type: ignore


def extract_split(npz_path: Path, out_path: Path, phon, cleaner) -> None:
    t0 = time.perf_counter()
    d = np.load(npz_path, allow_pickle=True)
    texts = [str(t) if str(t).strip() else "." for t in d["texts"]]
    n = len(texts)
    print(f"Phonemizing {n} utterances from {npz_path.name}...", flush=True)

    # Phonemize in large batches for speed
    ipa_seqs: list[np.ndarray] = []
    bs = 512
    for s in range(0, n, bs):
        batch = texts[s:s + bs]
        ph_out = phon.phonemize(batch)
        for p in ph_out:
            ids = cleaner(" ".join(basic_english_tokenize(p)))
            ipa_seqs.append(np.asarray(ids, dtype=np.int16))
        if (s + bs) % 4096 == 0 or s + bs >= n:
            print(f"  {min(s + bs, n)}/{n} ({time.perf_counter() - t0:.1f}s)", flush=True)

    offsets = np.zeros(n + 1, dtype=np.int64)
    for i, seq in enumerate(ipa_seqs):
        offsets[i + 1] = offsets[i] + len(seq)
    flat = np.concatenate(ipa_seqs) if ipa_seqs else np.zeros(0, dtype=np.int16)

    # Build compact vocab sorted by frequency (index 0 reserved for CTC blank!)
    uniq, counts = np.unique(flat, return_counts=True)
    order = np.argsort(-counts)
    vocab = uniq[order].astype(np.int16)  # vocab[c-1] == kitten_ipa_id for class c in 1..V

    np.savez(out_path, ipa=flat, offsets=offsets, vocab=vocab)
    print(f"Saved {out_path} ({len(flat)} total symbols, vocab={len(vocab)}) in {time.perf_counter() - t0:.1f}s", flush=True)


def main():
    phon = phonemizer.backend.EspeakBackend(
        language="en-us", preserve_punctuation=True, with_stress=True,
    )
    cleaner = TextCleaner()
    for split in ("dev-clean", "train-clean-100"):
        in_p = ROOT / f"demo/ccodec/{split}.npz"
        out_p = ROOT / f"demo/ccodec/{split}-ipa.npz"
        if in_p.is_file() and not out_p.is_file():
            extract_split(in_p, out_p, phon, cleaner)
        elif out_p.is_file():
            print(f"Skipping existing {out_p}", flush=True)


if __name__ == "__main__":
    main()
