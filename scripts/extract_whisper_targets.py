"""Extract aligned 50 Hz Whisper-base.en encoder targets for CCodec distillation.

Uses ONLY the locally cached faster-whisper base.en CTranslate2 model
(local_files_only=True, zero downloads). Produces a compact float16 shard
aligned 1:1 with demo/ccodec/{train-clean-100,dev-clean}.npz:
  - For each utterance u with T FARGAN frames (100 Hz), extracts T//2 Whisper
    encoder frames (50 Hz, 512-dim), projects via a 96-dim PCA basis fit on
    train-clean-100, and stores float16 features + exact offsets + PCA params.

Size for train-clean-100 (100.6h): ~18.1M frames x 96 x 2B = ~3.4 GB.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import time

import numpy as np
from faster_whisper import WhisperModel, decode_audio

ROOT = Path(__file__).resolve().parent.parent
LIBRI = ROOT / "demo/open_speech/librispeech/LibriSpeech"

_WORKER_MODEL = None
_WORKER_MEAN = None
_WORKER_PROJ = None


def flac_for(uid: str, subset: str) -> Path:
    spk, chap, _ = uid.split("-")
    return LIBRI / subset / spk / chap / f"{uid}.flac"


def _init_worker(model_size: str, threads: int, mean: np.ndarray | None, proj: np.ndarray | None):
    global _WORKER_MODEL, _WORKER_MEAN, _WORKER_PROJ
    _WORKER_MODEL = WhisperModel(model_size, device="cpu", compute_type="int8",
                                 cpu_threads=threads, local_files_only=True)
    _WORKER_MEAN = mean
    _WORKER_PROJ = proj


def _encode_one(args: tuple[str, str, int]) -> np.ndarray:
    uid, subset, n_fargan = args
    n_target = n_fargan // 2
    wav_path = flac_for(uid, subset)
    audio = decode_audio(str(wav_path), sampling_rate=16000)
    mel = _WORKER_MODEL.feature_extractor(audio)
    # Whisper encoder expects <= 3000 mel frames; LibriSpeech clips are <= 25s
    if mel.shape[1] > 3000:
        mel = mel[:, :3000]
    enc = np.array(_WORKER_MODEL.encode(mel), copy=False)[0].astype(np.float32)  # (L_w, 512)
    # Exact length alignment to n_fargan // 2 (pad repeat last or trim by 1-2 frames)
    if len(enc) >= n_target:
        enc = enc[:n_target]
    else:
        pad = np.repeat(enc[-1:], n_target - len(enc), axis=0)
        enc = np.concatenate([enc, pad], axis=0)
    if _WORKER_PROJ is not None:
        enc = (enc - _WORKER_MEAN) @ _WORKER_PROJ
    return enc.astype(np.float16)


def fit_pca(uids: list[str], lens: np.ndarray, subset: str, model_size: str,
            dim: int, n_sample: int, seed: int) -> tuple[np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(uids), size=min(n_sample, len(uids)), replace=False)
    m = WhisperModel(model_size, device="cpu", compute_type="int8", cpu_threads=4, local_files_only=True)
    frames = []
    t0 = time.time()
    for idx in pick:
        uid = str(uids[idx])
        audio = decode_audio(str(flac_for(uid, subset)), sampling_rate=16000)
        mel = m.feature_extractor(audio)
        if mel.shape[1] > 3000:
            mel = mel[:, :3000]
        enc = np.array(m.encode(mel), copy=False)[0].astype(np.float32)
        # Subsample every 5th frame (10 Hz) to keep PCA fit fast & memory-light
        frames.append(enc[::5])
    X = np.concatenate(frames, axis=0)  # (~150k, 512)
    mean = X.mean(axis=0, dtype=np.float64)
    Xc = X - mean
    cov = (Xc.T @ Xc) / len(Xc)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    var_kept = float(eigvals[:dim].sum() / eigvals.sum())
    # Whiten slightly (divide by sqrt(eigval)) so every retained phonetic axis has unit scale!
    scale = np.sqrt(np.maximum(eigvals[:dim], 1e-6))
    proj = (eigvecs[:, :dim] / scale[None, :]).astype(np.float32)
    print(f"PCA fit on {len(pick)} utts ({len(X)} frames) in {time.time()-t0:.1f}s | "
          f"dim={dim} | variance_kept={var_kept:.1%}", flush=True)
    return mean.astype(np.float32), proj, var_kept


def extract_shard(npz_path: Path, subset: str, out_path: Path, model_size: str,
                  mean: np.ndarray, proj: np.ndarray, workers: int, threads: int):
    d = np.load(npz_path)
    uids = [str(u) for u in d["ids"]]
    lens = np.diff(d["offsets"])
    tasks = [(u, subset, int(l)) for u, l in zip(uids, lens)]
    total_w = sum(int(l) // 2 for l in lens)
    dim = proj.shape[1]
    out_feats = np.empty((total_w, dim), dtype=np.float16)
    out_offs = np.zeros(len(uids) + 1, dtype=np.int64)

    t0 = time.time()
    pos = 0
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_worker,
        initargs=(model_size, threads, mean, proj),
    ) as ex:
        for i, arr in enumerate(ex.map(_encode_one, tasks, chunksize=16)):
            n = len(arr)
            out_feats[pos:pos + n] = arr
            pos += n
            out_offs[i + 1] = pos
            if (i + 1) % 500 == 0 or (i + 1) == len(tasks):
                dt = time.time() - t0
                rate = (i + 1) / max(dt, 1e-6)
                eta = (len(tasks) - i - 1) / max(rate, 1e-6)
                print(f"  [{subset}] {i+1:5d}/{len(tasks)} ({100*(i+1)/len(tasks):5.1f}%) | "
                      f"{dt:.0f}s elapsed | ETA {eta:.0f}s", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, whisper=out_feats, offsets=out_offs, mean=mean, proj=proj,
             model_size=model_size, source_npz=str(npz_path))
    print(f"Saved {out_path} ({out_feats.shape}, {out_path.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="base.en")
    ap.add_argument("--dim", type=int, default=96)
    ap.add_argument("--pca-utts", type=int, default=1200)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out-dir", type=Path, default=Path("demo/ccodec"))
    args = ap.parse_args()

    tr_npz = args.out_dir / "train-clean-100.npz"
    dv_npz = args.out_dir / "dev-clean.npz"
    pca_path = args.out_dir / f"whisper_{args.model}_pca{args.dim}.npz"

    if pca_path.exists():
        p = np.load(pca_path)
        mean, proj = p["mean"], p["proj"]
        print(f"Loaded existing PCA from {pca_path}", flush=True)
    else:
        d = np.load(tr_npz)
        mean, proj, var_kept = fit_pca(d["ids"], np.diff(d["offsets"]), "train-clean-100",
                                       args.model, args.dim, args.pca_utts, seed=42)
        np.savez(pca_path, mean=mean, proj=proj, var_kept=var_kept)

    dv_out = args.out_dir / f"dev-clean-whisper-{args.model}-d{args.dim}.npz"
    if not dv_out.exists():
        extract_shard(dv_npz, "dev-clean", dv_out, args.model, mean, proj, args.workers, args.threads)

    tr_out = args.out_dir / f"train-clean-100-whisper-{args.model}-d{args.dim}.npz"
    if not tr_out.exists():
        extract_shard(tr_npz, "train-clean-100", tr_out, args.model, mean, proj, args.workers, args.threads)


if __name__ == "__main__":
    main()
