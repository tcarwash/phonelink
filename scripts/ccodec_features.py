"""Extract 20-dim FARGAN features for a LibriSpeech subset into one shard.

    PYTHONPATH=. .venv/bin/python scripts/ccodec_features.py \
        demo/open_speech/librispeech/LibriSpeech/train-clean-100 demo/ccodec/train-clean-100.npz

Shard: feats (N, 20) float16 concatenated, offsets (U+1,), ids, speakers,
texts (LibriSpeech transcripts, used only for evaluation scoring).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from phonelink.ccodec import features as F  # noqa: E402


def _job(path):
    return path, F.extract(Path(path)).astype(np.float16)


def main(argv=None):
    argv = argv or sys.argv[1:]
    if len(argv) not in (2, 3):
        sys.exit(__doc__)
    root, out = Path(argv[0]), Path(argv[1])
    limit = int(argv[2]) if len(argv) == 3 else None
    texts = {}
    for t in root.rglob("*.trans.txt"):
        for line in t.read_text().splitlines():
            uid, _, text = line.partition(" ")
            texts[uid] = text
    files = sorted(str(p) for p in root.rglob("*.flac"))[:limit]
    print(f"{len(files)} files from {root}", flush=True)
    feats, offsets, ids, speakers, utt_texts = [], [0], [], [], []
    with Pool(int(os.environ.get("JOBS", "7"))) as pool:
        for n, (path, f) in enumerate(pool.imap(_job, files, chunksize=16), 1):
            uid = Path(path).stem
            feats.append(f)
            offsets.append(offsets[-1] + len(f))
            ids.append(uid)
            speakers.append(uid.split("-")[0])
            utt_texts.append(texts.get(uid, ""))
            if n % 2000 == 0:
                print(f"{n}/{len(files)}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, feats=np.concatenate(feats), offsets=np.array(offsets, dtype=np.int64),
             ids=np.array(ids), speakers=np.array(speakers), texts=np.array(utt_texts))
    hours = offsets[-1] * F.FRAME_S / 3600
    print(f"wrote {out}: {len(ids)} utterances, {len(set(speakers))} speakers, {hours:.1f} h")


if __name__ == "__main__":
    main()
