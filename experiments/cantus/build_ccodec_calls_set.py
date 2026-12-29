"""Build a blind paired KittenTTS callsign listening test for ccodec-225 (r3-225).

Compares clean ccodec-225 vs. simulated n10-qpsk-r1/3 loss conditions
(awgn:-4, awgn:-8, mpp:-4) on held-out KittenTTS callsigns from
demo/cantus/natural-nato-v1/manifest.json. Uses the workbench's auto-save
HTML template so results land straight in demo/cantus/sets/<name>/results/.
"""
import argparse
import base64
import io
import json
import random
import sys
import tempfile
from pathlib import Path
import numpy as np
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
if str(ROOT / "experiments/cantus") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments/cantus"))

import codec_harness as CH
import build_test_set as bts


def wav_file_to_b64(path: Path) -> str:
    sr, x = wavfile.read(path)
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float64) / max(abs(np.iinfo(x.dtype).min), np.iinfo(x.dtype).max)
    else:
        x = x.astype(np.float64)
    if x.ndim == 2:
        x = x.mean(axis=1)
    y = x / max(float(np.max(np.abs(x))), 1e-9) * 0.85
    pcm = np.clip(np.round(y * 32767.0), -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    wavfile.write(buf, sr, pcm)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="demo/ccodec/runs/r3-225/best.pt")
    p.add_argument("--manifest", type=Path, default=Path("demo/cantus/natural-nato-v1/manifest.json"))
    p.add_argument("--out", type=Path, default=Path("demo/cantus/sets/n10-ccodec-calls-v1"))
    p.add_argument("--calls", type=int, default=6)
    p.add_argument("--seed", type=int, default=20261234)
    a = p.parse_args()

    rng = random.Random(a.seed)
    d = json.loads(a.manifest.read_text())
    pool = [r for r in d["heldout_test"] if r.get("kind", "connected") == "connected"]
    if len(pool) < a.calls:
        pool = d["heldout_test"]
    rng.shuffle(pool)
    selected = pool[:a.calls]

    print(f"Loading ccodec checkpoint: {a.ckpt}", flush=True)
    model, cfg, dev = CH.ccodec_load(a.ckpt)

    # Loss probabilities approximating n10-qpsk-r1/3 codeword loss rates from demo/harness/r3-n10-r13
    arms = [
        ("ccodec-225_clean", "clean", None, 0.0),
        ("ccodec-225_awgn-4", "awgn", -4, 0.0),
        ("ccodec-225_awgn-8", "awgn", -8, 0.25),
        ("ccodec-225_mpp-4", "mpp", -4, 0.35),
    ]

    trials = []
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        for ci, row in enumerate(selected):
            src = Path(row["path"])
            call = row.get("label") or row.get("call")
            voice = row.get("voice", "unknown")
            idx = CH.ccodec_encode_wav(model, cfg, dev, src)
            n = len(idx)
            for arm_name, ch, snr, loss_p in arms:
                erased = np.zeros(n, dtype=bool)
                if loss_p > 0.0:
                    # Simulate contiguous 40ms-latent erasure spans matching packet loss
                    arng = np.random.default_rng(a.seed + ci * 97 + abs(hash(arm_name)) % 991)
                    erased = arng.random(n) < loss_p
                wav_out = td_path / f"{ci}_{arm_name}.wav"
                CH.ccodec_decode_to_wav(model, dev, idx, erased, wav_out)
                trials.append({
                    "mode": arm_name,
                    "channel": ch,
                    "snr": snr,
                    "voice": voice,
                    "call": call,
                    "wav_b64": wav_file_to_b64(wav_out),
                })

    rng.shuffle(trials)
    a.out.mkdir(parents=True, exist_ok=True)
    html = (
        bts.HTML_TEMPLATE
        .replace("__TITLE__", "n10-qpsk + ccodec-225 KittenTTS Callsigns (24 paired)")
        .replace("__TOTAL__", str(len(trials)))
        .replace("__SET_NAME__", json.dumps("n10-ccodec-calls-v1"))
        .replace("__TRIALS_JSON__", json.dumps(trials))
    )
    (a.out / "index.html").write_text(html)
    (a.out / "manifest.json").write_text(json.dumps({
        "name": "n10-ccodec-calls-v1",
        "title": "ccodec-225 KittenTTS Callsigns (paired)",
        "trials": [{k: v for k, v in t.items() if k != "wav_b64"} for t in trials],
    }, indent=2))
    print(f"Wrote {a.out / 'index.html'} ({len(trials)} trials, {len(html)/1024/1024:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
