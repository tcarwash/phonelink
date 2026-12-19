"""Run FreeDV RADE V2 (contender D) through the same Data2G HF channel as PL4.

RADE lives in ``build/radae`` (BSD-2, cloned, gitignored) with its own
Python 3.12 + CPU PyTorch venv in ``build/radae/.venv``; this module only
shells out to it. Pipeline per clip:

1. ``tx_iq``: speech -> RADE V2 transmitter (``inference.py``, the README's
   V2 arguments) with no channel noise; its ``--write_rx`` output is the
   complex 8 kHz modem signal centred on 1500 Hz.
2. ``channel``: the real part (an SSB audio signal) goes through
   ``data2g.hfchannel.apply_channel`` with the same fading presets, CFO and
   clock offset as the PL4 codeword traces. SNR therefore follows Data2G's
   convention (average signal power vs noise in 2500 Hz), the same
   convention as PL4 results.
3. ``rx``: ``rx2.py`` (stateful V2 receiver, ML sync, AGC) -> features ->
   ``lpcnet_demo -fargan-synthesis`` -> 16 kHz WAV.

Data2G and RADE are both read-only here.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RADE = ROOT / "build" / "radae"
MODEL = "250725/checkpoints/checkpoint_epoch_200.pth"
SYNC_MODEL = "250725a_ml_sync"
TX_ARGS = ["--rate_Fs", "--latent-dim", "56", "--peak", "--cp", "0.004", "--time_offset", "-16",
           "--correct_time_offset", "-8", "--auxdata", "--w1_dec", "128"]
FS = 8000
PAD_S = 1.0


def _env(threads: int) -> dict:
    env = dict(os.environ)
    env["PATH"] = f"{RADE / '.venv' / 'bin'}:{RADE / 'build' / 'src'}:{env.get('PATH', '')}"
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[var] = str(threads)
    env.pop("PYTHONPATH", None)
    return env


def _run(cmd: list[str], *, threads: int = 2, cwd: Path = RADE) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, cwd=cwd, env=_env(threads), capture_output=True, text=True)
    if proc.returncode:
        raise RuntimeError(f"{cmd[0]} failed ({proc.returncode}): {proc.stderr[-2000:]}")
    return proc


def tx_iq(speech_wav: Path, out_iq: Path, *, threads: int = 2) -> np.ndarray:
    """Transmit ``speech_wav`` with RADE V2; write and return complex IQ at 8 kHz."""
    out_iq = Path(out_iq).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "in.s16"
        feats = Path(tmp) / "features_in.f32"
        _run(["sox", str(Path(speech_wav).resolve()), "-r", "16000", "-c", "1", "-t", "s16", str(raw)])
        _run(["lpcnet_demo", "-features", str(raw), str(feats)], threads=threads)
        _run(["python3", "inference.py", MODEL, str(feats), str(Path(tmp) / "features_out.f32"),
              *TX_ARGS, "--write_rx", str(out_iq)], threads=threads)
    iq = np.fromfile(out_iq, dtype=np.float32)
    return iq[0::2] + 1j * iq[1::2]


def channel(iq: np.ndarray, channel_name: str, snr_db: float, seed: int, *,
            cfo_range_hz: float = 25.0, ppm: float = 20.0) -> np.ndarray:
    """Real passband RADE signal through Data2G's HF channel (padded 1 s each side).

    CFO is uniform within +-25 Hz, RADE's own test setting: its receiver
    acquires within +-50 Hz (doc/stored_file_test.md), and near that edge
    its wrong-carrier check vetoes acquisition. PL4 traces use +-50 Hz,
    well inside Data2G's +-150 Hz search.
    """
    from data2g import hfchannel
    from . import loss_trace as lt

    x = np.real(iq).astype(np.float64)
    pad = np.zeros(int(PAD_S * FS))
    x = np.concatenate([pad, x, pad])
    rng = np.random.default_rng([seed, 1])
    cfo = float(rng.uniform(-cfo_range_hz, cfo_range_hz))
    return hfchannel.apply_channel(x, snr_db=snr_db, freq_offset_hz=cfo, ppm=ppm,
                                   fading_preset=lt._preset(channel_name), seed=seed)


def rx(signal: np.ndarray, out_wav: Path, *, threads: int = 2) -> dict:
    """Decode a real 8 kHz received signal with RADE's V2 receiver."""
    out_wav = Path(out_wav).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        iq = Path(tmp) / "rx.f32"
        inter = np.zeros(2 * len(signal), dtype=np.float32)
        inter[0::2] = signal          # I = received audio, Q = 0 (RADE's own WAV path)
        inter.tofile(iq)
        feats = Path(tmp) / "features_out.f32"
        proc = _run(["python3", "rx2.py", MODEL, SYNC_MODEL, str(iq), str(feats), "--agc", "--quiet"],
                    threads=threads)
        pcm = Path(tmp) / "out.s16"
        feature_bytes = feats.stat().st_size if feats.exists() else 0
        if feature_bytes == 0:
            np.zeros(16000, dtype=np.int16).tofile(pcm)
        else:
            _run(["lpcnet_demo", "-fargan-synthesis", str(feats), str(pcm)], threads=threads)
        _run(["sox", "-t", "s16", "-r", "16000", "-c", "1", str(pcm), str(out_wav)])
    acquired = "n_acq: 0" not in proc.stderr
    return {"feature_bytes": feature_bytes, "acquired": acquired, "log_tail": proc.stderr[-400:]}


def papr_db(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    active = x[np.abs(x) > 1e-6]
    return float(10 * np.log10(np.max(active ** 2) / np.mean(active ** 2)))
