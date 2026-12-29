"""Real-time chunked streaming CLI & latency benchmark for Phonelink `conformer_stream`.

Streams 16 kHz mono PCM through:
  PCM chunks -> StreamingFARGANExtractor -> StreamingCCodecEncoder -> FSQ bits
  -> (optional simulated interleaved packet loss)
  -> StreamingCCodecDecoder -> StreamingFARGANSynthesizer -> 16 kHz PCM out

Usage (file mode + latency report):
  PYTHONPATH=. ~/.local/share/phonelink/f5-venv/bin/python scripts/ccodec_stream_demo.py \
      --ckpt demo/ccodec/runs/r8-stream-225-s8-whisper/best.pt \
      --in path/to/speech.wav --out demo/ccodec/try/stream_out.wav --chunk-ms 160

Usage (live microphone loopback via sox rec/play):
  PYTHONPATH=. ~/.local/share/phonelink/f5-venv/bin/python scripts/ccodec_stream_demo.py \
      --ckpt demo/ccodec/runs/r8-stream-225-s8-whisper/best.pt --live --chunk-ms 160
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import time
import wave

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from phonelink.ccodec.streaming import (  # noqa: E402
    StreamingCCodecDecoder,
    StreamingCCodecEncoder,
    StreamingFARGANExtractor,
    StreamingFARGANSynthesizer,
    load_streaming_ccodec,
)


def read_audio_16k_int16(path: Path) -> np.ndarray:
    p = subprocess.run(
        ["sox", str(path), "-r", "16000", "-c", "1", "-b", "16", "-e", "signed-integer", "-t", "raw", "-"],
        check=True, capture_output=True,
    )
    return np.frombuffer(p.stdout, dtype=np.int16).copy()


def write_wav_16k_int16(path: Path, pcm: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(np.asarray(pcm, dtype=np.int16).tobytes())


def run_file(args) -> None:
    model, cfg = load_streaming_ccodec(args.ckpt, device=args.device)
    enc = StreamingCCodecEncoder(model, device=args.device)
    dec = StreamingCCodecDecoder(model, device=args.device)
    pcm_in = read_audio_16k_int16(Path(args.inp))
    chunk_samples = int(16000 * args.chunk_ms / 1000)
    rng = np.random.default_rng(args.seed)

    enc_times, dec_times, ext_times, syn_times = [], [], [], []
    out_chunks = []
    total_latents = 0
    erased_latents = 0

    t_all = time.perf_counter()
    with StreamingFARGANExtractor() as ext, StreamingFARGANSynthesizer() as syn:
        for pos in range(0, len(pcm_in), chunk_samples):
            c_pcm = pcm_in[pos:pos + chunk_samples]
            t0 = time.perf_counter()
            feats = ext.push_pcm(c_pcm)
            t1 = time.perf_counter()
            idx = enc.push_features(feats)
            t2 = time.perf_counter()

            er = None
            if len(idx) and args.loss > 0.0:
                er = rng.random(len(idx)) < args.loss
                erased_latents += int(er.sum())
            total_latents += len(idx)

            dec_feats = dec.push_indices(idx, erased=er)
            t3 = time.perf_counter()
            pcm_o = syn.push_features(dec_feats)
            t4 = time.perf_counter()

            if len(feats): ext_times.append((t1 - t0) * 1000)
            if len(idx): enc_times.append((t2 - t1) * 1000)
            if len(dec_feats): dec_times.append((t3 - t2) * 1000)
            if len(pcm_o):
                syn_times.append((t4 - t3) * 1000)
                out_chunks.append(pcm_o)

        # PTT release flush
        tail_idx = enc.flush()
        total_latents += len(tail_idx)
        tail_feats = dec.push_indices(tail_idx)
        tail_feats2 = dec.flush()
        for tf in (tail_feats, tail_feats2):
            if len(tf):
                p_o = syn.push_features(tf)
                if len(p_o):
                    out_chunks.append(p_o)
        p_end = syn.flush()
        if len(p_end):
            out_chunks.append(p_end)

    wall_s = time.perf_counter() - t_all
    audio_s = len(pcm_in) / 16000.0
    pcm_out = np.concatenate(out_chunks) if out_chunks else np.zeros(0, dtype=np.int16)
    if args.out:
        write_wav_16k_int16(Path(args.out), pcm_out)

    alg_ms = enc.algorithmic_latency_ms + dec.algorithmic_latency_ms + 50.0 + args.chunk_ms
    mean_enc = float(np.mean(enc_times)) if enc_times else 0.0
    mean_dec = float(np.mean(dec_times)) if dec_times else 0.0
    mean_ext = float(np.mean(ext_times)) if ext_times else 0.0
    mean_syn = float(np.mean(syn_times)) if syn_times else 0.0
    print(f"Streaming CCodec ({cfg.bps:g} bps, stride={cfg.stride}, lookahead={cfg.stream_lookahead} latents)")
    print(f"  Audio: {audio_s:.2f}s | Wall: {wall_s:.2f}s | Real-Time Factor: {wall_s/audio_s:.3f}x ({audio_s/wall_s:.1f}x faster than RT)")
    print(f"  Chunk size: {args.chunk_ms} ms | Algorithmic latency (enc+dec+FARGAN+chunk): {alg_ms:.0f} ms")
    print(f"  Per-chunk CPU ms: extract={mean_ext:.1f}ms | enc={mean_enc:.1f}ms | dec={mean_dec:.1f}ms | fargan={mean_syn:.1f}ms")
    print(f"  Latents: {total_latents} ({erased_latents} erased) | Output samples: {len(pcm_out)} ({len(pcm_out)/16000:.2f}s)")
    if args.out:
        print(f"  Wrote: {args.out}")


def run_live(args) -> None:
    """Live microphone -> streaming codec -> speaker loopback via sox rec/play."""
    model, cfg = load_streaming_ccodec(args.ckpt, device=args.device)
    enc = StreamingCCodecEncoder(model, device=args.device)
    dec = StreamingCCodecDecoder(model, device=args.device)
    chunk_samples = int(16000 * args.chunk_ms / 1000)
    chunk_bytes = chunk_samples * 2
    rec = subprocess.Popen(
        ["rec", "-q", "-r", "16000", "-c", "1", "-b", "16", "-e", "signed-integer", "-t", "raw", "-"],
        stdout=subprocess.PIPE,
    )
    play = subprocess.Popen(
        ["play", "-q", "-r", "16000", "-c", "1", "-b", "16", "-e", "signed-integer", "-t", "raw", "-"],
        stdin=subprocess.PIPE,
    )
    print(f"Live loopback active ({cfg.bps:g} bps, chunk={args.chunk_ms}ms, Ctrl+C to stop)...", flush=True)
    try:
        with StreamingFARGANExtractor() as ext, StreamingFARGANSynthesizer() as syn:
            while True:
                raw = rec.stdout.read(chunk_bytes)
                if not raw:
                    break
                pcm = np.frombuffer(raw, dtype=np.int16)
                idx = enc.push_features(ext.push_pcm(pcm))
                pcm_o = syn.push_features(dec.push_indices(idx))
                if len(pcm_o):
                    play.stdin.write(pcm_o.tobytes())
                    play.stdin.flush()
    except KeyboardInterrupt:
        pass
    finally:
        rec.terminate()
        play.terminate()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--in", dest="inp", default=None, help="Input audio file (any sox-readable format)")
    ap.add_argument("--out", default=None, help="Output WAV file")
    ap.add_argument("--live", action="store_true", help="Live mic -> speaker loopback via sox rec/play")
    ap.add_argument("--chunk-ms", type=int, default=160, help="Streaming chunk size in ms (multiple of 80 ms)")
    ap.add_argument("--loss", type=float, default=0.0, help="Simulated random latent loss rate")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    if args.live:
        run_live(args)
    elif args.inp:
        run_file(args)
    else:
        ap.error("provide either --in FILE or --live")


if __name__ == "__main__":
    main()
