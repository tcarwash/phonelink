"""Try out a contender-C checkpoint on your own audio.

    HSA_OVERRIDE_GFX_VERSION=10.3.0 \
    ~/.local/share/phonelink/f5-venv/bin/python scripts/ccodec_try.py \
        --in demo/open_speech/ljspeech/wavs/LJ001-0014.wav

Writes the coded-then-decoded speech next to the output path (default
demo/ccodec/try/<stem>_ccodec-450.wav) and prints what happened to it.
Needs torch, so run it with the f5-venv python above (CPU is fine); the
lpcnet_demo FARGAN binary and sox do the audio I/O. Private recordings
stay out of Git: keep outputs under demo/ or datasets/.

Loss options (default: clean roundtrip, no loss):
  --gap START_S:DUR_S   erase one exact span (hear the infill decoder fill it)
  --trace CH,SNR,SEED   replay through a real Data2G HF burst (e.g. mpp,-2,7)
  --mode MODE           Data2G submode for the trace (default qpsk-r1/5)

Capture:
  --record SECS         record SECS seconds from the default mic via sox
                        instead of reading --in, then code it.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts import codec_harness as H  # noqa: E402
from phonelink import loss_trace as lt, pl4  # noqa: E402

OUTDIR = Path("demo/ccodec/try")


def record(secs: float, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["sox", "-d", "-r", "16000", "-c", "1", str(out),
                    "trim", "0", str(secs)], check=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", default=None,
                    help="input wav (any format sox reads)")
    ap.add_argument("--record", type=float, default=0.0,
                    help="record SECS seconds from the default mic instead of --in")
    ap.add_argument("--ckpt", default="demo/ccodec/runs/r2-450/best.pt")
    ap.add_argument("--out", default=None)
    ap.add_argument("--gap", default=None,
                    help="erase one span, seconds: START:DUR (e.g. 1.0:0.5)")
    ap.add_argument("--trace", default=None,
                    help="real Data2G burst loss: CH,SNR,SEED (e.g. mpp,-2,7)")
    ap.add_argument("--mode", default="qpsk-r1/5")
    ap.add_argument("--mute-gaps", type=int, default=25,
                    help="erased runs longer than N latents render as silence "
                    "instead of a context-free tone (0 disables, 25 = 1 s)")
    ap.add_argument("--dtx", dest="dtx", action="store_true", default=True,
                    help="elide low-energy spans as run words (default on)")
    ap.add_argument("--no-dtx", dest="dtx", action="store_false",
                    help="transmit every latent, silence included")
    ap.add_argument("--dtx-db", type=float, default=-40.0)
    args = ap.parse_args(argv)

    if args.record and args.record > 0:
        if args.record > 30:
            ap.error("--record is capped at 30 seconds for try-outs")
        src = record(args.record, OUTDIR / "mic-in.wav")
        stem = "mic"
    else:
        if not args.inp:
            ap.error("give --in FILE or --record SECS")
        src = Path(args.inp)
        stem = src.stem
    if args.gap and args.trace:
        ap.error("pick one of --gap or --trace, not both")

    model, cfg, dev = H.ccodec_load(args.ckpt)
    levels = tuple(int(l) for l in cfg.levels)
    wb, tag = H.ccodec_word_bits(levels), H.ccodec_tag(cfg.stride, levels)
    sysname = f"ccodec-{cfg.bps:g}"

    idx = H.ccodec_encode_wav(model, cfg, dev, src)  # (L, D) int codes
    lat = len(idx)
    spans = []
    if args.dtx and not args.gap:
        spans = [(s, min(e, lat)) for s, e in
                 H.latent_silence_spans(src, 100.0 / cfg.stride, thresh_db=args.dtx_db)]
        spans = [(s, e) for s, e in spans if e > s]
    use_dtx = bool(spans)
    cpl = H.dtx_pack_levels(levels) if use_dtx else levels
    units = [pl4.Unit(w, 1) for w in H.ccodec_pack_indices(
        idx, levels, pack_levels=cpl, dtx_spans=spans)]
    elided = sum(e - s for s, e in spans)
    pk = pl4.packetize(units, bits=wb,
                       codec_id=H.C_CODEC_DTX_ID if use_dtx else H.C_CODEC_ID,
                       codebook_tag=tag, utterance=0, mtu=lt.best_mtu(args.mode))

    label, extra_note = "clean", ""
    if args.gap:
        try:
            start_s, dur_s = (float(x) for x in args.gap.split(":"))
        except ValueError:
            ap.error("--gap must look like START:DUR in seconds")
        latent_hz = 100.0 / cfg.stride
        a, b = int(start_s * latent_hz), int((start_s + dur_s) * latent_hz)
        a, b = max(0, a), min(lat, max(a + 1, b))
        erased = np.zeros(lat, dtype=bool)
        erased[a:b] = True
        ridx = idx.copy()
        rsilent = np.zeros(lat, dtype=bool)
        label = f"gap-{start_s:g}s-{dur_s:g}s"
        extra_note = f" (erased latents {a}..{b - 1}, {b - a}/{lat})"
    elif args.trace:
        try:
            ch, snr, seed = args.trace.split(",")
            snr, seed = float(snr), int(seed)
        except ValueError:
            ap.error("--trace must look like CH,SNR,SEED")
        n_cw = lt.burst_codewords(pk, args.mode)
        tr = lt.cached_trace(Path("demo/pl4/traces"), args.mode, ch, snr, seed, n_cw)
        got = lt.deliver(pk, tr)
        utt = pl4.reassemble(got, bits=wb, utterance=0)
        ridx, erased, rsilent = H.ccodec_recover(
            utt, levels, wb, pack_levels=cpl if use_dtx else None,
            expect_latents=lat)
        cw_err = 1.0 - sum(tr.data_ok) / max(tr.n_cw - 1, 1)
        label = f"{args.mode.replace('/', '_')}-{ch}-{snr:g}dB-s{seed}"
        extra_note = (f" (burst acquired={tr.acquired}, codeword error rate "
                      f"{cw_err:.2f}, erased latents {int(erased.sum())}/{len(ridx)}, "
                      f"airtime {tr.burst_seconds:.2f} s)")
    else:
        erased = np.zeros(lat, dtype=bool)
        ridx, rsilent = idx, np.zeros(lat, dtype=bool)
        if spans:
            for s, e in spans:
                rsilent[s:e] = True

    from data2g import config as DC
    bw = {"w": "1k2", "n10": "500", "n4": "200", "w48": "2k4"}.get(
        DC.SUBMODES[args.mode].band, DC.SUBMODES[args.mode].band)
    speech_s = len(idx) * cfg.stride / 100
    air_s = lt.burst_seconds(args.mode, lt.burst_codewords(pk, args.mode))
    info = f"air{air_s / speech_s:.2f}x_{bw}"

    out = Path(args.out) if args.out else OUTDIR / f"{stem}_{sysname}_{label}_{info}.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
    H.ccodec_decode_to_wav(model, dev, ridx, erased, out,
                           mute_gap_latents=args.mute_gaps,
                           mute_exact=rsilent if spans else None)
    n_fill = int(erased.sum())
    print(f"coded {stem}: {lat} latents at {sysname} bps, "
          f"{elided} silenced (DTX), {air_s:.1f}s on air for {speech_s:.1f}s "
          f"of speech ({air_s / speech_s:.2f}x) in ~{bw}Hz, "
          f"{'no loss' if not n_fill else f'{n_fill} erased latents infilled'}{extra_note}")
    print(f"wrote {out} -- play it back to listen")
    if n_fill:
        print("note: infilled spans are the model's guess, marked in the "
              "harness as reconstructed, not original speech")


if __name__ == "__main__":
    main()
