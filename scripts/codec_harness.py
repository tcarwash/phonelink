"""Unified codec evaluation harness (roadmap steps 1-2).

Any packet codec goes in; the same channel and scoring come out. Channel is
Data2G's real HF modem through Watterson fading + CRC-verified decode
(`phonelink.loss_trace`), NOT the idealized toy DBPSK in `rfsim_bridge`
and NOT raw IQ error counts: every error number here comes from a decoded
codeword CRC (plus payload match). RFSim stays read-only and is not on this
path; the fading presets are Data2G's hfchannel (`awgn`, `mpp`, `mps`,
`nvis-d`, ...), with SNR in Data2G's 2500 Hz convention.

Codecs: `source` (reference), `pav2f` (contender B, PAV2-F 40 ms in PL4),
`codec2` (external Codec2 700C reference via system libcodec2, never
bundled), `ccodec` (contender C: FSQ latents over FARGAN features in PL4,
one mixed-radix word per latent frame, lost spans flagged to the
bidirectional infill decoder; `--ccodec-ckpt`). RADE keeps
`scripts/rade_vs_pav2f.py` since it carries its own waveform.

    PYTHONPATH=.:/storage5/dev/Data2G .venv/bin/python scripts/codec_harness.py \
        --clips 2 --channels awgn mpp --snr 0 4 --seeds 1 \
        --codecs source pav2f codec2 --out demo/harness/smoke

Writes wav/, items.json, meta.json, scored.json (unless --skip-asr),
report.json. report.json carries every AGENTS.md field: demodulated
codeword error rate / packet delivery, channel preset, SNR, seed,
codec + framing overhead bytes, speech seconds, and modem airtime seconds.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import subprocess
import sys
import zlib

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from phonelink import acoustic as a, loss_trace as lt, pav2f, pl4  # noqa: E402
from phonelink import codec2ref  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
LJ = ROOT / "demo/open_speech/ljspeech"
SECOND_BURST_SEED = 500_000

C2_CHUNK_OVERHEAD = 2  # 2-byte big-endian chunk index per packet
C_CODEC_ID = 3  # PL4 codec id for contender C (FSQ latents; 1 and 2 are PAV2-F)
C_CODEC_DTX_ID = 4  # same, but packed with restricted levels + silence runs


def ccodec_tag(stride: int, levels: tuple[int, ...]) -> int:
    """16-bit descriptor tag for a C checkpoint config; mismatches reject."""
    return zlib.crc32(f"ccodec:{stride}:{','.join(map(str, levels))}".encode()) & 0xFFFF


def ccodec_word_bits(levels: tuple[int, ...]) -> int:
    """Bits for one mixed-radix latent word. Safe for PL4 iff > 8 (pad < word)."""
    prod = 1
    for lv in levels:
        prod *= lv
    return max(8, math.ceil(math.log2(prod)))


def dtx_pack_levels(levels: tuple[int, ...]) -> tuple[int, ...]:
    """Shrink the last FSQ dim by one level to free control codepoints.

    e.g. 8^6 (262144 values, full 18-bit range) -> 8^5*7 (229376 values),
    leaving 229376..262143 for silence-run words. Data words are clamped
    into the smaller range at pack time; no retraining needed.
    """
    levels = tuple(int(l) for l in levels)
    if levels[-1] <= 2:
        raise ValueError("last dim too small to spare a level for DTX")
    return levels[:-1] + (levels[-1] - 1,)


def ccodec_data_range(pack_levels: tuple[int, ...]) -> int:
    prod = 1
    for lv in pack_levels:
        prod *= lv
    return prod


def ccodec_pack_indices(idx, levels: tuple[int, ...], *,
                         pack_levels: tuple[int, ...] | None = None,
                         dtx_spans: list[tuple[int, int]] | None = None) -> list[int]:
    """(L, D) FSQ integer codes -> one mixed-radix word per latent frame.

    With `dtx_spans` (sorted, non-overlapping (start, end) latent spans),
    each span collapses to control words above the data range (needs
    `pack_levels` with headroom, see `dtx_pack_levels`). Without them this
    is byte-identical to the legacy path.
    """
    pl = tuple(pack_levels or levels)
    spans = sorted(dtx_spans or [])
    span_at = {s: e for s, e in spans}
    words = []
    i, lat = 0, len(idx)
    while i < lat:
        if i in span_at:
            n = span_at[i] - i
            base = ccodec_data_range(pl)
            while n > 0:
                room = (1 << ccodec_word_bits(levels)) - base
                if room < 1:
                    raise ValueError("no control headroom; use dtx_pack_levels")
                take = min(n, room)
                words.append(base + take - 1)
                n -= take
            i = span_at[i]
            continue
        w = 0
        for d, lv in zip(idx[i], pl):
            c = min(max(int(d), 0), lv - 1)
            w = w * lv + c
        words.append(w)
        i += 1
    return words


def ccodec_unpack_word(word: int, levels: tuple[int, ...]) -> list[int]:
    out = [0] * len(levels)
    for i in range(len(levels) - 1, -1, -1):
        out[i] = word % levels[i]
        word //= levels[i]
    if word:
        raise ValueError("word overflows the mixed-radix range")
    return out


def latent_silence_spans(wav: Path, latent_hz: float, *,
                         thresh_db: float = -40.0, min_len: int = 3) -> list[tuple[int, int]]:
    """Find low-energy spans in an audio file for DTX elision.

    RMS per latent frame vs the utterance peak; spans of at least `min_len`
    latents below `thresh_db` come back as (start, end) pairs. Short blips
    (plosive closures) stay transmitted.
    """
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "m.s16"
        subprocess.run(["sox", str(wav), "-r", "16000", "-c", "1", "-b", "16",
                        "-e", "signed-integer", "-t", "raw", str(raw)],
                       check=True, capture_output=True)
        pcm = np.fromfile(raw, dtype=np.int16).astype(float)
    per = max(1, int(round(16000 / latent_hz)))
    n = len(pcm) // per
    if not n:
        return []
    rms = np.sqrt((pcm[:n * per].reshape(n, per) ** 2).mean(axis=1))
    thr = rms.max() * (10 ** (thresh_db / 20))
    spans, s = [], None
    for i, q in enumerate(rms < thr):
        if q and s is None:
            s = i
        elif not q and s is not None:
            spans.append((s, i))
            s = None
    if s is not None:
        spans.append((s, n))
    return [(s, e) for s, e in spans if e - s >= min_len]


def ccodec_recover(utt: "pl4.Utterance", levels: tuple[int, ...], word_bits: int, *,
                   pack_levels: tuple[int, ...] | None = None,
                   expect_latents: int | None = None
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Place received latent words by start frame and expand DTX run words.

    Uncovered collapsed positions stay erased; run words expand to silent
    (non-erased) spans. Returns ((E, D) codes, (E,) erasure mask, (E,)
    silence mask). Without control words this matches the legacy path.
    """
    pl = tuple(pack_levels or levels)
    data_range = ccodec_data_range(pl)
    collapsed = utt.descriptor.frames if utt.descriptor is not None else None
    if collapsed is None:
        collapsed = max((s.start_frame + (len(s.words) - 1) * s.stride + 1
                         for s in utt.segments if s.words), default=0)
    words: list[int | None] = [None] * collapsed
    for seg in utt.segments:
        for i, w in enumerate(seg.words):
            at = seg.start_frame + i * seg.stride
            if 0 <= at < collapsed:
                words[at] = w
    idx_rows, erased, silent = [], [], []
    for w in words:
        if w is None:
            idx_rows.append([0] * len(levels))
            erased.append(True)
            silent.append(False)
        elif pack_levels is not None and w >= data_range:
            for _ in range(w - data_range + 1):
                idx_rows.append([0] * len(levels))
                erased.append(False)
                silent.append(True)
        else:
            idx_rows.append(ccodec_unpack_word(w, pl))
            erased.append(False)
            silent.append(False)
    idx = np.array(idx_rows, dtype=np.int64).reshape(-1, len(levels))
    erased_a = np.array(erased, dtype=bool)
    silent_a = np.array(silent, dtype=bool)
    if expect_latents is not None and len(idx) < expect_latents:
        pad = expect_latents - len(idx)
        idx = np.vstack([idx, np.zeros((pad, len(levels)), dtype=np.int64)])
        erased_a = np.concatenate([erased_a, np.ones(pad, dtype=bool)])
        silent_a = np.concatenate([silent_a, np.zeros(pad, dtype=bool)])
    return idx, erased_a, silent_a


def pick_clips(n: int, corpus: str = "ljspeech") -> list[tuple[str, str]]:
    if corpus == "vctk":
        refs = json.load(open(ROOT / "demo/vctk_refs.json"))
        by_spk: dict[str, list[str]] = {}
        for stem in sorted(refs):
            by_spk.setdefault(stem.split("_")[0], []).append(stem)
        # Round-robin across speakers so small n still covers both voices.
        out, round_ = [], 0
        while len(out) < n and any(len(v) > round_ for v in by_spk.values()):
            for spk in sorted(by_spk):
                if len(by_spk[spk]) > round_ and len(out) < n:
                    out.append(by_spk[spk][round_])
            round_ += 1
        return [(c, refs[c]) for c in out]
    meta = {}
    for line in open(LJ / "metadata.csv", encoding="utf-8"):
        parts = line.rstrip("\n").split("|")
        meta[parts[0]] = parts[-1]
    have = [p.stem for p in sorted((LJ / "wavs").glob("*.wav")) if p.stem in meta]
    have.sort(key=lambda c: (-len(meta[c].split()), c))
    return [(c, meta[c]) for c in have[:n]]


def chunk_bytes(blob: bytes, mtu: int) -> list[bytes]:
    """Split a codec byte stream into indexed packets for loss accounting."""
    cap = mtu - C2_CHUNK_OVERHEAD
    if cap <= 0:
        raise ValueError("MTU too small for chunk framing")
    return [i.to_bytes(2, "big") + blob[i:i + cap]
            for i in range(0, len(blob), cap)]


def reassemble_chunks(got: list[bytes], total_len: int, mtu: int) -> tuple[bytes, float]:
    """Place delivered chunks by index; missing bytes are zeroed.

    Returns (byte stream, gap fraction of bytes lost).
    """
    cap = mtu - C2_CHUNK_OVERHEAD
    buf = bytearray(total_len)
    seen = [False] * len(chunk_bytes(b"\x00" * total_len, mtu))
    for pkt in got:
        idx = int.from_bytes(pkt[:2], "big") // cap
        if 0 <= idx < len(seen):
            seen[idx] = True
            owned = pkt[2:]
            buf[idx * cap:idx * cap + len(owned)] = owned
    lost = sum(1 for s in seen if not s)
    return bytes(buf), (lost / len(seen) if seen else 1.0)


def ccodec_load(ckpt: str):
    """Load a C checkpoint. Torch is imported here so the rest of the
    harness runs without it."""
    import torch

    from phonelink.ccodec.model import CCodec, Config

    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = Config(**{**state["config"], "levels": tuple(state["config"]["levels"])})
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CCodec(cfg).to(dev).eval()
    model.load_state_dict(state["state"])
    return model, cfg, dev


def ccodec_encode_wav(model, cfg, dev, wav: Path) -> np.ndarray:
    """WAV -> (L, D) FSQ integer codes at 100/stride Hz."""
    import torch

    from phonelink.ccodec import features as CF

    feats = CF.extract(wav).astype(np.float32)
    feats = feats[:len(feats) - len(feats) % cfg.stride]
    with torch.no_grad():
        return model.encode_indices(torch.from_numpy(feats)[None].to(dev))[0].cpu().numpy()


def erased_runs(erased) -> list[tuple[int, int]]:
    """Contiguous True spans in a bool mask as (start, end) pairs."""
    er = np.asarray(erased, dtype=bool)
    if not er.size or not er.any():
        return []
    edges = np.diff(er.astype(np.int8))
    starts = list(np.nonzero(edges == 1)[0] + 1)
    ends = list(np.nonzero(edges == -1)[0] + 1)
    if er[0]:
        starts.insert(0, 0)
    if er[-1]:
        ends.append(len(er))
    return list(zip(starts, ends))


def ccodec_decode_to_wav(model, dev, idx: np.ndarray, erased: np.ndarray, out: Path,
                           mute_gap_latents: int = 0,
                           mute_exact: np.ndarray | None = None) -> None:
    """(L, D) codes + (L,) erasure mask -> FARGAN speech. Short gaps are
    infilled from surrounding context by the bidirectional decoder (marked
    via meta); erased runs longer than `mute_gap_latents` render as silence
    instead of a confident-sounding tone with no context behind it.
    `mute_exact` (e.g. DTX silence spans) is muted sample-exactly."""
    import torch

    from phonelink.ccodec import features as CF

    with torch.no_grad():
        feats = model.decode_indices(torch.from_numpy(np.asarray(idx))[None].to(dev),
                                     torch.from_numpy(np.asarray(erased,
                                                                 dtype=bool))[None].to(dev)
                                     )[0].cpu().numpy()
    CF.synthesize(feats, out)
    spans = ([s for s in erased_runs(mute_exact)] if mute_exact is not None
             else [s for s in erased_runs(erased) if s[1] - s[0] > mute_gap_latents]
             if mute_gap_latents else [])
    if spans:
        per = 160 * model.cfg.stride  # 16 kHz PCM samples per latent frame
        import wave

        with wave.open(str(out), "r") as w:
            params, frames = w.getparams(), w.readframes(w.getnframes())
        pcm = np.frombuffer(bytearray(frames), dtype=np.int16).copy()
        for s, e in spans:
            pcm[s * per:min(e * per, len(pcm))] = 0
        with wave.open(str(out), "w") as w:
            w.setparams(params)
            w.writeframes(pcm.tobytes())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", type=int, default=2)
    ap.add_argument("--corpus", choices=["ljspeech", "vctk"], default="ljspeech",
                    help="vctk = 2-speaker held-out set, refs are ASR consistency "
                    "transcripts (demo/vctk_refs.json), not human text")
    ap.add_argument("--channels", nargs="+", default=["awgn", "mpp"])
    ap.add_argument("--snr", type=float, nargs="+", default=[0, 4])
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--codecs", nargs="+", default=["source", "pav2f", "codec2"],
                    choices=["source", "pav2f", "codec2", "ccodec"])
    ap.add_argument("--ccodec-ckpt", default="demo/ccodec/runs/smoke/best.pt")
    ap.add_argument("--dtx", action="store_true",
                    help="elide low-energy latent spans as run words (talkspurt DTX)")
    ap.add_argument("--dtx-db", type=float, default=-40.0,
                    help="silence threshold below utterance peak RMS for --dtx")
    ap.add_argument("--interleave", action="store_true",
                    help="stride-interleaved PL4: unit t rides in packet t %% k, "
                    "so one lost codeword costs scattered singles, not a hole")
    ap.add_argument("--mode", default="qpsk-r1/5")
    ap.add_argument("--codebook", default="phonelink/data/base_ljspeech_lpc64.npz")
    ap.add_argument("--out", default="demo/harness/smoke")
    ap.add_argument("--cache", default="demo/pl4/traces")
    ap.add_argument("--skip-asr", action="store_true")
    ap.add_argument("--asr-shards", type=int, default=3)
    args = ap.parse_args(argv)

    try:
        from data2g import config as _dc  # noqa: F401
    except ImportError:
        sys.exit("Data2G not importable: add /storage5/dev/Data2G to PYTHONPATH")

    out = Path(args.out)
    wavdir = out / "wav"
    wavdir.mkdir(parents=True, exist_ok=True)
    mtu = lt.best_mtu(args.mode)
    model = a.Codebook.load(args.codebook) if "pav2f" in args.codecs else None
    c2 = codec2ref.Codec2700C() if "codec2" in args.codecs else None
    if "ccodec" in args.codecs:
        cmodel, ccfg, cdev = ccodec_load(args.ccodec_ckpt)
        clevels = tuple(int(l) for l in ccfg.levels)
        cwb = ccodec_word_bits(clevels)
        ctag = ccodec_tag(ccfg.stride, clevels)
        csys = f"ccodec-{ccfg.bps:g}"
    clips = pick_clips(args.clips, args.corpus)
    srcdir = (ROOT / "demo/open_speech/vctk/wav" if args.corpus == "vctk"
              else LJ / "wavs")
    items, meta = [], {}

    def add(system, clip, ref, ch, snr, seed, wav, air_s, speech_s, extra=None):
        items.append({"id": wav.name, "wav": str(wav.resolve()), "ref": ref})
        meta[wav.name] = {"system": system, "clip": clip, "channel": ch,
                          "snr_db": snr, "seed": seed, "air_s": air_s,
                          "speech_s": speech_s, **(extra or {})}

    # --- per-clip prep: encode each codec once, count framed bytes ---------
    jobs = []  # (codec, clip, ref, speech_s, packets, total_bytes, extra)
    for ci, (clip, ref) in enumerate(clips):
        src = srcdir / f"{clip}.wav"
        speech_s = float(subprocess.run(["soxi", "-D", str(src)], capture_output=True,
                                        text=True, check=True).stdout)
        add("source", clip, ref, "-", None, 0, src, 0.0, speech_s,
            {"codec_bps": None, "framed_bytes": 0})
        print(f"prepared {clip} ({speech_s:.1f} s)", flush=True)
        if "pav2f" in args.codecs:
            fs = a.analyze(a.read_wav(src))
            pk = pav2f.encode_packets(fs, model, hop=2, utterance=ci % 256, mtu=mtu)
            n_cw = lt.burst_codewords(pk, args.mode)
            clean = wavdir / f"{clip}_pav2f_clean.wav"
            if not clean.exists():
                dec = pav2f.decode_packets(
                    pav2f.encode_packets(fs, model, hop=2, mtu=mtu), model)
                a.save_wav(clean, pav2f.synthesize(dec, model))
            add("pav2f-450 (codec only)", clip, ref, "clean", None, 0, clean, 0.0,
                speech_s, {"codec_bps": 450, "framed_bytes": sum(len(p) for p in pk)})
            jobs.append(("pav2f-450", clip, ref, speech_s, pk, n_cw,
                         {"codec_bps": 450, "framed_bytes": sum(len(p) for p in pk)}))
        if "codec2" in args.codecs:
            pcm, _ = codec2ref.pcm_wav_to_s16(src)
            blob = c2.encode(pcm)
            pk = chunk_bytes(blob, mtu)
            n_cw = lt.burst_codewords(pk, args.mode)
            clean = wavdir / f"{clip}_codec2_clean.wav"
            if not clean.exists():
                codec2ref.s16_to_wav(c2.decode(blob), clean)
            add("codec2-700c (codec only)", clip, ref, "clean", None, 0, clean, 0.0,
                speech_s, {"codec_bps": 700, "framed_bytes": sum(len(p) for p in pk)})
            jobs.append(("codec2-700c", clip, ref, speech_s, pk, n_cw,
                         {"codec_bps": 700, "framed_bytes": sum(len(p) for p in pk),
                          "blob_len": len(blob)}))
        if "ccodec" in args.codecs:
            idx = ccodec_encode_wav(cmodel, ccfg, cdev, src)
            spans = []
            if args.dtx:
                spans = [(s, min(e, len(idx))) for s, e in
                         latent_silence_spans(src, 100.0 / ccfg.stride,
                                              thresh_db=args.dtx_db)]
                spans = [(s, e) for s, e in spans if e > s]
            use_dtx = bool(spans)
            cpl_use = dtx_pack_levels(clevels) if use_dtx else clevels
            cid = C_CODEC_DTX_ID if use_dtx else C_CODEC_ID
            csysd = csys + ("-dtx" if use_dtx else "") + ("-il" if args.interleave else "")
            units = [pl4.Unit(w, 1) for w in ccodec_pack_indices(
                idx, clevels, pack_levels=cpl_use, dtx_spans=spans)]
            pk = pl4.packetize(units, bits=cwb, codec_id=cid,
                               codebook_tag=ctag, utterance=ci % 256, mtu=mtu,
                               interleave=args.interleave)
            n_cw = lt.burst_codewords(pk, args.mode)
            clean = wavdir / f"{clip}_{csysd}_clean.wav"
            if not clean.exists():
                if spans:
                    sm = np.zeros(len(idx), dtype=bool)
                    for s, e in spans:
                        sm[s:e] = True
                    ccodec_decode_to_wav(cmodel, cdev, idx,
                                         np.zeros(len(idx), dtype=bool), clean,
                                         mute_exact=sm)
                else:
                    ccodec_decode_to_wav(cmodel, cdev, idx,
                                         np.zeros(len(idx), dtype=bool), clean)
            add(f"{csysd} (codec only)", clip, ref, "clean", None, 0, clean, 0.0,
                speech_s, {"codec_bps": ccfg.bps,
                           "framed_bytes": sum(len(p) for p in pk),
                           "ckpt": args.ccodec_ckpt, "dtx": use_dtx,
                           "dtx_silenced": sum(e - s for s, e in spans)})
            jobs.append((csysd, clip, ref, speech_s, pk, n_cw,
                         {"codec_bps": ccfg.bps,
                           "framed_bytes": sum(len(p) for p in pk),
                           "latent_frames": len(idx),
                           "utterance": ci % 256,
                           "ckpt": args.ccodec_ckpt, "dtx": use_dtx,
                           "pack_levels": list(cpl_use)}))

    # --- traces: one burst shape per (clip, codec) x channel x snr x seed --
    tjobs = sorted({(args.cache, args.mode, ch, snr, 1000 * s + ci, n_cw)
                    for j, (_, _, _, _, _, n_cw, _) in enumerate(jobs)
                    for ci in [j] for ch in args.channels
                    for snr in args.snr for s in range(args.seeds)})
    traces = {j[1:]: lt.cached_trace(*j) for j in tjobs}
    print(f"{len(traces)} Data2G traces", flush=True)

    # --- deliver, render, record ------------------------------------------
    for j, (system, clip, ref, speech_s, pk, n_cw, extra) in enumerate(jobs):
        for ch in args.channels:
            for snr in args.snr:
                for s in range(args.seeds):
                    tr = traces[(args.mode, ch, snr, 1000 * s + j, n_cw)]
                    got = lt.deliver(pk, tr)
                    cw_total = max(tr.n_cw - 1, 1)
                    cw_err = 1.0 - sum(tr.data_ok) / cw_total
                    tag = system.replace("/", "").replace(" ", "_")
                    w = wavdir / f"{clip}_{tag}_{ch}_{snr:+g}_s{s}.wav"
                    if system == "pav2f-450":
                        if got:
                            dec = pav2f.decode_packets(got, model, hop=2)
                            a.save_wav(w, pav2f.synthesize(dec, model))
                            lost = float(dec.gap_fraction)
                        else:
                            a.save_wav(w, np.zeros(int(speech_s * a.RATE)))
                            lost = 1.0
                    elif system.startswith("ccodec-"):
                        # Contender C: PL4 latents through the trace; lost spans
                        # go to the infill decoder as erasures, marked in meta.
                        # Codec id 4 = DTX packing (restricted levels + runs).
                        utt = pl4.reassemble(got, bits=cwb,
                                             utterance=extra["utterance"])
                        if utt.descriptor is not None:
                            is_dtx = (utt.descriptor.codec_id == C_CODEC_DTX_ID)
                            desc_ok = (utt.descriptor.codec_id in
                                       (C_CODEC_ID, C_CODEC_DTX_ID)
                                       and utt.descriptor.codebook_tag == ctag)
                        else:  # both descriptor copies lost: fall back to the
                            is_dtx = bool(extra.get("dtx"))  # send-side record
                            desc_ok = False
                        cpl = (tuple(extra["pack_levels"]) if is_dtx else None)
                        ridx, rerased, rsilent = ccodec_recover(
                            utt, clevels, cwb, pack_levels=cpl,
                            expect_latents=extra["latent_frames"])
                        ccodec_decode_to_wav(cmodel, cdev, ridx, rerased, w,
                                             mute_exact=rsilent if is_dtx else None)
                        lost = float(rerased.mean()) if len(rerased) else 1.0
                        extra = {**extra, "descriptor_lost": not desc_ok,
                                 "reconstructed_spans": bool(lost and lost > 0)}
                    else:  # codec2-700c: missing chunks -> silence spans
                        blob_len = extra["blob_len"]
                        _stream, gap = reassemble_chunks(got, blob_len, mtu)
                        n_frames = blob_len // c2.bytes_per_frame
                        got_idx = {int.from_bytes(p[:2], "big") //
                                   (mtu - C2_CHUNK_OVERHEAD) for p in got}
                        per = max(1, (mtu - C2_CHUNK_OVERHEAD) // c2.bytes_per_frame)
                        pcm_out = bytearray()
                        zero_frame = b"\x00" * c2.bytes_per_frame
                        full = {i: _stream[i * c2.bytes_per_frame:(i + 1) *
                                           c2.bytes_per_frame]
                                for i in range(n_frames)}
                        for i in range(n_frames):
                            chunk = i // per
                            if chunk in got_idx and len(full[i]) == c2.bytes_per_frame:
                                pcm_out += c2.decode(full[i])
                            else:
                                pcm_out += b"\x00" * c2.samples_per_frame * 2
                        codec2ref.s16_to_wav(bytes(pcm_out), w)
                        lost = gap
                        _ = zero_frame
                    add(system, clip, ref, ch, snr, s, w, tr.burst_seconds, speech_s,
                        {**extra, "lost_frac": round(lost, 3),
                         "codeword_error_rate": round(cw_err, 3),
                         "acquired": tr.acquired,
                         "utterance_complete": lost == 0.0})

    json.dump(items, open(out / "items.json", "w"), indent=1)
    json.dump(meta, open(out / "meta.json", "w"), indent=1)
    json.dump(vars(args), open(out / "args.json", "w"), indent=1)
    if args.skip_asr:
        summarize(out, scored=False)
        return
    score(out, shards=args.asr_shards)
    summarize(out)


def score(out: Path, shards: int = 3):
    items = json.load(open(out / "items.json"))
    voice = ROOT / ".voice-venv/bin/python"
    procs = []
    for k in range(shards):
        part = items[k::shards]
        if not part:
            continue
        src, dst = out / f"items.{k}.json", out / f"scored.{k}.json"
        json.dump(part, open(src, "w"))
        procs.append((subprocess.Popen(
            [str(voice), str(ROOT / "scripts/asr_score.py"), str(src), str(dst)]), dst))
    merged = []
    for proc, dst in procs:
        if proc.wait():
            raise RuntimeError(f"asr_score shard failed: {dst}")
        merged += json.load(open(dst))
    json.dump(merged, open(out / "scored.json", "w"), indent=1)


def summarize(out: Path, scored: bool = True):
    meta = json.load(open(out / "meta.json"))
    air = defaultdict(lambda: [0.0, 0.0])
    for m in meta.values():
        if m["channel"] in ("-", "clean"):
            continue
        air[m["system"]][0] += m["air_s"]
        air[m["system"]][1] += m["speech_s"]
    rows, wer = [], {}
    if scored:
        wer = defaultdict(list)
        for it in json.load(open(out / "scored.json")):
            m = meta[it["id"]]
            wer[(m["system"], m["channel"], m["snr_db"])].append(it["wer"])
        rows = [{"system": s, "channel": c, "snr_db": snr, "n": len(v),
                 "wer": round(float(np.mean(v)), 3)}
                for (s, c, snr), v in sorted(wer.items())]
    report = {
        "schema": 1,
        "rows": rows,
        "air_per_speech_s": {s: round(x / y, 3) if y else None
                             for s, (x, y) in air.items()},
        "channel": "Data2G hfchannel presets through data2g.modem "
                   "(real demod + CRC); not the toy DBPSK, not raw IQ errors",
        "snr_convention": "average TX power vs noise in 2500 Hz",
        "data2g_commit": __import__("phonelink.loss_trace", fromlist=["x"]).data2g_commit(),
        "asr": "faster-whisper base.en, int8 CPU, local; best of VAD/no-VAD, "
               "max 128 tokens; screening only, not a listening test",
    }
    json.dump(report, open(out / "report.json", "w"), indent=1)
    print("\nairtime per second of speech:", report["air_per_speech_s"])
    for r in rows:
        snr = f"{r['snr_db']:+g} dB" if r['snr_db'] is not None else "clean"
        print(f"  {r['system']:22} {r['channel']:6} {snr:>7}  "
              f"WER {r['wer']:.2f} (n={r['n']})")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--summarize":
        summarize(Path(sys.argv[2]))
    elif len(sys.argv) > 2 and sys.argv[1] == "--score":
        # Rescore existing renders (e.g. rendered with --skip-asr while the
        # GPU was busy training) and rewrite the report.
        score(Path(sys.argv[2]))
        summarize(Path(sys.argv[2]))
    else:
        main()
