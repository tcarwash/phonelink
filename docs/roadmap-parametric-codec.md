# Phonelink direction: parametric codec with a learned decoder

Status: proposal (written after a KittenTTS review), reconciled with the
existing docs and code on 2026-12-24 (mapping below). The proof-of-concept
 KittenTTS claim in the text below ("summary from a web search") is still
unverified against the ONNX graph; treat section 2 as a hypothesis, not a
measured result.

## 1. The goal

Reproducible, extremely low bitrate reconstructed speech over HF, VHF and UHF
radio. The target is a standalone K6 receiver and transmitter. Success is
intelligible speech that survives real channel conditions at the lowest
airtime, not the lowest bitrate on a clean link.

## Reconciliation with what already exists (2026-12-24)

- `codec-research.md` track A (acoustic LPC units, PAV2-F 450/900 bps) is
  this roadmap's contender B / "baseline to beat". Track B (streaming
  phoneme/CTC recognition) overlaps step 5's text-mode fallback work but is
  a separate sender-side recognizer problem; keep it separate from the
  acoustic codec.
- `radio-word-v3.md` / `symbolic-sotto-prototype.md` (v2/v3 symbolic
  text-oracle phoneme packets, Sotto-TTS receive-side rendering) are the
  oracle-ceiling ancestors of step 5, not the core codec. Their lesson
  stands: oracle phonemes from known text say nothing about
  microphone-to-phoneme recognition, and word units are single points of
  failure.
- `preliminary-phoneme-alignment.md` (Whisper word anchors + Sotto duration
  priors, timing unverified) is candidate training-label material for step
  3's optional manner auxiliary loss, not an encoder. Do not train on it
  before transcripts are human-verified.
- `pl4-experiment.md` steps 1-5 plus `rade_vs_pav2f.py` already implement
  most of roadmap steps 1-2 and 4: PL4 packetization, Data2G loss-trace +
  replay harness, B head-to-head vs RADE (D) with ASR WER, and contender C
  scaffolding (`phonelink/ccodec/`, `scripts/ccodec_{features,train,eval}.py`).
  What was missing and is added here: a unified any-codec entry point
  (`scripts/codec_harness.py`) and the Codec2 700C external-reference
  baseline (`phonelink/codec2ref.py`, system libcodec2 via ctypes, never
  bundled). C's Data2G-trace replay (packetization of FSQ indices) and the
  fixed-point M0 decoder (step 6) remain open.
- Channel-model correction: the toy DBPSK in `rfsim_bridge.py` / sweeps in
  `docs/experiments.md` use idealized timing and packet boundaries. The
  harness in this plan uses Data2G's real modem (`modulate`/`receive`/
  `decode_received`) with CRC-verified delivery instead. RFSim stays a
  read-only dependency; its profiles are not on the PL4 path.

Constraints from `AGENTS.md`:

- Identity (callsign, profile ID, speaker embedding) never goes into the
  acoustic tokens. Data2G session metadata carries the callsign. A PC voice-pack
  lookup is out of band and verified independently.
- Every result reports actual demodulated BER/PER, the RFSim profile, SNR,
  seed, codec and frame overhead, speech duration, and modem airtime. An IQ
  sample error is never called a packet error without decoding it.
- Firmware targets Cortex-M0 with no malloc and no FPU, and needs host-vs-ARM
  equivalence checks.
- No on-device voice TX/RX claims until real mic and speaker paths work.
- No transmission without human authorization on a legal frequency.
- No pretrained model downloads or private voice uploads without user agreement.
  Avoid bundling non-MIT audio/RF library source.
- The frozen v1 dictionary stays stable. Changes need a new version and
  compatibility tests.

## 2. Why not build on TTS (KittenTTS review)

KittenTTS is a StyleTTS2-derived ONNX model: text, then espeak-ng IPA phonemes,
then a text encoder, then duration/F0/energy predictors (conditioned on a
256-d style vector), then a decoder to 24 kHz audio. This summary comes from a
web search, not from reading the source or the ONNX graph.

Possible cut points in that pipeline:

| Cut point | Approx. rate | Notes |
|---|---|---|
| Phoneme IDs | ~100-150 bps | No prosody. The receiver invents timing and pitch. |
| Phonemes + durations | ~200-300 bps | Restores rhythm. |
| + coarse F0/energy contour | ~300-600 bps | Needs the predictor outputs to be overridable. |
| Style vector (256-d) | one-time | Out of band only. Never in acoustic tokens. |
| Decoder input features | tens of kbps | Needs a retrained VQ bottleneck. Too big. |

Why it is not the core:

1. Kitten only covers the receiver side. The transmitter still needs a mic to
   phoneme/duration/F0 extractor, which is the hard part. A TTS proof does not
   show microphone-to-phoneme recognition.
2. Phoneme-only transmission is fragile. One wrong phoneme becomes a different
   word, and HF/VHF links produce errors routinely.
3. Voices are presets, so output does not sound like the sender.
4. The model is 25-80 MB and cannot run on a Cortex-M0.
5. espeak-ng is GPL. It is acceptable as a build-time tool, not bundled.

Kitten remains useful as a PC-side renderer for a text-mode fallback (section 4,
step 5).

## 3. Proposed architecture

```
mic -> analysis encoder -> low-rate quantizer -> FEC/interleave -> Data2G/modem -> RF
RF -> modem -> FEC decode/concealment -> token decoder -> small neural/parametric vocoder -> speaker
```

- Frame rate about 12-25 Hz, with a heavily quantized bottleneck (VQ or FSQ).
  Target 300-800 bps before FEC.
- The tokens carry content and prosody only. Speaker character comes from an
  out-of-band voice profile, selected or verified separately.
- The decoder runs on a PC first. The K6 acts as the modem. A fixed-point
  decoder on the M0 is a stretch goal after the bitstream is frozen.
- The bitstream is versioned in the same way as the v1 dictionary.

## 4. Roadmap

1. **Baseline.** Run an existing low-rate parametric codec (for example Codec2
   700C/450 as an external reference; it is LGPL, so do not bundle it) through
   RFSim. Record BER/PER, airtime and intelligibility. This sets the floor to beat.
2. **Evaluation harness.** Any codec goes in. The harness runs it through
   RFSim profiles (AWGN, MPP, NVIS-D) with seeds, then reports bitrate, airtime,
   demodulated BER/PER, SNR and intelligibility. Intelligibility uses ASR word
   error rate (needs approval for a model download) plus a small set of
   listening tests. All later work is compared on this harness.
3. **Learned low-rate codec.** Train a small encoder, quantizer and decoder
   on workbench data (explicit speaker permission, train/validation split,
   quality measurements) or on licensed data. Sweep frame rate and codebook
   size against the harness.
4. **Error robustness.** Add interleaving, FEC (Hamming and stronger), and frame
   loss concealment. Optimize graceful degradation, since it is probably worth
   more than the last 100 bps.
5. **Text-mode fallback.** Phoneme IDs plus durations at about 100-300 bps,
   rendered on the PC (Kitten is a candidate), for channels too poor for
   parametric speech. Keep it separate from the core codec.
6. **K6 integration.** Freeze the bitstream, then build K6 modem integration
   through the Data2G `PHONELINK` KISS group, then fixed-point decoder work on the
   M0 with host-vs-ARM equivalence tests. Distinguish the CPU-only emulator from
   full K6 board/audio peripheral simulation.

## 5. Risks and open questions

- Is there a fixed target bitrate or channel? That decides how to choose between
  step 3 and step 5.
- Training data volume. Workbench enrollment gives about 60-90 s per speaker,
  which is far too little to train a codec. It is enough only for voice-profile
  adaptation.
- Intelligibility metric choice. ASR WER favors content over naturalness, so it
  needs pairing with listening tests.
- Compute budget for the PC decoder. Keep it realtime on a modest CPU.

## 6. Immediate next step

Done 2026-12-24 for the packet codecs: `scripts/codec_harness.py` is the
unified entry point (any packet codec in, same Data2G-trace channel and ASR
scoring out), with `phonelink/codec2ref.py` as the Codec2 700C external
reference. First run (`demo/harness/baseline1`, 2 LJSpeech clips, awgn/mpp
at 0/4 dB, qpsk-r1/5): source WER 0.02, codec2-700c 0.19-0.22 everywhere,
pav2f-450 0.83-0.88 (at its codec floor, matching the 78% floor in
`pl4-experiment.md`). Transport delivers at these SNRs; the PAV2 codec is
the blocker, not the link. Airtime per speech second: pav2f 2.01,
codec2 3.09.

Still open after the r1 run: pushing C toward the Codec2 floor (more
capacity/steps or wider levels), text-mode fallback (step 5), and K6 modem
integration + fixed-point M0 work (step 6). RADE keeps its own waveform
path (`scripts/rade_vs_pav2f.py`). No model downloads were needed beyond
the already-cached local ASR model.

### C packetization + first Data2G comparison (done 2026-12-24)

`scripts/codec_harness.py` gained a `ccodec` codec: one mixed-radix FSQ word
per latent frame in PL4 (new codec id 3, 16-bit config tag that rejects
mismatched checkpoints), lost spans recovered as erasure flags into the
bidirectional infill decoder, every filled span marked via
`reconstructed_spans` in meta. Same conditions as baseline1
(`demo/harness/ccodec1`, 2 LJSpeech clips, awgn/mpp at 0/4 dB, qpsk-r1/5,
smoke checkpoint `demo/ccodec/runs/smoke/best.pt`, 300 bps):

- ccodec-300 clean 0.78 WER, through-channel 0.78-0.87; pav2f-450 0.86-0.88;
  codec2-700c 0.20-0.28; source 0.10.
- Transport delivered everything at these SNRs (0% latent loss, no
  descriptor losses), so the channel numbers equal the codec floor and the
  infill path is still unexercised. Lower SNRs and more seeds are needed to
  test graceful degradation.
- Airtime per speech second: ccodec 1.47, pav2f 2.01, codec2 3.09.

Caveats: the smoke checkpoint trained 600 steps on dev-clean and validated
on the same shard, so it is an overfit demo, not a trained codec; n=2 clips
is tiny, and ASR re-runs of identical renders vary by a few points
(source 0.02 in baseline1 vs 0.10 here), so treat small gaps as noise.
LJSpeech is unseen by the checkpoint (different corpus), which is the one
fair part of the setup.

### Real C training run + full comparison (done 2026-12-24)

- Shards: `demo/ccodec/train-clean-100.npz` (28,539 utts, 251 speakers,
  100.6 h) and `demo/ccodec/test-clean.npz` (2,620 utts, 40 speakers,
  5.4 h), both FARGAN features via `scripts/ccodec_features.py`. The box
  sandbox blocks multiprocessing sockets, so large shards were built on
  tyler-ldesktop via remote_dev; a serial fallback script was used for the
  local probe only.
- Training: `demo/ccodec/runs/r1-full`, same config as smoke (stride 4,
  levels 8x8x8x8 = 300 bps, hidden 192), 20,000 steps on the Navi 22 GPU
  (`HSA_OVERRIDE_GFX_VERSION=10.3.0`, required: ROCm 6.3 wheels ship no
  gfx1031 kernels; without it torch fails with `invalid device function`).
  95 min. Best held-out valid_clean 0.2602 at step 20000 (smoke: 0.477 on
  its own train shard).
- Eval `demo/harness/r1full` (2 LJSpeech clips, awgn/mpp/mps/nvis-d,
  -6..+4 dB, 3 seeds, qpsk-r1/5; same n_cw so smoke-run traces reused).
  r3-225 (`demo/ccodec/runs/r3-225`, stride 4, levels 8x3 = 225 bps, 20k
  steps, best valid_clean 0.3137) repeats the grid in `demo/harness/r3full`:

| WER (n=6) | -6 | -4 | -2 | 0 | +4 |
|---|---|---|---|---|---|
| ccodec-300 awgn | 0.62 | 0.47 | 0.45 | 0.45 | 0.45 |
| ccodec-300 mpp | 0.98 | 0.55 | 0.45 | 0.45 | 0.45 |
| codec2-700c mpp | 0.97 | 0.38 | 0.22 | 0.19 | 0.23 |
| pav2f-450 mpp | 1.00 | 0.88 | 0.85 | 0.86 | 0.86 |

  Full tables in `demo/harness/r1full/report.json` and
  `demo/harness/r3full/report.json`. C clean floor 0.45 at 300 bps
  (smoke was 0.78), 0.38 at 225 bps — the smaller codebook trained
  cleaner, though n=2 keeps small gaps inside ASR noise. Both beat B
  (0.86-0.88) everywhere, still behind Codec2 (0.19-0.23). Latent loss
  reaches 13-100% in the low cells, so the infill path is genuinely
  exercised this time, and degradation is gradual
  (mpp -4: 13% loss -> 0.55; nvis-d -2: 38% -> 0.64; mps -4: 42% -> 0.68).
  Airtime per speech second unchanged: ccodec 1.47, pav2f 2.01, codec2 3.09.
- Remaining caveats: n=2 clips; source-clean WER drifted 0.02 -> 0.14
  across runs (ASR noise, not signal); the loss is still RADE's feature
  distortion, not a listening test. Next: more capacity/steps or wider
  levels toward the Codec2 floor, then text-mode fallback (step 5) and K6
  modem + fixed-point work (step 6).

### r2: 450 bps C at pav2f's rate (done 2026-12-24)

Isolate rate from capacity: same hidden-192 model family, stride 4, levels
8x6 = 18 bits x 25 Hz = 450 bps (`demo/ccodec/runs/r2-450`, 20k steps on
train-clean-100, seed 2). Best held-out valid_clean 0.2047 (r1: 0.2602).
Eval `demo/harness/r2full` repeats the r1full grid with the r2 checkpoint
(same clips, 4 channels, -6..+4 dB, 3 seeds):

| WER (n=6) | clean | mpp -4 | mpp -2 | mps -4 | nvis-d -2 |
|---|---|---|---|---|---|
| ccodec-450 | 0.25 | 0.41 | 0.25 | 0.39 | 0.40 |
| codec2-700c | 0.19 | 0.36 | 0.24 | 0.34 | 0.42 |
| pav2f-450 | 0.88 | 0.88 | 0.88 | 0.87 | 0.89 |
| ccodec-300 (r1) | 0.45 | 0.55 | 0.45 | 0.68 | 0.64 |
| ccodec-225 (r3) | 0.38 | 0.42 | 0.38 | 0.55 | 0.41 |

At matched 450 bps, C beats B everywhere (0.25 vs 0.88 floor) and now
tracks Codec2 within a few points at every cell, slightly ahead on nvis-d
-2 dB (0.40 vs 0.42). Airtime per speech second: ccodec-450 2.07, pav2f
2.01, codec2 3.09 — near-Codec2 quality at B's airtime, 33% under Codec2's.
The rate push worked; remaining gap to Codec2 is small enough that the
next step is a listening check plus text-mode fallback (step 5) and K6
modem + fixed-point work (step 6), not another blind rate increase.

### Multi-speaker check (done 2026-12-24)

`--corpus vctk` added to the harness: 16 held-out VCTK utterances from two
speakers unseen in training (p227/p318), refs are local-ASR consistency
transcripts (`demo/vctk_refs.json` — the rainbow passage, cleanly
transcribed; source scores 0.00, so the method is sound). Eval
`demo/harness/vctk1` (r2-450 vs codec2, 4 channels, -4..+4 dB, 2 seeds,
n=32/cell):

| WER (n=32) | clean | mpp -2 | mps -2 | nvis-d -2 |
|---|---|---|---|---|
| ccodec-450 | 0.53 | 0.54 | 0.62 | 0.61 |
| codec2-700c | 0.15 | 0.19 | 0.27 | 0.22 |

The floor moved: C 0.25 (single LJSpeech voice) -> 0.53 (two unseen VCTK
voices), while Codec2 sits still (0.19 -> 0.15) — a learned codec holds
its speaker, a signal codec doesn't care. Split by speaker, C scores 0.72
on p227 vs 0.45 on p318 with Codec2 flat (0.27/0.25), so it's speaker
interaction, not just harder sentences — though VCTK clips are shorter
(3-8 s, less decoder context) and a different domain, so not all of the
gap is voice. Either way this promotes speaker conditioning up the queue
for the next training round.

### r4: speaker conditioning + flux loss (done 2026-12-24)

The multi-speaker gap (0.53 vs 0.25 floor; p227 0.72 vs p318 0.45 with
Codec2 flat) promotes speaker conditioning up the queue, and the clean
transcripts show consonant smearing even with no channel damage. r4
(`demo/ccodec/runs/r4-450`, same 450 bps shape as r2 for a direct read)
adds both at once — staged evaluation keeps them separable (LJ floor for
the flux term, VCTK gap for conditioning):
- Decoder-side FiLM on mean-pooled *latents*: receiver-computable, so
  train and inference see identical conditioning (no enrollment, no
  clean-feature leak). Zero-cost cousin of the review's speaker-embedding
  proposal.
- Cepstral-flux term (`--flux-w 2.0`): penalizes smeared onsets directly.
- Old checkpoints still load strictly (new modules only exist when the
  flag is on); `tests/test_ccodec_model.py` covers shapes, roundtrip,
  and the flux term (torch-only, skipped without it).
- Finished 20k steps (~89 min). Headline valid_clean 0.3923 looks worse
  than r2's 0.2047, but the logged loss now includes the 2.0x flux term —
  apples to oranges. Base-only loss on the test shard ties r2
  (0.1816 vs 0.1815), and flux-weighted loss is better (0.3784 vs
  0.4607): it learned smoother onsets at zero base-metric cost.
- Eval `demo/harness/r4full` repeats the r2full grid (LJ, r4 checkpoint):

| WER (n=6) | clean | mpp -4 | mpp -2 | mps -4 | nvis-d -2 |
|---|---|---|---|---|---|
| r4-450 | 0.17 | 0.17 | 0.17 | 0.46 | 0.17 |
| r2-450 | 0.25 | 0.41 | 0.25 | 0.39 | 0.40 |

  Slightly better-or-equal almost everywhere (mps -4 is the one
  regression, inside n=6 noise).
- Eval `demo/harness/r4vctk` repeats the vctk1 grid (16 VCTK clips,
  4 channels, -4..+4 dB, 2 seeds, n=32/cell):

| WER (n=32) | clean | mpp -2 | mps -2 | nvis-d -2 |
|---|---|---|---|---|
| r4-450 | 0.48 | 0.48 | 0.55 | 0.57 |
| r2-450 | 0.53 | 0.54 | 0.62 | 0.61 |

  About 5 points better in every non-destroyed cell. Ccodec-only
  per-speaker split: p227 0.717 -> 0.636, p318 0.449 -> 0.439 —
  conditioning helped the bad speaker most and narrowed the gap
  (0.27 -> 0.20), but most of the gap survives, and both speakers sit
  far above the single-voice LJ floor (0.17). FiLM earns its keep
  directionally; closing the rest wants stronger conditioning (the
  review's embedding/clustering ideas) or accepting that short-clip
  multi-speaker is just harder. Airtime 2.29x (shorter clips pay more
  burst overhead than LJ's 2.07x).

### Talkspurt DTX (done 2026-12-24)

The first sane trick is in: `--dtx` elides low-energy latent spans as
single-word silence runs. One FSQ dim is restricted by one level (8^5*7,
freeing 229376..262143 as run codepoints — no retraining, last-dim 7s
clamp to 6s), silence is detected per-latent against the utterance peak
(-40 dB, min 3 latents so plosive closures survive), and a new PL4 codec
id (4) tells the receiver which packing to unpack, so plain utterances
stay byte-identical with zero clamp cost. Long erased runs also render
as silence now instead of a context-free tone (`mute_gap_latents`, on by
default in the try tool).

Measured (`demo/harness/dtx2`, r2-450, same grid as baseline1): clean
0.23 WER, channel 0.27, airtime 2.007 s/s vs 2.067 without DTX — only ~3%
saved, because read speech at -40 dB is dense (5-10% of latents elided;
probe showed 15-25% of 20 ms frames under -35 dB). Conversational speech
with real pauses should save substantially more; the mechanism is proven,
the threshold wants tuning on QSO-style audio.

Not done yet: interleaving and entropy coding both need per-word position
or variable-length support the current fixed-bit PL4 packing can't express
— recorded as PL4 v2 framing work, not hacked in.

### Stride interleaving (done 2026-12-24)

PL4 gained a strided layout: unit `t` rides in packet `t % k` (STRIDED
flag in a formerly reserved header bit), so one lost codeword costs
scattered single latents instead of a contiguous hole, and the descriptor
additionally ships in packet `k//2`. The decoder places by
`start + j*k` with no extra side info; legacy packets decode untouched
(5 new tests). `--interleave` in the harness, r2-450, same grid as r2full
(`demo/harness/r2il`):

| WER (n=6) | mpp -4 | mps -4 | nvis-d -2 | airtime |
|---|---|---|---|---|
| contiguous | 0.41 | 0.39 | 0.40 | 2.07x |
| interleaved | 0.26 | 0.37 | 0.25 | 2.19x |

Consistent gains at the knee cells for +6% airtime (third descriptor
copy + round-up). Caveats: interleaving changes the packet count, so the
traces differ from the contiguous run — same seeds, different bursts, and
the interleaved draws lost fewer latents at mpp -4 (0.02 vs 0.19), so
part of the delta may be trace luck. Descriptor loss barely moved
(26/120 -> 23/120; total-loss cells dominate both). n=6 is thin — the
vctk lesson applies. Still: direction matches the review's benchmark on
all three knee cells, mechanism verified by unit test, cost measured.

### Near-live airtime (measured 2026-12-24)

The r2-450 checkpoint on faster Data2G modes (2 clips, 3 seeds, same
harness). Airtime is per second of speech, single burst, no repeat:

| Mode | Airtime | Clean | mpp floor SNR | mps floor SNR |
|---|---|---|---|---|
| qpsk-r1/2 (`demo/harness/r2live-r12`) | 0.93x | 0.35 | +2 dB | +4 dB |
| qpsk-r1/3 (`demo/harness/r2live-r13`) | 1.29x | 0.28 | 0 dB | 0 dB |
| qpsk-r1/5 (`demo/harness/r2full`) | 2.07x | 0.25 | -2 dB | -2 dB |

So yes, the codec you liked runs at live airtime on r1/2 — it costs
about 2-4 dB of reach versus r1/5, and short utterances pay the ~0.8 s
fixed burst overhead on top. Honest limits: this is airtime-live, not
conversation-live — the decoder is bidirectional over the whole buffered
utterance, so turn-taking still waits for the utterance plus the burst,
and true streaming needs a causal decoder (open step-3 work).

### Try-it tool (done 2026-12-24)

`scripts/ccodec_try.py` codes any sox-readable file (or `--record SECS`
from the mic) through a checkpoint and writes the reconstruction to
`demo/ccodec/try/`: clean roundtrip by default, `--gap START:DUR` to erase
one exact span and hear the infill, or `--trace CH,SNR,SEED` to replay a
real Data2G burst (e.g. `mpp,-6,7`: 81% codeword errors, 203/248 latents
infilled, still renders). Run with the f5-venv python; outputs stay out of
Git.
