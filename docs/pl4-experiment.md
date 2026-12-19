# PL4 experiment: buffered speech tokens vs. RADE (draft)

Branch: `exp/pl4`. Status: **design draft, nothing implemented yet.**
Offline desktop experiment only. Nothing here goes into K6 firmware,
`ag7su-blowfang`, Flux, Data2G or RFSim, and nothing is transmitted.

## Intent

Speech -> learned sub-phonetic tokens -> RF -> matching decoder -> speech.
No words, transcripts or ASR anywhere on the send or receive path.
Degradation should be graceful: a damaged span should still sound like the
right *kind* of sound, and a receiver may use surrounding context to fill a
short gap. Real-time streaming is not required; buffering a whole
utterance (seconds) is acceptable, especially on HF.

## Prior art this must beat: FreeDV RADE

RADE (Rowe & Valin, arXiv:2505.06671) already sends continuous latents
derived from vocoder features (spectrum, pitch, voicing) straight onto an
OFDM waveform, trained with an HF channel in the loop, decoded with FARGAN.
It is the speech counterpart of SSTVAE (SSTVAE's README credits it). A
BBFM variant for VHF/UHF FM radios exists (arXiv:2509.17286).

So the latent contender (old "D") is **RADE itself**, not a new model.
Phonelink's distinct claim must be one of:

1. **Reach through delay:** buffering + cross-packet parity + repeats get
   intelligible speech through SNR/fading where RADE (real-time) fails.
2. **Tokens are data:** relayable, store-and-forward, loggable, carried by
   Data2G broadcast groups. Analog latents can't be re-relayed losslessly.
3. **Context infill:** a receiver model fills masked token spans.

If C does not beat RADE on (1) at an acceptable latency, or offer (2) as a
real use case, stop and use RADE.

## Channel model: erasures, not bit errors

Data2G codewords already carry CRC-16/24/32 (`data2g/codes.py`) and the
broadcast group key is a CRC mask (`docs/broadcast.md`). Corrupt codewords
are dropped, so PL4 sees **lost packets, not flipped bits**. Consequences:

- PL4 carries no CRC and no magic; Data2G does sync and integrity.
- Gray-coded / bit-topology token layouts buy nothing on this path.
  Graceful degradation comes from parity and the decoder's infill, and
  from RADE where bit-level softness is wanted.
- Callsign/session identity stays in Data2G metadata (`FROM`), never in
  tokens (unchanged repo rule).

## PL4 packet (inside a Data2G `PHONELINK` broadcast frame)

Every packet, 4 bytes:

| Byte | Field |
|---|---|
| 0 | bits 7-6 version (1), bit 5 START, bit 4 END, bit 3 PARITY, bits 2-0 reserved (0) |
| 1 | utterance ID, mod 256 |
| 2 | packet index in utterance: data 0..k-1, parity k..k+m-1 |
| 3 | k = number of data packets in the utterance (1..255) |

Utterance descriptor, prepended to the payload of data packet 0 **and**
repeated in the last data packet (so one loss can't hide it), also
recoverable through parity: codec tag (2 B), m parity count (1 B), codec
frame count (2 B).

Compare: 13 B (v1) and ~16 B (Gemini draft) per packet. Open question:
whether k needs to be in every packet or only in the descriptor.

### Silence (DTX) instead of an erasure map

The sender can't know what the receiver lost, so it never sends an
erasure map. Instead each codec defines an explicit silence-run symbol:
missing packet index = RF loss; silence symbol = intentional quiet.
PAV2-F: unit index 63 is reserved as "silence run", the low 12 bits hold
the frame count; codebooks used with PAV2-F have at most 63 entries.

### Cross-packet parity

Data packets are padded to equal length; m parity packets are a
systematic Reed-Solomon erasure code over GF(256) across the k packets.
Any k of k+m received packets recover the utterance exactly. Fits
one-to-many broadcast (no ARQ needed). m is chosen per band/profile and
counted in airtime.

### Receiver

Buffer per utterance ID until END + timeout (HF: up to ~8 s after last
packet; VHF: short). After parity recovery, unrecovered spans go to the
decoder as `[GAP, n_frames]`. Never join frames across a gap. Any span the
decoder fills in is **marked as reconstructed** in output metadata and
the UI; a confident fill that invents a wrong callsign is worse than an
audible gap.

## Contenders

| ID | What | Role |
|---|---|---|
| A | v3 radio-word packets (oracle/ASR text) | reference ceiling for callsigns; not a gate |
| B | PAV2-F: packed 450/900 bps LPC units in PL4 | **baseline to beat** |
| C | FSQ tokens over vocoder features, infill decoder, FARGAN synthesis, in PL4 | the experiment |
| D | RADE (HF), RADE BBFM (VHF) on its own waveform | prior art to beat |

C details: finite scalar quantization (ordered levels per dimension) over
the same feature family RADE uses (cepstrum/LPC, pitch, voicing). Optional
training-only auxiliary loss from `preliminary_alignment` labels so a
coarse dimension tracks manner (plosive/fricative/nasal/vowel/silence).
Decoder: masked-span infill model -> features -> FARGAN. Training data
with random span masking and Data2G loss traces.

## Test harness

Two stages, so codec changes don't re-run the modem:

1. **Loss traces:** for each Data2G mode x RFSim profile x SNR x seed,
   send numbered packets through Data2G's real modem via RFSim's
   `data2g_bridge` (HF fading presets: `nvis-d`, `mpp`; VHF FM via
   Data2G `FmChannel` conditions: `static` as line-of-sight,
   `mobile-urban`) and record which arrived. Store as JSON
   with RFSim/Data2G commit SHAs, profile, SNR, seed, mode, payload size,
   airtime.
2. **Replay:** apply traces to each contender's PL4 packets, recover,
   decode, render audio. RADE (D) instead runs end-to-end through RFSim at
   matched SNR, since it has its own waveform. Compare at equal SNR and
   report airtime and latency for every point.

The toy DBPSK in `rfsim_bridge.py` is not used for this experiment.
RFSim and Data2G stay read-only.

### As implemented (step 2, HF)

- `phonelink/loss_trace.py` calls Data2G directly (`modem.modulate`,
  `hfchannel.apply_channel`, `modem.receive` + `decode_received`) rather
  than going through RFSim's `data2g_bridge`, which only wraps Data2G's
  channel. Unit of loss = Data2G **codeword**; a trace records burst
  acquisition and per-codeword CRC (checked against the sent payload).
  Codeword 0 is a control stand-in, sent but not required.
- Replay packs PL4 packets with Data2G's own `kisslink.pack_frames` and
  recovers with `unpack_frames`, so packet loss follows the real
  broadcast framing (a failed codeword loses every frame it touches).
- **MTU = codeword payload − 3** (`loss_trace.best_mtu`): one PL4 packet
  per codeword, so one codeword loss = one packet loss and RS parity maps
  onto codeword erasures. qpsk-r1/2: 116 B payload, MTU 113.
- **SNR convention:** Data2G's hfchannel, average TX power vs noise in
  **2500 Hz**. RADE quotes 3000 Hz; Data2G SNR = RADE SNR + 0.8 dB for the
  same signal and noise density. Convert before comparing thresholds.
- Simplifications, stored in every trace: plain decode (no group CRC
  masks, DUP control or arq.phy DD rescue, so slightly pessimistic); one
  fading realization per burst (one burst per utterance); CFO uniform
  ±50 Hz and 20 ppm sample clock, as Data2G's bulk study.
- Sweep: `scripts/pl4_loss_sweep.py` (cache in `demo/pl4/traces/`,
  report JSON in `demo/pl4/`). Tests need Data2G on the path:
  `PYTHONPATH=.:/storage5/dev/rfsim:/storage5/dev/Data2G pytest -q`
  (`tests/test_loss_trace.py` skips without it).
- Not yet: VHF/FM (Data2G `DATA2G_PROFILE=fm` + `fmchannel`), slow fading
  continuous across several bursts, real control-codeword masks.

### First results: B (PAV2-F, 40 ms) on qpsk-r1/2 (2026-12-18)

8 LJSpeech clips (50 s speech) x 8 seeds = 64 utterances per cell; phonelink
d08109a, Data2G 65ef62d0; raw JSON `demo/pl4/sweep-qpsk-r1_2-hop2.json`.
SNR in Data2G's 2500 Hz convention. "Complete" = every frame delivered.
Transport loss only: this says nothing about audio quality.

| Channel | SNR for >= 95% utterances complete (no parity) | Notes |
|---|---|---|
| AWGN | 0 dB (all lost at -2) | sharp cliff |
| mpp | ~4 dB (97%) | 2 dB: 69% complete, 18% speech lost |
| mps | ~6 dB (97%) | 4 dB: 86% |
| nvis-d | > 8 dB (84% at 8) | 7 ms echo exceeds the 4 ms guard interval |

Airtime: 1.11 s per second of speech without parity, 1.41 with 25% and
1.54 with 50%.

**Parity in the same burst barely helps** (mpp 2 dB: 69% -> 81%; nvis-d:
none) while costing 27-39% airtime. Data2G spreads every codeword over the
whole burst, so a fade takes codewords out together: losses within one
burst are close to all-or-nothing. Time diversity has to come from
*separate* bursts (parity or repeats sent later), or from a lower code
rate inside the burst. Both are the next sweep.

Very rough comparison with RADE V2 (README: 30% WER threshold -2 dB on
MPP, 3000 Hz, i.e. about -1.2 dB in Data2G's convention): B needs about
+4 dB on mpp just to deliver its bits, several dB worse, at a mode with
wider bandwidth (~1200 vs ~820 Hz). Metrics differ (transport completeness
vs WER), so this only says B on qpsk-r1/2 is not competitive on reach;
it is not a measured head-to-head. Step 4 runs RADE on the same channel.

### Delay for reach: code rate and second bursts (2026-12-18)

`scripts/pl4_loss_sweep.py --schemes inburst:0 split:0.5 split:1 repeat`,
four modes, 6 clips x 6 seeds = 36 utterances per cell, SNR -4..6 dB in
2 dB steps; summary by `scripts/pl4_summarize.py demo/pl4/sweep2-*.json`.
SNR where >= 90% of utterances arrive complete (Data2G 2500 Hz convention),
and airtime per second of speech:

| Mode (payload rate) | Scheme | mpp | mps | nvis-d | air |
|---|---|---|---|---|---|
| qpsk-r1/2 (806 bps) | one burst | 4 | 4 | > 6 | 1.12 |
| qpsk-r1/2 | + repeat burst | 4 | 4 | > 6 | 2.24 |
| qpsk-r1/3 (528 bps) | one burst | 2 | 4 | 4 | 1.42 |
| qpsk-r1/3 | + repeat burst | 0 | 0 | 2 | 2.85 |
| qpsk-r1/5 (319 bps) | one burst | -2 | -2 | 0 | 2.33 |
| qpsk-r1/5 | + repeat burst | <= -4 | -2 | -2 | 4.67 |
| n10-qpsk-r1/2 (333 bps, ~500 Hz) | one burst | 0 | 2 | > 6 | 2.21 |
| n10-qpsk-r1/2 | + repeat burst | 0 | 0 | 2 | 4.42 |

Findings:

- **Code rate is the main lever.** qpsk-r1/5 vs r1/2: about 6 dB on mpp
  for about 2.1x the airtime.
- **A second burst adds about 2 dB more** at double the airtime, when its
  fading is independent of the first.
- **split:1 (RS parity burst) == repeat; split:0.5 ~= nothing.** Bursts
  are near all-or-nothing, so parity only helps when it can stand in for a
  whole lost burst. Plain repetition is as good and simpler; RS parity may
  still matter with many short bursts or a continuous channel.
- Fixed cost per burst is ~0.8 s; each codeword is 1.15 s (1.44 s n10).
- In RADE's 3000 Hz convention (subtract 0.8 dB), B on qpsk-r1/5 reaches
  its delivery threshold on mpp near -2.8 dB at 2.3x real-time airtime,
  and below -4.8 dB at 4.7x with a repeat burst. RADE V2's published MPP
  threshold is -2 dB for 30% WER in real time at ~820 Hz. So in *transport*
  terms, trading delay for reach can match or pass RADE on mpp; whether the
  speech is intelligible there depends on the codec (B is a robotic LPC
  baseline), which is what C and the listening tests must show.

Caveats: 36 utterances per cell (one utterance = 2.8%), 2 dB steps;
second bursts use an independent fading draw (optimistic on slow mps
unless bursts are spaced several seconds apart; gap not counted in
airtime); plain decode (pessimistic); wide modes use ~1200 Hz.

## Audio and evaluation

- Speech: LJSpeech (already supported by `scripts/prepare_open_speech.py`)
  plus a multi-speaker VCTK split (`scripts/prepare_vctk_eval.py`) so the
  test speakers are unseen; optional private workbench clips, local only.
- Pre-codec stage: clean, and `rfsim.k6_mic.k6_gp0_pcm` + 300-2700 Hz.
- Ham phrase set: callsigns, RST reports, digits, Q-codes, short QSO lines.
- Callsign/digit items: listener **types what they heard**; score exact
  match. Other items: blind A/B with a reference anchor, randomized order.
- STOI, frame-edge jump, clipping, optional local ASR WER/CER: screening
  only.

## Gates

- C advances past B only if it wins on degraded callsign exact-match and
  intelligibility at equal or lower airtime.
- C is worth continuing past D only if it holds intelligibility at an
  SNR/profile where RADE has failed, with latency stated, or delivers a
  store-and-forward/relay use case RADE can't.

### Measured head-to-head: RADE V2 vs B, same HF channel (2026-12-19)

`scripts/rade_vs_pav2f.py` (phonelink 39c2ba3, Data2G 65ef62d0, RADE
drowe67/radae d0ab895, V2 model 250725 + 250725a_ml_sync). Same 8 LJSpeech
clips (23-31 words), same Data2G hfchannel presets, SNR convention (2500 Hz),
clock offset and seeds for both. RADE CFO +-25 Hz (its own test range; it
acquires within +-50 Hz), 1 s silence lead for acquisition counted as
airtime. B = PAV2-F 40 ms on qpsk-r1/5, one burst. Scoring: local
faster-whisper base.en, WER vs LJSpeech text, best of VAD / no-VAD
transcripts, max 128 tokens per window. RADE: 3 seeds (24 per cell); B
over the channel: seed 0 (8 per cell) since it sits at its codec floor.

Floors: source 6%, RADE on a clean channel 6%, **B codec alone 78%**.
Airtime per second of speech: RADE 1.10, B 2.07.

| Mean WER | -6 | -4 | -2 | 0 | 2 | 4 | 6 dB |
|---|---|---|---|---|---|---|---|
| RADE AWGN | 76% | 39% | 16% | 11% | 10% | 8% | 7% |
| RADE mpp | 91% | 75% | 48% | 30% | 23% | 15% | 12% |
| RADE mps | 84% | 71% | 48% | 31% | 18% | 12% | 10% |
| RADE nvis-d | 97% | 95% | 93% | 92% | 84% | 83% | 78% |
| B r1/5 mpp | 98% | 77% | 77% | 77% | 78% | 77% | 78% |
| B r1/5 nvis-d | 100% | 97% | 78% | 80% | 78% | 78% | 77% |

- The harness reproduces RADE's published V2 thresholds within about a dB:
  30% WER near -4 dB AWGN / 0 dB mpp here, i.e. -4.8 / -0.8 dB in RADE's
  3000 Hz convention vs published -5 / -2 dB (different ASR).
- RADE fails on nvis-d at every tested SNR (7 ms echo > its 4 ms cyclic
  prefix); B's transport on qpsk-r1/5 still delivers there at -2 dB.
- B holds its codec floor down to -4 dB on mpp/AWGN, i.e. its transport is
  fine where RADE is already at 48-75% WER, but the PAV2 codec itself is
  unintelligible to ASR (78% clean). **The codec is the blocker, not the
  link.**
- Conclusion for C: needs RADE-class speech quality at <= ~300-500 bps
  (qpsk-r1/5 or r1/3). Route: quantize the same features RADE uses (FARGAN
  features from `lpcnet_demo -features`) and synthesize with FARGAN.

Listening samples (one clip, mpp, -4..6 dB, both systems):
`demo/rade/compare/listen/` on tyler-ldesktop.

## Voice packs and watermarking (future)

Not part of the A/B experiment; depends on C working first. PC receivers
only; the K6 always uses the default voice.

- **Idea:** low-rate tokens carry what was said and how (sounds, timing,
  pitch, energy) but little of who. A receiver-side vocoder conditioned on
  the sender's voice restores it. Unknown sender, missing pack, or a pack
  built for another token version -> default voice.
- **Two forms:** a speaker embedding for one shared vocoder (tiny, no
  per-voice training, weaker match) or a fine-tuned vocoder (closer match,
  larger, retrained when the token format changes).
- **Distribution:** the operator hosts a pack + manifest at a fixed URL
  (own site, linked from QRZ). Manifest: callsign, compatible codec tags /
  token version, pack version, SHA256 of the pack file, optional
  signature. Receiver caches by callsign, checks the hash, falls back on
  any mismatch. Lookup key is the Data2G `FROM` callsign, never tokens.
- **Labeling:** output metadata and UI say when audio is rendered with a
  published voice pack. Callsigns are unauthenticated on air; the operator
  community accepts that, the UI just stays honest about what was rendered.
- **Publishing is the operator's choice:** a published pack is a usable
  voice model of that person. The manifest can state intended use.
- **Watermarking:** every voice-pack render gets an inaudible watermark
  whose payload is a 16-bit ID derived from the pack hash; default-voice
  renders get a generic "phonelink synthetic" ID. Candidate: AudioSeal
  (Meta, MIT incl. weights, 16-bit message, localized detection).
  Post-decode watermarking is removable by anyone running the open
  decoder; it labels honest use and lets an operator show a clip came from
  their pack. Stronger option: fine-tune the pack's vocoder with a
  watermark-detector loss so its own output carries the mark.
- **Open test:** AudioSeal targets 16 kHz and higher; measure detection on
  phonelink's 8 kHz narrowband output and after re-transmission over
  FM/SSB in RFSim.

## Steps

1. PL4 pack/unpack + RS erasure parity + PAV2-F, with tests (no RF).
2. Data2G loss-trace generator and replay harness.
3. B and A through the harness; first numbers.
4. RADE built locally (`build/radae`, gitignored) and run through RFSim at
   the same SNR points.
5. C: FSQ tokenizer + infill decoder + FARGAN, trained locally (ROCm).
