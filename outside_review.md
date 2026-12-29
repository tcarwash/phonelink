# Outside Review: Phonelink Codec State & Next Paths

Date: 2026-12-24
Branch reviewed: `exp/pl4` (HEAD `c56602a` + untracked `phonelink/ccodec/`, `scripts/codec_harness.py`, `docs/roadmap-parametric-codec.md`, etc.)

---

## Where the codec stands right now

* **Current best model (`r2-450`)**: 2.16M-param Conv+BiGRU encoder $\to$ 25 Hz (`stride=4`, 40 ms) FSQ (`8^6`, 18 bits/frame = 450 bps) $\to$ BiGRU infill decoder $\to$ FARGAN (`phonelink/ccodec/model.py`).
  * Clean WER **0.25** (`demo/harness/r2full/report.json`), tracking Codec2-700C (**0.19**) at **33% less airtime** (`2.07x` vs `3.09x` on `qpsk-r1/5`) and crushing PAV2-F (**0.88**). Beats RADE V2 on `nvis-d` (`0.40` vs `0.93` at -2 dB) because Data2G survives the 7 ms echo where RADE's 4 ms cyclic prefix breaks.
  * `r3-225` (`8^3`, 225 bps) hits **0.38** clean WER at **`1.23x`** airtime on `qpsk-r1/5` (`demo/harness/r3full/report.json`), beating `r1-full` (300 bps, `0.45` WER).
  * Faster modes on `r2-450` (`demo/harness/r2live-r12/report.json`, `demo/harness/r2live-r13/report.json`): `qpsk-r1/2` is airtime-live (`0.93x`, floor +2 dB mpp / +4 dB mps); `qpsk-r1/3` is `1.29x` (floor 0 dB).
  * Talkspurt DTX (`demo/harness/dtx2/report.json`) works cleanly without retraining, saving ~3% on dense read speech.
* **Three bottlenecks hiding in the current setup:**
  1. **Contiguous packing is fighting the infill decoder.** Training (`random_erasures` in `phonelink/ccodec/model.py`) only trains on spans of **1–8 latents (40–320 ms)**, and `scripts/ccodec_eval.py` *assumed* interleaved packets. However, `phonelink/pl4.py` packs frames **contiguously**, so losing one `qpsk-r1/5` codeword creates a **640–800 ms hole**, and losing one `qpsk-r1/3` or `r1/2` codeword wipes out **1.1–1.9 seconds**. Meanwhile, the actual harness traces show **partial codeword survival is very common right at the SNR knee** (e.g., `r2live-r13` at `mpp -2 dB`: **6/6** bursts had partial survival with 11–89% CW loss; `r2full` at `mpp -6 dB`: 4/6 partial; `mps -4 dB`: 3/6 partial).
  2. **Descriptor fragility.** Only packets `0` and `k-1` carry the 6-byte `Descriptor` (`phonelink/pl4.py`). At `mpp -6 dB` and `nvis-d -4 dB`, 4–5 of 6 bursts lost *both* descriptor copies even when other packets arrived.
  3. **Consonant smearing and evaluation noise.** Diagnostic ASR transcripts show consonant smearing (`"printed"` $\to$ `"gurgid"`, `"Middle Ages"` $\to$ `"individual ages"` in `demo/harness/r2full/scored.json`), and `n=2` clips + CPU `int8` Whisper nondeterminism is adding large jitter (e.g., clean `source` hit 0.435 in `r2full` from a Whisper truncation fluke on `LJ001-0014`, and clean `r2-450` drifted 0.25 $\to$ 0.29 $\to$ 0.35 across runs).

---

## 1. Paths to More Graceful Degradation

### A. Immediate zero-retraining win: Stride-interleaved PL4 framing

Benchmarked on `r2-450` over 24 held-out `test-clean` utterances (8–11 s, `n_pk=10` packets) comparing current contiguous packing vs. stride interleaving (`frame t -> packet t % k`), with **zero retraining and zero extra bits**:

| Packet loss | Contiguous PL4 (current) | Interleaved PL4 (`t % k`) | Distortion drop |
|---:|---:|---:|---:|
| 0% | 0.1790 | 0.1790 | — |
| 10% | 0.3464 | **0.2035** | **-41%** |
| 20% | 0.5051 | **0.2357** | **-53%** |
| 30% | 0.8032 | **0.2781** | **-65%** |
| **50%** | **1.4034** | **0.3893** | **-72%** |

At **30% packet loss**, interleaved `r2-450` has nearly the same distortion (`0.278`) as `r1-full`'s **clean** validation loss (`0.260`). At **50% loss**, it is still near `r3-225` clean (`0.314`).

* **Pair with a self-describing 2-byte packet config/total-frames hint** (or place the descriptor in packets `0`, `k//2`, `k-1`) so losing packets `0` and `k-1` never orphans the rest of the burst.

### B. Sub-frame Dimension Spreading (Multiple Description FSQ)

Unlike VQ-VAE, FSQ outputs **independent scalar coordinates** `[d0, d1, d2, d3, d4, d5]`. All 6 dimensions of frame `t` do not need to live in the same packet:

* Spread dimensions of frame `t` across 3 different packets: e.g., `(d0, d1)` in packet `t % k`, `(d2, d3)` in `(t + k//3) % k`, `(d4, d5)` in `(t + 2k//3) % k`.
* Change the decoder erasure mask in `phonelink/ccodec/model.py` from frame-level `(B, L)` to **per-dimension `(B, L, D)`**.
* **Payoff:** Even at **50–67% codeword loss**, almost every 40 ms frame still has 2–4 of its 6 FSQ coordinates intact. Instead of guessing missing phonemes from neighbors, the decoder simply loses fine spectral detail—turning hard-CRC digital packets into an analog-feeling degradation curve.

### C. Nested ("Matryoshka") FSQ + Unequal Error Protection (and unifying `sing.py`)

`r3-225` (`8^3`) already shows 3 dims are intelligible (`0.38` WER).

* Train with **stochastic suffix dropout** on the FSQ dims (e.g., always keep `d0..d1`, randomly drop `d2..d5` or `d3..d5`) so prefixes are valid standalone codecs: e.g., **Base = 150–225 bps**, **Full = 450 bps**.
* Apply RS parity (`phonelink/rs_erasure.py`) **only to the Base packets** (cheap—half the payload), or send Base on a slower/narrower mode and Detail on a faster mode. Strong receivers get full 450 bps quality; weak receivers get the RS-protected Base stream instead of a cliff.
* The prosody side-project (`phonelink/sing.py`) can fold directly in as **Layer 0**: explicitly supervise dims `0..1` to carry pitch/voicing/energy/broad manner, giving an ultra-protected ~60–100 bps contour floor that anchors reconstruction (or falls back to an honest prosody render) when 80% of packets vanish.

### D. Calibrated erasure training + uncertainty head

* Train on a **mix** of erasure geometries: isolated 1-frame gaps (interleaved loss), per-dim erasures (MDC-FSQ), and occasional long 25–40 frame outages (so the model naturally decays into quiet breath instead of needing the hard `mute_gap_latents` cut in `scripts/codec_harness.py`).
* Add a tiny heteroscedastic variance head (`sigma_t`) on the decoder output so the receiver can accurately mark **uncertain reconstructed spans** in the UI/metadata (especially for callsigns/digits).

---

## 2. Paths to Readability at Lower SNR (pushing from -4 dB toward -8 / -10 dB)

### A. Even/Odd Multi-Burst Splitting (time diversity with zero extra payload bits)

`scripts/pl4_loss_sweep.py` found that in-burst parity barely helps when a whole burst fades out, while a repeat burst adds +2 dB at **2x airtime**.

* Instead of repeating the same burst, **split the interleaved utterance across 2 shorter bursts** (spaced by 1–2 s or back-to-back on `mpp`): Burst 1 carries **even** frames (`0, 2, 4, ...`), Burst 2 carries **odd** frames (`1, 3, 5, ...`).
* **Cost:** Only one extra ~0.82 s preamble (**~8% airtime** on a 10 s utterance, not 100%).
* **Payoff:** If both arrive, you get full 25 Hz speech. If a deep fade wipes out an *entire* burst, you still hold 50% of the frames **evenly spaced every 80 ms** across the whole utterance—which measured at `0.389` distortion on `r2-450` instead of a 100% blackout (WER `1.00`). On slow fading (`mps`), where single-burst acquisition or deep fades cause `cwe=1.0` outliers in `r2full`, this directly fills the fading tail.

### B. Unlock Data2G's 500 Hz Narrowband & Polar Modes by Crossing 150–225 bps

Data2G's SNR is referenced to **2500 Hz**, so narrower modes concentrate power and decode much deeper into noise (per `/storage5/dev/Data2G/docs/bulk.md`, using Data2G read-only):

* `qpsk-r1/5` (1200 Hz, 319 bps): ~-4 dB mpp single-send (-6.4 dB w/ copy)
* `n10-qpsk-r1/3` (500 Hz, **222 bps**): **-7.3 dB mpp / -8.2 dB mps**
* `n10-qpsk-r1/5` (500 Hz, **128 bps**): **-9.7 dB mpp / -11.0 dB mps**
* `polar-k192-f8` (1200 Hz, **153 bps**) / `n4-qpsk-r1/3` (200 Hz, **88 bps**)

Every 2x reduction in codec bitrate at constant intelligibility buys **+3 to +6 dB of HF link margin** simply by letting you drop down to `n10-qpsk-r1/3` or `n10-qpsk-r1/5`—putting Phonelink **5–8 dB below RADE V2's MPP threshold**.

### C. Stop Wasting 30–40% of Token Bits on Static Speaker Identity

Right now, `r2-450` reconstructs raw FARGAN features for all 251 LibriSpeech speakers. That forces the 25 Hz FSQ stream to continuously spend bits encoding **who is speaking** (static vocal-tract spectral tilt and baseline pitch)—even though `AGENTS.md` states identity stays **out-of-band** (Data2G `FROM` + optional PC voice pack), never in tokens.

* **Speaker-Conditioned Decoder (training-only speaker vector):**
  * Feed the decoder a per-utterance static summary (e.g., mean 18-dim cepstrum + mean log-pitch, or speaker embedding during LibriSpeech training), while keeping it **out of the FSQ stream**.
  * At inference, feed the decoder either a **neutral default voice vector**, a **1-time 8–12 byte utterance-header vector** (~8 bps amortized), or the **out-of-band voice pack**.
  * Because the decoder no longer needs the 25 Hz tokens to describe static timbre, **100% of the bottleneck goes to phonetic content and prosody**. This is the cleanest way to get `r2-450`-class readability down at **~200–250 bps** (or push 450 bps far closer to RADE's 0.06 WER).

### D. Intelligibility-Focused Training Loss + Transformer/Conformer Infiller

* **Spectral-flux ($\Delta$ + $\Delta^2$) loss:** Add first- and second-order temporal difference losses on the 18 cepstra alongside RADE's `distortion_loss`. Directly targets the consonant-onset smearing (`printed -> gurgid`) seen in `r2full/scored.json`.
* **Training-only phonetic distillation:** Keep the exact same small FSQ codec + FARGAN vocoder at inference, but add an auxiliary loss during training against a frozen local speech encoder (or verified phoneme/manner targets from `preliminary_alignment` once verified) so FSQ boundaries align with **phonetic contrast** rather than acoustic MSE.
* **Architecture & training budget:** `r2-450/log.json` was *still improving* at step 20k (`0.266 -> 0.218 -> 0.205`) with a small `hidden=192`, `tanh` BiGRU. Moving to GELU/SiLU + ConvNeXt/Conformer or a small RoPE Transformer (4–6 layers, `d=256`, ~4–6M params) over the 12.5–25 Hz sequence is substantially better at masked-span infilling while staying trivial on a PC CPU.

### E. Separate Experimental PHY Track (beyond hard-CRC Data2G packets)

* Upstream Data2G drops an entire 46-byte codeword if 1 bit fails CRC, creating a hard erasure cliff. In a *separate* Phonelink-only PHY experiment (leaving Data2G untouched), feeding **soft LLRs / Gray-coded expected FSQ coordinates** directly from a soft-demapper into the neural decoder gives discrete-latent JSCC without the analog Part 97 mixed-mode constraint noted in `/storage5/dev/Data2G/docs/analog-slots.md`.

---

## 3. Paths to Closer-to-Real-Time Speech on Slower / Narrower Modems

There are two separate walls here: **airtime ratio** (`codec_bps / modem_bps <= 1.0`) and **turn-taking latency** (currently whole-utterance bidirectional buffering + burst duration).

### A. Drop the Frame Rate to 12.5 Hz (`stride=8`, 80 ms) or 16.7 Hz (`stride=6`, 60 ms)

Human phonemes run ~8–15 Hz. Right now `r3-225` squeezes 25 Hz frames into only 9 bits (`8^3 = 512` states).

* Flip the tradeoff: **`stride=8` (12.5 Hz) × `8^6` (18 bits) = 225 bps**, or **`stride=6` (16.7 Hz) × `8^5` (15 bits) = 250 bps**.
* Each token gets 32K–262K states (plenty to encode a clean 60–80 ms phonetic trajectory + pitch contour), matching the 12.5 Hz sweet spot used by Mimi / WavTokenizer / FocalCodec.
* **Live airtime math:** A **200–225 bps** codec fits at **<1.0x airtime** on:
  * **500 Hz `n10-qpsk-r1/2` (333 bps)** — live airtime in 500 Hz bandwidth.
  * **1200 Hz `qpsk-r1/5` (319 bps)** — live airtime down to **-2 / -4 dB mpp**.
  * **500 Hz `n10-qpsk-r1/3` (222 bps)** — ~1.1–1.2x airtime down to **-7 dB mpp**.

### B. Entropy Coding & Variable Frame Rate (VFR) Tokenization

Measured entropy of the trained checkpoints on 100 `test-clean` utterances (~22.5k latents):

| Model | Nominal | Marginal $\sum H(d_j)$ | 1st-order $\sum H(d_j \mid d_{j,t-1})$ | Naive `zlib` |
|---|---:|---:|---:|---:|
| `r2-450` | 450 bps (18.0 b/fr) | 425 bps (17.0 b/fr) | **365 bps (14.6 b/fr)** | 502 bps |
| `r1-full` | 300 bps (12.0 b/fr) | 280 bps (11.2 b/fr) | **247 bps (9.9 b/fr)** | 343 bps |
| `r3-225` | 225 bps (9.0 b/fr) | 213 bps (8.5 b/fr) | **187 bps (7.5 b/fr)** | 264 bps |

Key takeaways:

1. **Don't use `zlib`**—short bursts expand. Instead, a **packet-reset rANS / arithmetic coder** driven by either a tiny static transition table (`8x8` per dim) or a ~10K-param causal predictor immediately recovers ~19% (and likely 25–35% jointly across dims) with **zero quality loss**. Resetting the coder per packet preserves packet-loss independence.
2. **Variable Frame Rate (VFR) / Deduplication + Temporal Smoothness Penalty:** Add a light penalty during training encouraging consecutive frames during steady vowels/fricatives/pauses to map to the *same* FSQ code, then emit `(token, run_length)` (expanding on the existing DTX mechanism). Conversational QSO speech (much sparser than LJSpeech audiobooks) can drop another **30–45%** in average bitrate without hurting fast plosive transitions.

### C. Break the Whole-Utterance Latency Wall: Lookahead-Bounded Streaming + Micro-Bursts

* **Replace full-utterance BiGRUs with causal GRU/Conformer + fixed lookahead (160–320 ms):**
  * Interleaved 1-frame gaps only need ~2–4 frames of right context to infill cleanly; decoding second 1 does not need the end of a 10-second sentence.
  * A causal encoder/decoder with 2–4 latent frames of lookahead (80–320 ms) cuts algorithmic latency from **~10 s to <0.4 s** while preserving infill quality.
* **Streaming micro-chunks over Data2G's single-PTT queue:**
  * Data2G's broadcast queue already transmits back-to-back bursts under **one PTT** (`/storage5/dev/Data2G/docs/broadcast.md` §4), and each codeword is 1.15 s (`w`) or 1.44 s (`n10`).
  * Frame speech into **2–3 second independent interleaved blocks** (e.g., 2–3 codewords per block) and feed them as soon as each block fills while the operator is still talking. End-to-end delay drops from `utterance_len + air_len` (20–30 s) to **~3–5 s** on `qpsk-r1/3` or `n10-qpsk-r1/2`—close to real-time half-duplex push-to-talk.

---

## Suggested Experiment Order (highest signal-per-hour first)

1. **Fix harness variance first (~10 min):** Bump `--clips` from 2 to 8–12 (or run `scripts/ccodec_eval.py`'s 40-utt held-out LibriSpeech split) so Whisper noise doesn't mask real 5–10% WER gains.
2. **Zero-retraining transport test (~1–2 hrs):** Add **stride interleaving + multi-copy descriptor** (and optional **even/odd 2-burst split**) to PL4 / `scripts/codec_harness.py`, and re-run `r2-450` on `r2full` and `r2live-r13` traces. Expect immediate WER drops across `mpp -4/-6`, `mps -4`, `nvis-d -2/-4`, and `r1/3 mpp -2`.
3. **Next training run (`r4`, ~90 min on Navi 22):** Combine the three biggest codec-efficiency levers in one clean ablation:
   * **`stride=8` (12.5 Hz), `levels=(8,)*6` (225 bps)** — or `stride=6` (16.7 Hz), `levels=(8,)*5` (250 bps)
   * **Speaker-conditioned decoder** (utterance-mean cepstra+pitch fed to decoder during training, neutral/header at inference)
   * **Spectral-flux ($\Delta$) loss + per-dimension MDC erasure training** (supports both sub-frame dimension spreading and interleaved loss)
   * Test directly on **500 Hz `n10-qpsk-r1/2`** (live airtime) and **`n10-qpsk-r1/3`** (low-SNR reach) alongside `qpsk-r1/5`.
4. **Streaming latency prototype:** Swap the BiGRUs for a causal + 4-frame-lookahead architecture and measure the quality cost vs. bidirectional.
