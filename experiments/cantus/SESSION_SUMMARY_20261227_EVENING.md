# Cantus & Phonelink Session Summary — 2026-12-27 (Evening)

## 1. Cantus Verdict (Paired Blind Tests)
- **`landmark-ab-v6`** (`demo/cantus/sets/landmark-ab-v6/results/20261228T023655Z-143416.json`, 64 paired trials, equal peak power):
  - `ssb_level`: **47/82 (57%)** overall, 4/16 exact (`clean` 95%, `awgn:5` 77%, `qrm1:0` 43%, `awgn:0` 11%)
  - `f12_mux`: 14/82 (17%), 0/16 exact
  - `f12_eq`: 13/82 (16%), 0/16 exact
  - `phon16_30_70`: 10/82 (12%), 0/16 exact
- **Test 1 — Source-track offline sweep** (`experiments/cantus/source_track_sweep.py`, `demo/cantus/source-track-sweep-v1/summary.json`):
  - `bands3_tone` (3 fixed carriers: 600/1300/2150 Hz, zero formant tracking) crushed `f12_eq` and `peaks2`, nearly matching `ssb_level` at equal average power (and matching its 14.3 dB PAPR).
- **`bands3-v1`** (`demo/cantus/sets/bands3-v1/results/20261228T024842Z-580074.json`, 32 paired trials):
  - `ssb_hard` (8.79 dB PAPR): **27/43 (63%)** overall (`clean` 100%, `awgn:5` 82%, `qrm1:0` 80%, `awgn:0` 0%)
  - `ssb_level` (12.85 dB PAPR): **23/43 (53%)**
  - `bands3_tone_level` (7.88 dB PAPR): **17/43 (40%)**, **`qrm1:0` 90%** (beat both SSB arms!), `clean` 80%, `awgn:5` 0%, `awgn:0` 0%
  - `bands3_tone` (13.40 dB PAPR): 13/43 (30%)
- **Conclusion:** Raw 2-tone F1/F2 is **disproven** as a human-copy replacement for compressed SSB. Below `0 dB` AWGN, *every* direct human-copy analog/semi-analog waveform hit the floor (`0–11%`). Keep `f12_poly64`/`f12_phon16` only if a tiny, 0 dB-proof in-band telemetry/cue burst is ever needed, and `bands3_tone_level` if a QRM-resistant fixed-carrier fallback is ever wanted.

## 2. Phonelink `n10-qpsk-r1/3` + `ccodec-225` (`r3-225`) Listening Results
- **`n10-ccodec-v1`** (`demo/cantus/sets/n10-ccodec-v1/results/20261228T025710Z-e69fe7.json`, 18 blind clips from `demo/harness/r3-n10-r13`):
  - `source clean`: 5/5, 5/5
  - `ccodec-225 clean`: 5/5, 5/5
  - `ccodec-225 awgn:0`: **5/5, 5/5**
  - `ccodec-225 awgn:-4`: **5/5, 5/5**
  - `ccodec-225 awgn:-8`: 2/5, 2/5
  - `ccodec-225 mps:-4`: 5/5 (`LJ001-0015`)
- **`n10-ccodec-calls-v1`** (`demo/cantus/sets/n10-ccodec-calls-v1/results/20261228T030427Z-37dea0.json`, 24 paired KittenTTS callsigns):
  - `clean` / `awgn:-4` (0% loss): **6/6 exact (100%)**, 27/27 char, 1.0 play
  - `awgn:-8` (25% latent erasure): **6/6 exact (100%)**, 27/27 char, 1.0 play
  - `mpp:-4` (35% latent erasure): **4/6 exact (67%)**, 22/27 char (81%), 1.5 plays
- **`n10-interleave-v1` + `v2`** (breaking-point curve, 48 paired callsign trials, zero retraining / zero extra bits):
  - `contig_33pct`: 1/6 exact (17%), 19/30 char (63%)
  - **`interleave_33pct`**: **6/6 exact (100%)**, 30/30 char (100%), 1.0 play
  - `contig_50pct`: 0/6 exact (0%), 12/30 char (40%)
  - **`interleave_50pct`**: **3/6 exact (50%)**, 25–27/30 char (83–90%), 0/6 cant_copy
  - **`interleave_67pct`**: **2/6 exact (33%)**, 24/30 char (80%), 0/6 cant_copy, 1.5 plays
  - `interleave_75pct`: 0/6 exact, 3/30 char (10%), 3/6 cant_copy
  - `interleave_83pct`: 1/6 exact, 5/30 char (17%), 5/6 cant_copy
- **`ccodec-calls-diversity-v1`** (`demo/cantus/sets/ccodec-calls-diversity-v1/results/20261228T040454Z-2f4caa.json`, 24 paired callsign trials):
  - `contig_3of6`: 0/6 exact (0%), 17/32 char (53%), 1/6 cant_copy
  - **`evenodd_Afade`** (~1.08x airtime, Burst A 100% gone): **2/6 exact (33%)**, **27/32 char (84%)**, 0/6 cant_copy, 1.3 plays
  - **`il_3of6`** (1.00x airtime): **3/6 exact (50%)**, **28/32 char (88%)**, 0/6 cant_copy, 1.5 plays
  - **`repeat_2burst`** (2.00x airtime): **6/6 exact (100%)**, **32/32 char (100%)**, 0/6 cant_copy, 1.2 plays

## 3. Bug Caught & Fixed
- **`phonelink/loss_trace.py:191`**: fixed uncommitted regression where `deliver()` returned `list(frames)` (`(frame, cmd)` tuples) instead of `[frame for frame, _cmd in frames]` (`bytes`), which had caused `pl4.reassemble()` to silently reject 12/12 packets. Verified with `demo/harness/r3-n10-r13-il` (46s, real airtime ratio **`1.797x`** on `n10-qpsk-r1/3`).
- **`experiments/cantus/workbench.py`**: added `/api/sets`, `/sets/<name>/` (with route-scoped CSP for inline scripts + `data:` audio), and `POST /api/sets/save` (1 MB cap for auto-saving completed test sets).

## 4. Next Steps
1. **Prototype the soft-demapped / no-CRC FSQ path** (separate Phonelink-only PHY experiment, leaving upstream Data2G unchanged) to turn the CRC cliff into a true analog-like fade.
2. **Keep using paired callsign tests** (via `build_test_set.py` / `build_ccodec_calls_set.py`) as the primary objective human-copy metric.
3. **Chunked pseudo-live `ccodec`** (1–2 s stride-interleaved chunks with causal encoder + small-lookahead decoder) when ready for push-to-talk latency.
