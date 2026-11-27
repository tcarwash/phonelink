# Preliminary word/phoneme alignment of existing Phonelink recordings

**2026-11-27. Offline, provisional, not human-reviewed or acoustically forced phoneme alignment.**

## Purpose

Reuse the private voice-workbench WAVs to create reviewable candidate phoneme
sequences with approximate timestamps and measured acoustic features. This is
a prerequisite for evaluating direct microphone-to-phoneme encoding,
**not an implementation of that encoder**.

The installed local faster-whisper base.en model provides provisional **word**
hypotheses, timestamps and word-token probabilities. Sotto-TTS's existing
lexicon/LTS supplies a candidate pronunciation per word. Sotto-TTS's existing
phone duration priors distribute the word's duration over those phones.

**Phone timestamps are duration-prior interpolation inside ASR word anchors.**
They have **no verified boundary confidence**, no CTC phone-level posterior and
no forced alignment from the waveform. Every such interval has
timing_verified=false and the clip reports phoneme_boundary_confidence=null.

The original PCM is separately analyzed for RMS energy (dBFS) and a rough
autocorrelation-based F0 estimate every 20 ms. These are real acoustic
measurements, but they do not validate pronunciation or phone timing. F0 octave
errors and voicing mistakes remain possible.

The script flags questionable words for review: Whisper posterior below 0.60,
digit/callsign-like patterns, missing pronunciations, or low energy across
an apparently spoken word. Flags are *review suggestions*, not proven errors.

## Reproduction

Requirements: local existing recording session under datasets/tts; preinstalled
.voice-venv with a **locally cached** faster-whisper base.en model (runs with
local_files_only=True, no downloads); .venv with NumPy, SciPy and SoundFile;
and an external read-only Sotto checkout in build/sotto-upstream.

Preview 8 diverse recordings (includes both original validation clips):

~~~sh
cd /storage5/dev/phonelink
.venv/bin/python scripts/preliminary_align.py --max-clips 8 \
    --out datasets/alignments/8-clip-preliminary
~~~

Run the whole existing collection:

~~~sh
.venv/bin/python scripts/preliminary_align.py --max-clips 0 \
    --out datasets/alignments/all-preliminary
~~~

To regenerate phoneme timing/acoustics without repeating Whisper, use
--reuse-asr with the same output directory and exact same clip IDs.

## Initial run: existing 75-clip session

The complete offline batch succeeded without ASR-stage failures.

| Measure | Result |
|---|---:|
| Original source recordings | 23 |
| Prepared clips analyzed | 75 (73 train, 2 validation) |
| Total original clip audio | 362.32 seconds (6:02) |
| Whisper timestamped word candidates | 894 |
| Lexical phoneme/pause intervals | 3,332 |
| Word candidates in review queue | 209 |
| Word candidates with ASR probability below 0.60 or unavailable | 88 |
| Word intervals flagged for unusually weak acoustic support | 83 |
| Human-verified source transcripts | 0 |

The last two flag categories can overlap with each other and with ambiguous
radio terms, so they do not sum to the 209 review-queue entries. The queue
counts candidates for human review, **not** confirmed transcription errors.
Source-level train/validation separation was retained.

During inspection, Whisper placed the beginning of one word over near-silence
and substituted a different word for the end of a short phrase. Its acoustic
timing is consequently a useful starting *anchor*, not something to accept
as verified alignment. A repeated-syllable validation sample was also
poorly transcribed and belongs near the front of the review queue.

## Generated files (all private and gitignored)

~~~text
datasets/alignments/all-preliminary/
  asr_input.jsonl              # WAV references, no raw audio
  asr_word_candidates.jsonl    # unverified timestamped Whisper words
  <clip-uuid>.json             # phones, timestamps, acoustic features
  clip_summary.csv             # clip counts and quality indicators
  review_queue.csv             # flagged words, times and probabilities
  index.json                   # totals, provenance and caveats
~~~

Each clip JSON retains the original draft transcript and new ASR word
candidate; neither is promoted to human-verified. Each phone contains its
symbol, stress, approximate start/end, originating word index, an explicit
method/source marker and original-PCM acoustic measurements. Every result
retains original source-recording ID and train/validation assignment.

The original WAVs, 24 kHz clip WAVs, and TTS review.json manifest are read-only,
with no changes to review state, training or model splits. Nothing is uploaded.
All generated outputs remain ignored by Git.

## Limitations and next work

This helps identify likely wrong tokens, suspicious word timestamps, speaking
rate variation and pitch/energy patterns; it helps choose clips for acoustic
forced alignment. It is **not direct audio-to-phoneme recognition**. Both the
transcript and phoneme labels may be wrong before the codec. For instance,
Sotto can misinterpret AG-7SU versus AG7SU, and Whisper may place words in
silence. These must be manually verified.

Before using this data as training truth, verify transcripts and use a true
acoustic phone-level aligner or manual correction. Two original validation
clips come from distinct recordings but remain too few for reliable model
assessment; preserve recording-level source separation in future splits.
