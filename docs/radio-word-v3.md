# Explicit radio word units in the Phonelink symbolic speech codec (v3)

2026-11-27 — reproducible offline experiments, **not over-the-air or an
operational K6 vocoder**.

## Motivation

Phonelink v2 transported per-phoneme identifiers, durations, stress and sparse
receiver-relative pitch. A separate receiver could use Sotto-TTS to synthesize
from those values. Ordinary phrases were intelligible, but NATO-spelled
callsigns regressed compared with direct Sotto-TTS, which has high-quality
whole-word units for the NATO alphabet, digits and 'stroke'.

**V3 adds explicit, compact radio word IDs, while leaving v1 and v2 intact.**
A word unit is selected *only if the sender explicitly identifies it*.
The receiver never guesses that regular phonemes spell a callsign. The stream
contains no sender callsign, voice embedding or text. Radio/session identity
remains independent and is not authenticated by a spoken ID.

## v3 packet and event format

The header layout and CRC are v2-compatible in structure but use **version 3**
and an entirely different codebook tag, hashed over the frozen 42-phone list
and the ordered 37-word list. V1/V2 decoders reject v3 as an unknown version.

Every event is three bytes:

| Byte | Normal phoneme event | Explicit radio word event |
|---|---|---|
| 0, high 2 bits | 0..2 = stress | 3 = explicit word-kind |
| 0, low 6 bits | fixed phoneme ID 0..41 | fixed radio unit ID 0..36 |
| 1 | duration ticks, 10 ms each (1..255) | **0**, native whole-word duration; others reserved |
| 2 | F0 ratio to selected receiver voice (0 = unspecified) | 0 for recorded F0, or optional relative pitch shift |

The 37 units are the standard NATO A..Z words, zero..nine and 'stroke'.
The receiver has access to the upstream Sotto-TTS `words.stw` speech-unit
table. It synthesizes regular phonemes with Sotto's robot/diphone tables and
overlays whole-word units into the parameter track; *only the locally
synthesized* Sotto-1200 frames are given to the acoustic decoder.

All Sotto code/data are read from an independently installed upstream checkout
in `build/sotto-upstream/`. The Phonelink source does not contain or modify
Sotto, the source recordings, the generated model or voice tables. The output
`demo/` and recordings under `datasets/` remain gitignored.

## Reproduce

```sh
cd /storage5/dev/phonelink
git clone --depth 1 https://github.com/baitisj/sotto.git build/sotto-upstream
make -C build/sotto-upstream c37 -j4
uv pip install --python .venv/bin/python numpy scipy soundfile pesq pystoi pytest

.venv/bin/python scripts/radio_word_demo.py roundtrip \
    --text 'CQ CQ. This is AG7SU. Your signal is five nine.' \
    --out demo/radio-word

# This separate receiver command is given ONLY the serialized message,
# never the text, and may choose either renderer.
.venv/bin/python scripts/radio_word_demo.py decode \
    -i demo/radio-word/message.pl3 \
    -o demo/radio-word/independent-receiver.wav
```

## Controlled callsign measurement

Input text was the same as the previous v2 demonstration. Both v2 and v3 used
a known-text Sotto frontend as an **ideal (oracle) sender**. They were
round-tripped through real packet bytes, then independently synthesized
with Sotto's fixed-point decoder:

| | Phonemes only (v2) | Radio words + phonemes (v3) |
|---|---:|---:|
| Symbolic events | 66 | 45 |
| Of which explicit NATO word units | 0 | 5 |
| Payload bytes | 198 | 135 |
| Packets (MTU 64) | 4 | 3 |
| Header/CRC overhead | 52 B | 39 B |
| **Total wire bytes** | **250** | **174** |
| Approx. wire rate | 290 bps | 198 bps |
| Exact event recovery | Yes | Yes |

This is a **30.4% reduction in serialized bytes** for this phrase. Compared
with the direct Sotto-TTS reference's 1,056 acoustic bytes (1200 bps), v3's
174 symbolic bytes are ~6.1 times smaller, before RF synchronization, FEC,
link and modem overhead. No assertion of actual link throughput or real-time
operation is made.

The local `faster-whisper base.en` recognizer transcribed:

- Sotto direct-TTS: `CQ, CQ. This is Alpha Golf 7 Sierra uniform. You're signaling 5-9.`
- V2 diphone: `CQ, CQ. This is alpha, alpha 7 CR uniform. You're significantly 5'9.`
- **V3 diphone:** `CQ, CQ, this is alpha, Gulf, 7, Sierra, uniform, your signal is 5, 9.`

This indicates improvement in the NATO sequence in this one controlled test,
but 'Gulf' is still not 'Golf'. Human listening and a controlled evaluation
corpus are necessary. Source speech and sender emotion were not preserved.

## Actual microphone baseline (honest multi-stage architecture)

`scripts/mic_symbolic_baseline.py` uses local **faster-whisper base.en** to
transcribe an actual private WAV recording, then derives symbolic events from
the ASR *text*. The receiver gets only the binary `.pl3` file. Its output is
transcribed again with the same ASR engine for a rough consistency check.

```sh
.venv/bin/python scripts/mic_symbolic_baseline.py \
    -i /path/to/my/private/recording.wav \
    --out demo/microphone-symbolic/my-test

# An explicit expected callsign permits ONLY an exact hyphen normalization
# (AG-7SU => AG7SU when AG7SU was provided). No guessed or changed letters.
.venv/bin/python scripts/mic_symbolic_baseline.py \
    -i /path/to/my/private/recording.wav \
    --known-callsign AG7SU \
    --out demo/microphone-symbolic/my-callsign
```

Two previously consented, private workbench clips were tested locally:

| Clip | Original length | Total v3 bytes | ASR consistency (unverified) |
|---|---:|---:|---|
| Ordinary sentence | 3.39 s | 128 | Same words in both transcripts |
| Longer sentence with hyphenated callsign, no hint | 7.58 s | 378 | Raw WER proxy 23.8% |
| Same longer sentence, explicit AG7SU hint | 7.58 s | 369 | Raw WER proxy 35.0%; **radio-aware** WER proxy 15.0% |

The hinted case selects the five recorded NATO units. Raw WER treats
`AG7SU` as one word but `Alpha Golf Seven Sierra Uniform` as five; the
radio-aware *evaluation-only* normalization treats those exact sequences as
equivalent. **The 15% number is not a real codec WER**, because both source
and reconstructed transcripts are ASR estimates and callsign spelling is
scored with a provided hint. The alternative reference and human accuracy
are unknown.

The native recorded whole-word durations make that example **longer**: with
the hint, reconstructed speech lasts 10.64 seconds instead of 8.76 seconds
without the hint, for 7.58 seconds of input. Timing and paced callsign
spelling are a major quality/latency tradeoff to investigate.

Private recordings, source transcripts, audio outputs and comparisons are
stored exclusively in ignored directories. This demo does not mark any
training clip reviewed, train F5-TTS, send private data to an API or access
radio hardware.

## Remaining engineering work

1. **True audio→phonemes** with reliable microphone timing. ASR→text→phones
   is only a baseline and discards spontaneous prosody, pauses, word errors
   and speech patterns. Measure independent phoneme error rates with human
   verified alignments.
2. **Compression**: three bytes per event are intentionally transparent.
   Entropy code common phones, more compact timing bins, sparse prosody events,
   and optimize the 13-byte packet overhead.
3. **Duration handling**: native NATO-word table durations sometimes extend
   speech considerably. Evaluate an optional duration hint and safe time
   scaling without degrading intelligibility.
4. **Robustness**: word units are semantic single points of failure; compare
   losses and resync under RFSim and added FEC. Missing packets are currently
   marked by a pause, *not* reconstructed correctly.
5. **Embedded implementation**: Python Sotto-TTS synthesis with external
   dependencies does not prove feasibility on the K6. A verified fixed-point
   C symbol+word API and memory/cycle budget are needed.
6. **Voice personalization**: PC-only private voice rendering still requires
   an actual trained and validated opt-in voice model, not a synthetic preset.

No production firmware or upstream Sotto repository was modified.
