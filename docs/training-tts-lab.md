# Acoustic training and TTS experiments in the Phonelink workbench

The local browser workbench has three modes: **Record speech**,
**Train & evaluate** and **Text-to-speech tests**. You can use **Try TTS
without recording** on the welcome page to test the generic synthetic
speech and acoustic models without making a speaker session; training
from your own recordings requires a separately authorized session.

## What is trained now

**A vector-quantized LPC acoustic-feature codebook (16/32/64 entries).**
It is a shared map of spectral envelopes in 20 ms speech frames. Encoded
audio still needs pitch, timing and energy, so it is not a text-to-speech
model. It does NOT learn to say new words in a named speaker's voice.
Models are stored under `./datasets/lab/models/` (private) or installed
with Phonelink's explicitly licensed open-data baseline.

Training a codebook from the kept recordings in an authorized speaker
session is a **local opt-in action**: open Train & evaluate, pick size, and
click Train. At most one job runs at a time. A session with two or more
takes reserves the last take for validation; with only one take it uses
the final 20% of that same recording as a weak temporal holdout. This is
**not** speaker-independent validation. Only kept takes are used; rejected
takes aren't included. Input is bounded to 10 minutes of kept audio
in the starter trainer.

## TTS listening test

In Text-to-speech tests, type a sentence (up to 240 characters), choose
a **generic, local eSpeak-NG preset** and an acoustic dictionary/bitrate.
The workbench produces two WAVs: the synthetic TTS original and an
acoustic-codec reconstruction at **450, 900 or 1,200 source bps**.
Listen to both to judge distortion. This is useful for systematic
regressions but not a demonstration of trained personal voice synthesis.

The separate Train & evaluate panel can also encode one of your
recorded takes with the selected dictionary and let you compare the
8 kHz original and decoded WAV. Session and callsign metadata are
outside the vocoder format, as intended for Data2G.

**Speaker-conditioned TTS from a short voice enrollment remains unbuilt.**
It will require a separately compatible, pretrained PC synthesis model,
opt-in speaker enrollment/adaptation, stable identity/voice permissions,
and genuine naturalness/recognizability evaluation. A 60-second sample
does not independently train a high-quality TTS voice.

## Open datasets and training baselines

The scripts below intentionally fetch **public data only** into
`demo/open_speech/` (gitignored); they never touch private takes. A small
frozen metadata manifest records source URLs, split, clip IDs, durations
and SHA256s. Downloaded media are not included in Git or in voice packs.

### LJ Speech baseline

Source: <https://keithito.com/LJ-Speech-Dataset/>. The 1.1 corpus is
public domain and consists of one English speaker reading text.
A mirror exposing individual clips is
<https://huggingface.co/datasets/flexthink/ljspeech>.

- Train: `LJ001-0001` through `LJ001-0048`, **48 clips, 318.62 seconds**.
- Validate: `LJ002-0001` through `LJ002-0012`, **12 clips, 71.78 seconds**.
- This holds out entire utterances and a different chapter, but NOT the
  speaker. A *single-speaker* corpus cannot measure speaker generalization.
- 64 LPC VQ units; stored in
  `phonelink/data/base_ljspeech_lpc64.npz`.
- Train LPC reflection-feature MSE: **0.02164028**.
- Validation LPC reflection-feature MSE: **0.02691560**.
- Baseline mean-envelope feature MSE on holdout: **0.09873005**;
  reduction relative to that non-trained mean-envelope comparison: **72.74%**.

These are **LPC feature errors**, not MOS, PESQ, STOI, phoneme
intelligibility, neural TTS naturalness or a realistic human voice.

### VCTK multi-speaker research baseline

Source: **CSTR VCTK Corpus 0.92**, University of Edinburgh, licensed
**Creative Commons Attribution 4.0 International**:
<https://datashare.ed.ac.uk/items/30e7453c-9ea8-48b4-8e18-f96d0dc62928/full>.
Audio mirror:
<https://huggingface.co/datasets/ifmanzhang/huangquan-audio-training-data>.

Train with eight mic1 clips from speaker `p227` mixed with LJ Speech
(training split). Evaluate on eight clips from **unseen speaker `p318`**
as well as the held-out LJ Speech chapter. The VCTK material is for
generic acoustic codebook research only; it isn't published as a voice
profile. The derived mixed public dictionary retains attribution to
University of Edinburgh and the CC BY 4.0 source. Multiple speakers
improve the validation design, but this tiny split cannot claim
population-scale generalization.

The model shipped in `phonelink/data/base_mixed_lpc64.npz` was trained with
48 LJ clips + 8 VCTK p227 clips (p227 features repeated 8× to balance
the corpus during k-means). The validation set contains 12 LJ clips and
8 VCTK p318 clips, **entirely unseen speaker**. Raw unweighted durations:
318.62 s LJ train, 71.78 s LJ holdout, and approximately 91 s VCTK
train + evaluation combined.

| Evaluation set | LJ-only 64 | Mixed 64 |
|---|---:|---:|
| LJ held-out utterances, same speaker | 0.02691560 | 0.03077421 |
| VCTK p318, unseen speaker | 0.04990136 | 0.01978253 |

Lower LPC-reflection feature MSE is better. The mixed model reduced
error on the tiny unseen-speaker test by about **60%**, at the cost of
slightly worse results on the LJ holdout. This is a spectral feature
test, **not** intelligibility or human listening evaluation. Because
one VCTK speaker provided only eight validation utterances, the result
must be repeated on more held-out speakers/accent groups before calling
it generally better.

### Reproduce

```sh
cd /storage5/dev/phonelink
python3 scripts/prepare_open_speech.py
PYTHONPATH=. python3 scripts/train_open_baseline.py

python3 scripts/prepare_vctk_eval.py
PYTHONPATH=. python3 scripts/train_mixed_baseline.py

PYTHONPATH=.:/storage5/dev/rfsim pytest -q
```

The source data are intentionally not bundled, but the training scripts,
small derived model weights and reproducible metrics are committed.
No private user samples or speaker-model files are uploaded to GitHub.

## Research constraints

Both variants currently use a very primitive LPC analysis/synthesizer and
codebook quantization. The goal of these initial datasets is to establish
a reproducible baseline and a repeatable A/B workflow. Next experiments
should include real microphone speech, held-out speakers, vowels, fillers,
rapid consonants, accent variability, channel noise, listener-rated
intelligibility, and an improved source-filter or neural PC decoder.

An LPC codebook trained on an individual may encode timbral characteristics
without capturing identity separately. It cannot be treated as proof that
the content/speaker split works. Callsigns will remain at the transport or
Data2G session level, not in the acoustic token stream.
