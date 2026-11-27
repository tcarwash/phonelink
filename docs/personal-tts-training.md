# Phonelink: personal text-to-speech fine-tuning

This is a *different model* from the compact 450/900/1200 bps LPC acoustic
codec codebook. The personal TTS path adapts an existing PC-grade speech
synthesizer to a consenting speaker's voice. Speaker/callsign identity is
session metadata and is never stored in acoustic vocoder payloads.

## Interface

Open the local workbench (http://127.0.0.1:5087/) and resume a saved
speaker session. Select **Personal voice TTS**.

1. **Prepare voice clips & ASR drafts.** The private source WAVs are
   segmented using timestamps from a local `faster-whisper` (default
   `base.en`) model. It downloads public ASR model weights on first run,
   but never transmits microphone recordings to an ASR service. All
   original source recordings are preserved.
2. **Review.** Listen to each extracted 24 kHz WAV and correct its
   transcript. Nothing is auto-approved. Click the checkbox to explicitly
   approve that exact text as spoken. Keep clips in Training or place
   whole source recordings in held-out Validation, or Exclude them.
3. **Export.** The review-gated export writes local
   `train_metadata.csv` and `validation_metadata.csv`, with exact
   audio paths and corrected texts. Source recordings are kept separate
   across train and validation. Train readiness requires at least
   eight approved clips and 60 seconds of speech, plus a held-out clip.
   More speech and multiple held-out sources are strongly preferred.
4. **Install the optional pretrained TTS runtime.** Use the workbench
   setup button (explicit confirmation) or `bash scripts/setup_f5_tts.sh`.
   It creates an isolated Python 3.11 environment. It does not modify
   the existing Phonelink codec runtime, the user's ROCm PyTorch
   environment, or Git data. Model training will fail clearly until a
   verified F5 runtime is available.
5. **Fine-tune personal TTS.** Start with one test epoch, inspect
   `finetune.log`, then consider more epochs. The backend uses F5-TTS
   `F5TTS_v1_Base` with a pretrained checkpoint; it does *not* train
   speech synthesis from scratch. Only approved Training clips are
   passed to F5. Validation is held out.
6. **Test entirely new text.** Compare pretrained reference-conditioned
   synthesis and the fine-tuned checkpoint using an approved 3–11
   second reference recording. The audio is private, and the
   synthesizer does not key RF.

The application does not claim a voice is trained until a real checkpoint
exists. A prepared dataset or an LPC codebook is never displayed as a
finished personal TTS model.

## Current personal sample

For the independently authorized AG7SU session recorded on
2026-11-27 (session `8c9d917177144b6c9b521f50ef869b5b`), the
workstation's original dataset has **23 accepted takes totaling
405.329 seconds**, and the local ASR produced **75 short 24 kHz
candidate clips, totaling roughly 362 seconds**. Every clip starts
unapproved, including those from known read-aloud prompts.

**Important mismatch discovered:** The long core recording's
transcription begins with the *previous* ~450-word enrollment script,
but its saved prompt metadata is the *newer* 174-word three-paragraph
script. Training by blindly using that stored prompt would corrupt
the text-to-audio alignment. This is why we transcribe actual audio and
ask for per-clip review instead of treating prompts as ground truth.

The workbench never auto-approves material, and nothing uploaded to
this repository includes that speaker's audio, transcript corrections
or speaker model checkpoint. Private assets live in:
`./datasets/tts/<session-id>/`.

## Reproducible external engine

- Engine source: SWivid/F5-TTS, MIT, used from a separate checkout:
  `/storage5/dev/f5-tts-phonelink`.
- Initial checkout when this feature was implemented: `e37d184`.
- **Upstream pretrained F5-TTS weights license: CC BY-NC 4.0**,
  noncommercial use. Do not redistribute a fine-tuned checkpoint
  without reviewing those license terms and voice-owner approval.
- ASR: `faster-whisper`, local CPU `int8` model `base.en`.
- Converted clips: lossless 24 kHz mono WAV, sourced from original
  browser-rate lossless WAV (not 8 kHz radio audio).
- F5 preparation: upstream
  `src/f5_tts/train/datasets/prepare_csv_wavs.py` converts
  `audio_file|text` CSV into a private `raw.arrow` feature dataset.
- F5 training: upstream `f5_tts.train.finetune_cli`, supplied
  controlled args including `--finetune`, total epoch count,
  learning rate, batch-size cap and checkpoint frequency.
- F5 inference: upstream `f5_tts.api.F5TTS` with approved reference
  audio/transcript and a selected checkpoint.
- The external checkout can link a dataset directory to
  `./datasets/tts/<session>/f5_data`; model checkpoints live in the
  separate F5 `ckpts/` directory, outside Phonelink's Git repository.

### Hardware caveat

The development desktop has an **AMD RX 6700 XT** with a working
ROCm 7.2 PyTorch environment in a different virtualenv. This F5 runtime
is deliberately isolated. The initial default installer attempted
large NVIDIA/CUDA wheels, which **do not match this AMD workstation**;
that default download was stopped before installation. The setup script
now refuses to select CUDA automatically on AMD. The user can explicitly
try `PHONELINK_TORCH_BACKEND=rocm6.3 bash scripts/setup_f5_tts.sh`,
but **ROCm 6.3 wheels have not been verified** with this existing
ROCm 7.2 device/runtime; the correct path may be reusing or aligning
the working ROCm PyTorch runtime. No F5 pretrained checkpoint has yet
been fine-tuned on this workstation.

The installer requires a visible accelerator before it marks the
runtime ready. CPU-only setup requires explicit
`PHONELINK_ALLOW_CPU_TTS=1`; CPU fine-tuning is potentially
impractically slow. The first one-epoch smoke test must establish
actual hardware support, resource use and checkpoint generation.
Do not claim a trained personal voice before that occurs.

### Quality limitations

A roughly 6–7-minute personal speech sample is short for full fine-tuning
and may overfit. The user should compare the zero-shot pretrained F5
reference result to the fine-tuned result on truly new text. Holdout
clip errors and listener judgment are important. Accurate transcript
alignment is a prerequisite; if the ASR guesses callsigns/numbers or
fills in words not spoken, fix or exclude them before training.
Additional diverse and clearly spoken sentences can improve results.

This initial feature does not automatically train F5 via RF or Data2G.
A final TTS voicepack is a personal, consented PC-only artifact, which
is referenced out-of-band by callsign; a K6 can continue using a
generic acoustic renderer.
