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
   Changing Training or Validation for a clip now updates the split for
   **all non-excluded clips from its original recording**, while preserving
   sibling transcripts and approvals. Excluding a clip affects only that
   clip. This enforces independent source-recording holdouts.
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

## Callsign-aware listening comparison (pretrained vs fine-tuned)

In **Personal voice TTS**, enter a sentence containing an uppercase ham
callsign, for example `CQ CQ, this is AG7SU.`. Choose how the TTS
engine should read callsign-like tokens:

- **Separate characters** (default): `AG7SU` becomes
  `A, G, seven, S, U`, separating the S and U that were previously
  slurred together.
- **ITU phonetics**: `Alfa Golf seven Sierra Uniform`, appropriate
  for recognizable radio identification.
- **As written**: leave `AG7SU` untouched for a baseline or comparison.

This deliberately conservative recognizer handles uppercase patterns
like `AG7SU` and `VK3TR`, but not every international or special
event callsign. Ordinary words and `FT8` are left alone. It only
changes generation text, never reviewed transcripts, datasets, or weights.

Use **Compare both voices over RFsim FM** to start a reproducible A/B
job. It uses the **same approved reference clip and exact expanded
sentence** for both the pretrained F5 model and the one-epoch
fine-tuned model. Each generates clean 24 kHz WAV and two **offline**
RFsim FM audio-channel outputs:

- UHF mobile profile, 30 dB channel SNR, seed 42 (strong condition)
- UHF mobile profile, 12 dB channel SNR, seed 42 (challenging condition)

The RFsim FM adapter does audio -> idealized FM/IQ -> burst
fading/noise -> simplified discriminator audio. Playback conversion
then applies **one fixed gain per recording**, based on its 99.9th
percentile amplitude, with a 0.98 peak cap to avoid near-constant WAV
clipping from discriminator spikes. This gain is not calibrated RF AGC.
It is not the BK4819,
an actual transmit/receive chain, a calibrated propagation prediction,
or an end-to-end Sotto/digital decoder test. Consequently **subjective
listening**, not WAV correlation or automated voice-similarity scores,
determines speaker likeness and callsign intelligibility.

RFsim is an **optional independent sibling project**; the workbench
uses `../rfsim/.venv/bin/rfsim`, overrideable with
`PHONELINK_RFSIM_CLI`. No RF hardware is opened. The two speech
models are synthesized sequentially by the single-job workbench to
avoid GPU contention. Model loading may take several minutes per
sample. The six private WAVs and latest comparison JSON remain under
`datasets/tts/<session-id>/generated/` and
`datasets/tts/<session-id>/latest_comparison.json` respectively.
Reloading the workbench restores the latest comparison players.


### Repair existing mixed-source splits without losing review work

Earlier UI versions permitted a short clip from an original recording to be
assigned to validation even while another clip from that same original
recording remained in training. This is an evaluation leak: the two sets are
not independent despite having different clip filenames.

Run this **read-only** preview to inspect a proposed source-grouped repair:

~~~sh
.venv/bin/python scripts/repair_f5_splits.py --session-id YOUR_32_HEX_SESSION_ID
~~~

If the suggested counts and held-out sources are appropriate, use the same
command with `--apply`. It backs up the private review manifest with mode
0600, then atomically updates **only train/validation split fields**.
Previously reviewed transcripts, review statuses, source references,
audio files, and individually excluded clips are all preserved.

The planner retains any already-disjoint train/validation recordings, prefers
a roughly 10–20% held-out fraction by **speech duration** with eight or more
held-out clips when feasible, minimizes reassigned clips, and favors more
independent validation sources. It never starts fine-tuning. After repair,
use the normal **Validate & export F5 dataset** button. Future clip reviews
automatically keep all non-excluded clips of a source recording in the same
training/validation group, preventing recurrence.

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

The development desktop has an **AMD RX 6700 XT**. Its separate
isolated F5 virtual environment has now been validated with
**PyTorch 2.9.1+rocm6.3**, the card-specific
`HSA_OVERRIDE_GFX_VERSION=10.3.0` workaround, a real GPU matrix
operation and a successful F5 API import. The first generic Linux
installer attempt correctly refused CUDA wheels on AMD; the updated
`bash scripts/setup_f5_tts.sh` selects the ROCm backend for this
specific PCI device and verifies actual GPU execution before
marking F5 ready. The pretrained F5 model checkpoint is still a
separate download; GPU readiness is **not** proof of trained voice
quality or checkpoint availability.

The optional F5 environment is linked from `.f5-venv` to a
private user directory on the same filesystem as the uv cache,
avoiding unnecessary multi-gigabyte copies. CPU-only setup requires
explicit `PHONELINK_ALLOW_CPU_TTS=1`, and the workbench refuses
fine-tuning without verified GPU execution. A one-epoch test must
still establish checkpoint generation and actual model quality
on approved transcripts. Do not claim a trained personal voice
before that occurs. See [ROCm setup](f5-rocm-setup.md).

### ROCm / TorchCodec audio loading compatibility

On the RX 6700 XT workstation, the first approved one-epoch attempt
successfully prepared the 62-clip private training dataset and obtained
the noncommercial F5 pretrained model checkpoint, but failed at the first
DataLoader batch (0/29 updates). TorchAudio 2.9 imported the Linux TorchCodec
binary, which raised an OSError for missing NVIDIA CUDA libnvrtc.so.13.
This is an audio I/O wheel mismatch, not a bad WAV or a transcript issue.
It is not fixed by installing NVIDIA CUDA on the AMD workstation.

The Phonelink F5 launcher now uses a **process-local PCM WAV backend**:
SoundFile reads integer WAV clips and returns normalized float32,
channel-first Torch tensors. This bypasses TorchCodec for the approved
audio-input paths while leaving the external F5-TTS checkout and the
existing ROCm Torch installation unchanged. The personal TTS inference
entrypoint uses the same WAV compatibility backend.

The Phonelink launcher also limits the F5 DataLoader to two worker
processes rather than the upstream default of 16 (which exceeded the
desktop's recommended worker count). It can be tuned with
PHONELINK_F5_NUM_WORKERS=1..8. This setting is specific to F5 subprocesses
and does not change other apps or fine-tuning hyperparameters.

To reproduce the real WAV, mel-spectrogram and two-worker smoke test
*without starting training*, run:

~~~sh
cd /storage5/dev/phonelink
PYTHONPATH=/storage5/dev/f5-tts-phonelink/src:$PWD \
HSA_OVERRIDE_GFX_VERSION=10.3.0 \
.f5-venv/bin/python scripts/f5_train_compat.py \
  --smoke-dataset pl_8c9d917177144b6c
~~~

Successful sample and worker reads do not by themselves prove one full epoch
fits GPU memory or produces a valid checkpoint. Review the private
finetune.log after a controlled retry.

### Why the synthesis button looks busy

Starting F5-TTS speech generation launches a separate GPU process and loads
large pretrained or adapted model weights. On the workstation, even a short
sentence can spend a minute or two loading before it returns a WAV.

The web interface now changes the button label to **Queued** or
**Generating**, with elapsed time, while checking the server job every 1.6
seconds. Each status request has a 12-second network timeout and the initial
synthesis request has a 15-second timeout. The button resets on success or
error, rather than remaining disabled after a stalled network request.

A connection timeout is not equivalent to cancelling synthesis. The
workstation job may continue independently, so refresh the page and check the
result or job status before submitting another request. F5 jobs run one at a
time in the workbench to avoid simultaneous GPU resource contention.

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
