# Phonelink

**Experimental ultra-low-bitrate reconstructed speech for radio.**

A separate, hardware-agnostic project exploring speech-to-discrete-units,
low-rate packet transport, and speech reconstruction across **HF, VHF and UHF**.
The long-term goal is real microphone **TX and RX on constrained radios** such
as the Quansheng K6, but there is no claim of that yet.

## Status (November 2026)

- ✅ Text → eSpeak-NG phoneme notation → compact frozen byte-token dictionary.
- ✅ Independent binary frame format with codebook hash, CRC16, sequence IDs,
  packet erasure handling, and sender/receiver CLI.
- ✅ Phoneme token packets → audible speech reconstruction on a desktop using
  separately installed eSpeak-NG.
- ✅ **Experimental v2 symbolic phoneme-event wire format** (phone IDs, 10 ms
  duration ticks, optional pitch hints), independently decoded through
  external Sotto-TTS phoneme/diphone tables and its fixed-point Sotto decoder.
  A 3.25-second controlled text-oracle example used **125 wire bytes** versus
  **486 Sotto acoustic bytes**, but this is **not yet live microphone coding**;
  callsign audio regression is known. See
  [symbolic → Sotto prototype](docs/symbolic-sotto-prototype.md).
- ✅ **Opt-in v3 radio-word codec:** explicit 37-unit NATO/digit/stroke
  tokens allow a received callsign to use Sotto-TTS's specialized word
  synthesis without sending any text. A controlled callsign phrase fell
  from 250 to **174 wire bytes** versus phonemes-only v2, and a local
  ASR check recovered the intended NATO sequence more reliably. The
  recordings-to-packets test still uses Whisper transcription first,
  **not a direct speech-to-phonemes encoder**. See
  [v3 and microphone experiment report](docs/radio-word-v3.md).
- ✅ Deterministic frame loss/BER and burst erasure simulator.
- ✅ Actual primitive DBPSK IQ waveform → **RFSim** fading/noise → differential
  demodulator → bit, CRC and packet error measurements, with optional Hamming
  (7,4) FEC. Ideal symbol timing and known packet boundaries assumed.
- ✅ Freestanding ARM Cortex-M0 packet decoder, compiled and executed under
  Unicorn instruction emulation. Approximately 1.85 KB flash code+dictionary
  and no global RAM. **It does not generate voice or interface with K6 RF.**
- ✅ Optional 'callsign phonetic spelling' of known transcripts.
- ⚠️ Audio recording → phonemes requires a separately supplied external
  recognizer; no on-K6 speech tokenizer or ASR exists yet.
- ⚠️ No real HF modem/FEC/interleaving/clock recovery, no K6 microphone encoder,
  no on-radio speech synth, no physical RF tests yet.

## Why this matters

A text-based phrase such as `CQ CQ this is AG7SU, five nine.` compresses to
14 bytes of phoneme tokens plus 13 bytes of packet framing (27 bytes total).
At 2.89 s of eSpeak reconstructed speech, that is **74.7 wire bits per
second of synthetic speech** *before actual channel coding and modem overhead*.
This measurement is NOT a live microphone speech codec rate, and the raw
transcript's callsign pronunciation may be wrong. Use `--ham-callsigns` for
phonetic callsign expansion (longer but more accurate speech).

There are **two distinct paths** under investigation:

1. **Semantic/phoneme transport**: text (currently) or future audio encoder
   outputs phonemes/prosody; decoder synthesizes a different but readable voice.
2. **Constrained MCU acoustic units**: a small fixed-point analyzer maps audio
   to vector-quantized spectral/voicing features without word recognition.
   It may preserve uncommon words and voices better, but likely uses more bits.

## Setup

Requirements: Python >=3.10 and `libespeak-ng1` + `espeak-ng-data` at runtime.
Optional RFSim testing uses NumPy/SciPy and a local checkout of
[tcarwash/RFSim](https://github.com/tcarwash/RFSim). No copying RFSim code or
third-party speech models into this repository.

```sh
cd /storage5/dev/phonelink
python3 -m pip install -e '.[test,sim]'  # or use an isolated uv environment
python3 -m pytest -q
```

On the development workstation, the system Python can run the code directly:

```sh
PYTHONPATH=. python3 -m phonelink.cli encode \
  --text 'CQ CQ this is AG7SU, five nine.' \
  -o demo/cq.pl --reference-wav demo/cq-reference.wav

PYTHONPATH=. python3 -m phonelink.cli decode \
  -i demo/cq.pl -o demo/cq-reconstructed.wav

PYTHONPATH=. python3 -m phonelink.cli benchmark \
  --text 'CQ CQ this is AG7SU, five nine.' --ham-callsigns \
  --loss 0.05 --ber 0.0005 --mtu 32 --output-wav demo/cq-loss.wav
```

**Note:** create `demo/` before using the examples, e.g. `mkdir -p demo`.

### Optional microphone WAV ingestion

The generic `encode-audio` command shells out **without a shell** to a
trusted user-supplied ASR program which prints exactly the transcript on stdout.
This is a convenient PC baseline, not a standalone voice encoder:

```sh
python3 -m phonelink.cli encode-audio \
  -i recording.wav -o demo/recording.pl \
  --stt-command 'python3 /path/to/my_transcriber.py {input}'
```

## Symbolic phonemes → Sotto-TTS (offline experimental v2)

Phonelink now has a **separate v2 packet format** for Sotto-compatible
phoneme IDs, stress, explicit timing, and sparse pitch hints. A Sotto-TTS
adapter reconstructs speech from decoded tokens, without plaintext text at
the receiver. The existing eSpeak v1 protocol remains unchanged.

Use an **external** read-only checkout of [baitisj/sotto](https://github.com/baitisj/sotto)
and build its reference decoder; Sotto is not vendored and its source is not
modified:

```sh
git clone --depth 1 https://github.com/baitisj/sotto.git build/sotto-upstream
make -C build/sotto-upstream c37 -j4
uv pip install --python .venv/bin/python numpy scipy soundfile pesq pystoi pytest
.venv/bin/python scripts/symbolic_sotto_demo.py roundtrip \
    --text 'CQ CQ. This is AG7SU. Your signal is five nine.' \
    --out demo/symbolic-radio

# Decode solely from the packet file, using a different speech-unit table:
.venv/bin/python scripts/symbolic_sotto_demo.py decode \
    -i demo/symbolic-radio/message.pl2 \
    -o demo/symbolic-radio/received-robot.wav --table robot
```

See [the protocol, test reports and limitations](docs/symbolic-sotto-prototype.md).
These results use known text to obtain ideal phonetic units; real-time
microphone-to-phoneme extraction and on-radio synthesis are unproven. The
Sotto direct-text path currently handles NATO callsigns better than the
symbolic decoder, because of special whole-word speech units.

## Explicit radio words (v3) and microphone baseline

The experimental **v3** wire format preserves v1/v2 unchanged and adds
explicit three-byte NATO/digit/stroke tokens. The receiver can use Sotto's
recorded whole-word speech units only when the sender requests them; it never
guesses callsigns from ordinary phonemes.

```sh
.venv/bin/python scripts/radio_word_demo.py roundtrip \
    --text 'CQ CQ. This is AG7SU. Your signal is five nine.' \
    --out demo/radio-word

.venv/bin/python scripts/radio_word_demo.py decode \
    -i demo/radio-word/message.pl3 \
    -o demo/radio-word/received.wav
```

To evaluate **real microphone audio** through the *multi-stage baseline*
(WAV → local Whisper ASR → phoneme events → RF-style packets → Sotto-TTS),
use `scripts/mic_symbolic_baseline.py -i /path/to/private.wav`. If the local
ASR inserted hyphens in an already-known callsign, `--known-callsign AG7SU`
allows exact punctuation normalization only. These commands do **not**
implement direct speech-to-phoneme recognition.

See [v3 radio-word and microphone results](docs/radio-word-v3.md).

## Preliminary phoneme timing from existing voice recordings

We can reuse the private 23-source / 75-clip workbench dataset without
re-recording. The offline preview tool runs local Whisper word timing,
Sotto pronunciation/duration priors, and direct acoustic F0/energy analysis.
**Within-word phoneme boundaries remain heuristic estimates**, and none of
the unreviewed transcripts are labeled as ground truth.

~~~sh
.venv/bin/python scripts/preliminary_align.py --max-clips 8 \
    --out datasets/alignments/8-clip-preliminary

# Expand the same experiment to the entire existing collection
.venv/bin/python scripts/preliminary_align.py --max-clips 0 \
    --out datasets/alignments/all-preliminary
~~~

Per-clip candidate JSON, a summary CSV, a flagged-word review queue and the
ASR hypotheses stay entirely under ignored datasets/alignments/.
The existing recordings and review manifest are untouched.
See [preliminary phoneme alignment notes](docs/preliminary-phoneme-alignment.md).

## Test against HF channels with RFSim

```sh
PYTHONPATH=.:/storage5/dev/rfsim python3 scripts/rfsim_sweep.py \
  --profile mpp nvis-d --baud 31.25 62.5 125 \
  --snr 8 12 18 --fec none hamming --seeds 11 12 \
  --output demo/rfsim-sweep.json
```

This **does use** RFSim's actual `apply_iq` channel response, and demodulates
the output, rather than pretending frame erasures are IQ propagation. It is
not a deployable modem: symbol and packet start times are perfectly known,
the DBPSK waveform is unshaped, no AGC/clock/carrier tracking, automatic
acquisition, interleaver, proper FEC, RF amplifier or spectral mask tests.
See `docs/experiments.md`.

## K6 processor-level test (offline only)

```sh
PYTHONPATH=. python3 scripts/export_c.py
bash scripts/k6_build.sh
PYTHONPATH=. .venv/bin/python scripts/k6_emulate.py
```

The decoder is in `k6/phonelink_codec.c` (source-only, independently portable).
No flashing or access to the physical radio happens, and it does not alter
Flux or Sotto. See `docs/k6-architecture.md`.

## Guided voice-training workbench

A standalone browser microphone collection tool is available locally:

~~~sh
cd /storage5/dev/phonelink
./scripts/run_workbench.sh
# Open http://127.0.0.1:5087 on this workstation
~~~

It starts with **three short core paragraphs** (~174 words, usually 60–90
seconds; one kept take of at least 50 seconds marks collection complete),
followed by **four suggested short refinements** (callsigns, accent/vowels,
hesitation sounds and expression). Four additional short prompts are available
but optional, and the original **68 advanced prompts** remain for targeted
research. Existing recordings and sessions remain accessible.

It captures lossless mono PCM WAV in the browser (three-minute core UI limit),
previews each take, saves 16k/8k training copies, and supports keep/reject,
retakes, deletion, session resume and ZIP export with labels, quality metrics
and collection progress. **Partial exports are always allowed** and explicit
speaker consent is required.

Raw recordings are private and stay under ./datasets/ (gitignored); they are
**not** uploaded to GitHub, Data2G, any model API, or other outside service.
The server binds only to localhost. To access from another computer, use an
SSH port-forward to localhost:5087 rather than exposing a microphone database.

The same browser also provides **Train & evaluate** (fit a local acoustic
codebook from kept recordings, inspect holdout LPC errors and A/B audition
your speech) and **Text-to-speech tests** (type a message, render with a
local generic eSpeak-NG voice and compare the original against the 450/900/
1200 bps acoustic codec reconstruction).

A separate **Personal voice TTS** tab now supports real speaker-model
adaptation: prepare 24 kHz audio clips from your own retained recordings,
use local faster-whisper to draft transcripts, listen and correct/review
them, reserve held-out validation utterances, export an F5-TTS dataset,
install an isolated F5 runtime, trigger genuine pretrained model
fine-tuning, follow its job/log status and synthesize new text with either
the pretrained reference voice or a trained checkpoint. **TTS training is
not the acoustic codebook trainer.** F5 pretrained weights are CC BY-NC
(noncommercial), its engine needs suitable hardware, and a checkpoint
must actually be produced before claiming that a personal voice is
trained. See [personal TTS training](docs/personal-tts-training.md).
On the AMD RX 6700 XT workstation, use the validated ROCm-specific setup
rather than a generic CUDA Torch install; see
[F5 ROCm setup and runtime verification](docs/f5-rocm-setup.md).

The workbench never sends recorded audio to an external API; ASR
pretrained model weights may download initially, but speech processing
is local. Speaker identity is session/callsign metadata, never part
of vocoder frames.

Two pre-trained generic **acoustic dictionary baselines** are included:
a single-speaker LJ Speech public-domain codebook and a mixed LJ Speech +
VCTK CC BY 4.0 codebook, trained and tested on an unseen VCTK speaker.
Both come with reproducible scripts, licenses, metadata and holdout
metrics. See [training/TTS laboratory details](docs/training-tts-lab.md)
and [workbench guide](docs/training-workbench.md). Collection completion
is not proof that a voice model is trained or sounds natural.

## Intended Data2G application architecture

Phonelink will be a separate app using Data2G's implemented **named KISS
broadcast groups**. The operator's callsign is available from Data2G's
radio/session-layer metadata (e.g. `BCAST OPEN PHONELINK FROM AG7SU`), **not
inside the acoustic vocoder**. A PC can resolve the callsign to a previously
authorized, cached voice profile out of band. The K6 would simply reconstruct
a generic voice. A callsign alone is not cryptographic speaker authentication.

See the [Data2G integration plan](docs/data2g-integration.md). The training UI
does not key any radio or modify upstream Data2G.

## Project boundaries

- Keep Phonelink's codec, modem experiments and tests independently versioned.
- Treat RFSim as a **separately installed** backend, never modify it
  accidentally while prototyping here.
- Treat K6 emulation as limited evidence. Do not modify or flash production
  firmware until isolated modem + full firmware tests pass.
- Track exact transcript, recording hashes, noise/channel model, BER/PER,
  CPU cycles, memory, and pronunciation errors in experiment reports.

## Acoustic-unit speech and PC voice profiles

The primary research path is now audio -> quantized acoustic features -> link ->
synthesized speech, with small-CTC phoneme recognition as an independent second
track. Neither currently offers human speech recognition on the K6.

The initial 20 ms LPC acoustic encoder is implemented and has an actual
audio-in/PCM-out roundtrip: 3 bytes per frame = **1,200 source bps**. An
experimental 18-bit packed format makes this **900 bps** (20 ms units) or
**450 bps** (40 ms units), with some likely intelligibility loss. Results are
from a synthetic voice and unvalidated for naturalness, accents, fillers or
live radio.

```sh
PYTHONPATH=. python3 scripts/acoustic_demo.py train \
  demo/cq-reference.wav --out demo/acoustic-codebook.npz --size 32
PYTHONPATH=. python3 scripts/acoustic_demo.py encode-packed \
  demo/cq-reference.wav demo/acoustic-codebook.npz demo/cq-450bps.pav2 --hop 2
PYTHONPATH=. python3 scripts/acoustic_demo.py decode-packed \
  demo/cq-450bps.pav2 demo/acoustic-codebook.npz demo/cq-450bps.wav

PYTHONPATH=.:/storage5/dev/rfsim python3 scripts/acoustic_rfsim.py \
  demo/cq-450bps.pav2 --profile awgn mpp nvis-d \
  --baud 31.25 62.5 --snr 12 --seeds 1 2
```

`--voice-pack` on `phonelink decode` now selects a **local synthetic
eSpeak preset** from a manifest on PC, demonstrating interchangeable playback
identities without downloading or cloning anyone's voice:

```sh
PYTHONPATH=. python3 -m phonelink.cli decode -i demo/cq.pl \
  -o demo/cq-synthetic-f3.wav \
  --voice-pack examples/voicepacks/synthetic-feminine.json
```

See [acoustic/phoneme research](docs/codec-research.md) and
[opt-in speaker profile design](docs/speaker-profiles.md). Real speaker
voice packs, consent/provenance verification, model signatures, profile
downloads and speaker-disentangled acoustic synthesis are not yet built.

MIT licensed original project code. eSpeak-NG, RFSim and Unicorn retain their
own upstream licenses; this repository does not vendor their source.
