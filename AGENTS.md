# Phonelink agent instructions

You are in an independent radio speech coding research repository, **not**
the Flux firmware repo or RFSim repo.

Goal: develop reproducible, extremely low bitrate reconstructed speech for
HF/VHF/UHF, with eventual standalone K6 receiver and transmitter support.

## Guided speech collection and identity separation

- A standalone local web workbench runs via `python -m phonelink.workbench`.
  Workbench recordings stay inside `./datasets/` and never enter Git.
  Guided enrollment is three short paragraphs (~174 words, ~60–90 seconds),
  four suggested 20-second refinements, four more optional refinements,
  and the original 68-prompt library under Advanced. Keep
  core completion distinct from partial export and voice model quality.
- Capture source PCM WAV before 16k/8k downsampling; use explicit opt-in
  speaker permission, train/validation separation, and quality measurements.
- Never put callsign, profile ID, or speaker embedding in acoustic vocoder
  tokens. Data2G broadcast/session metadata can carry the callsign; optional
  PC voice-pack lookup is out of band, with independent identity verification.
- Future Phonelink PC app uses Data2G named KISS group `PHONELINK` through
  default local command/KISS interfaces; leave upstream Data2G unchanged.

## Responsibilities

- Put code, protocol definitions, tests, and experiment outputs here.
- RFSim is installed at /storage5/dev/rfsim and is a read-only dependency.
- Flux emulators are under /storage5/dev/flux-dev-sotto/sim/k6emu and used as
  external references; do not change or flash Flux or seize the hardware bench.
- Do not overwrite Sotto upstream or assume text-to-speech proof demonstrates
  microphone-to-phoneme recognition.
- Experiments must report actual demodulated BER/PER, RFSim profile, SNR, seed,
  codec/frame overhead, speech sample duration and modem airtime.
- Keep the frozen v1 dictionary stable. Changing it requires a new version and
  compatibility tests.
- Never call an IQ sample error an actual packet error without decoding it.
- Cross-compile freestanding K6 code for Cortex-M0 without malloc or FPU and
  verify host-vs-ARM equivalence. Distinguish CPU-only emulator from full K6
  board/audio peripheral simulation.
- Don't claim on-device voice TX/RX before real mic and speaker paths operate.
- No physical transmission without human authorization and legal frequency.
- No pretrained model downloads or private voice recording uploads without
  user agreement. Avoid bundling non-MIT audio/RF library source.

## Core tests

```sh
PYTHONPATH=.:/storage5/dev/rfsim pytest -q
PYTHONPATH=. python3 scripts/export_c.py
bash scripts/k6_build.sh
PYTHONPATH=. .venv/bin/python scripts/k6_emulate.py
PYTHONPATH=.:/storage5/dev/rfsim python3 scripts/rfsim_sweep.py \
  --profile awgn mpp nvis-d --baud 31.25 125 \
  --snr 12 --seeds 11 12 --fec none hamming
```
