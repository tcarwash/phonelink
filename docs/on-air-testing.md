# Phonelink On-Air Testing Guide (Stock Data2G v1.0)

This guide explains how to install, dry-run, and test the **Phonelink Native Desktop PTT Client** with another licensed amateur radio operator over **unmodified Data2G v1.0**.

> **RF Safety & Legal Notice:** Phonelink never transmits automatically. Every transmission requires explicit operator PTT action (and supports Preview-before-TX). Only transmit over RF on frequencies, modes, and power levels authorized by your license, and identify in accordance with your local regulations.

---

## Architecture Overview

- **Zero Data2G modifications:** Phonelink talks to stock Data2G v1.0 over its standard local TCP control (`127.0.0.1:8300`) and KISS (`127.0.0.1:8100`) sockets using named broadcast group `PHONELINK` (`BCAST OPEN PHONELINK FROM <CALL>`).
- **Strict identity separation:** Your callsign is sent **only** in Data2G's `FROM` control metadata — never embedded in acoustic speech tokens.
- **On-air codecs:**
  - **Acoustic Streaming (`r8_225`, 225 bps / `r9_150`, 150 bps):** 12.5 Hz Whisper-distilled RoPE Conformer + FARGAN vocoder (runs ~7× faster than real-time on CPU, 320 ms lookahead, stride-interleaved `0xA3` frames with graceful packet-loss infilling).
  - **Optional Voice-Actor IPA (`~88 bps`):** Local Whisper TX + canonical Huffman IPA (`0x63` frames) + local 24 kHz KittenTTS RX with out-of-band 1 KB voice packs mapped by callsign.
- **Optional Read-Only Soft-RX Turbo Tap:** Passively taps the RX radio audio input at 12 kHz and runs iterative Turbo-JSCD (`MultiDimTokenPriorNet` ↔ Data2G full-column layered BP) to rescue failed `0xA3` codewords — **still without modifying Data2G**. Every rescued codeword is verified by Data2G's exact `PHONELINK` group CRC (0 false accepts).

---

## 1. Prerequisites & Installation

### Clone the Repository
```bash
git clone --recurse-submodules https://github.com/tcarwash/phonelink.git
cd phonelink
```
*(If you already cloned without submodules, run `git submodule update --init --recursive`.)*

### Core Dependencies (Required on both stations)
- Python 3.10+ with `tkinter`
- `torch` (CPU wheel is plenty — inference runs ~7× real-time on CPU)
- `numpy`, `scipy`
- Native audio backend:
  - **Windows / macOS (or any Linux):** `pip install sounddevice`
  - **Linux (PipeWire / PulseAudio):** works out of the box if `pactl`, `parecord`, and `paplay` are installed (`pulseaudio-utils` / `pipewire-pulse`), or install `sounddevice`.
- Built FARGAN helper binary at `build/radae/build/src/lpcnet_demo` (required for **Acoustic** `r8_225`/`r9_150` codecs; **not** needed for Voice-Actor IPA):
  ```bash
  mkdir -p build/radae/build && cd build/radae/build
  cmake .. && cmake --build . --target lpcnet_demo -j$(nproc)
  cd ../../..
  ```

Example venv setup:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-client.txt
```

### Station Settings & QSO Log
- Your callsign, audio devices, Data2G settings, codec preferences, and callsign→voice directory save automatically to `~/.config/phonelink/settings.json` (`%APPDATA%\Phonelink\settings.json` on Windows).
- Every live Data2G TX/RX over is automatically appended with UTC timestamp, callsign, mode, and SNR to `~/.config/phonelink/qso_log.csv`.
- Includes ham-radio operating controls: **UTC clock**, **TX/RX indicator lamps**, **TX Time-Out Timer (TOT)**, **Toggle or Hold-to-Talk PTT**, **RX Volume**, **Voice Pack Audition**, and **Save WAV** export.

### Model Checkpoints (Share out-of-band between stations)

Place the model `.pt` files in `./models/` inside the repo (or point `PHONELINK_MODELS_DIR=/path/to/models`):

| File in `./models/` | Purpose | Required? |
|---|---|---|
| `r8-stream-225.pt` | 225 bps streaming acoustic codec (`D=6`, `stride=8`) | **Yes** (primary on-air codec) |
| `r9-stream-150.pt` | 150 bps streaming acoustic codec (`D=4`, `stride=8`) | Optional |
| `r8-stream-225-prior.pt` | Turbo-JSCD speech prior for `r8_225` (`D=6`) | Optional (for Soft-RX Turbo Tap) |
| `r9-stream-150-prior.pt` | Turbo-JSCD speech prior for `r9_150` (`D=4`) | Optional (for Soft-RX Turbo Tap) |

*(In a full dev checkout, checkpoints in `demo/ccodec/runs/.../best.pt` are also discovered automatically.)*

### Optional Add-ons

1. **Read-Only Soft-RX Turbo Tap** (rescues weak-signal `-7` to `-8.5 dB` AWGN / `-6 dB` MPP bursts without changing Data2G):
   - Requires the unmodified Data2G Python tree to be importable (either `pip install -e /path/to/Data2G`, placed as sibling `../Data2G`, or set `DATA2G_ROOT=/path/to/Data2G`).
   - Place `r8-stream-225-prior.pt` in `./models/`.
2. **Optional Voice-Actor IPA (`~88 bps`)**:
   - Install `faster-whisper` (cached `small.en`), `onnxruntime`, `phonemizer`, `espeakng-loader`, and KittenTTS (`kittentts` or `KITTENTTS_ROOT`), plus a local KittenTTS ONNX snapshot in `./models/kitten-tts-nano/` (or `PHONELINK_KITTEN_MODEL_DIR`).
   - If not installed, Phonelink starts normally with the acoustic streaming codecs enabled.

---

## 2. Launch & Offline Loopback Dry-Run

Start the native desktop app:

```bash
# Linux / macOS:
bash scripts/phonelink_desktop.sh

# Any platform (Linux / macOS / Windows, with your venv active):
python -m phonelink
```

Before connecting to a radio:
1. Select your **Operator Mic** and **Speaker Out** in Section 1.
2. Click **Test Mic Level**, speak normally, and verify the green VU bar peaks around `-12` to `-3 dBFS`.
3. Leave Transport Mode on **`loopback`** and enter your callsign.
4. Choose **Live Stream TX** (default ON, `2 CWs (~1.9s)` blocks):
   - Press **Spacebar** (or click PTT) and speak continuously for 5–8 seconds — you will see blocks encode and transmit live while you speak, and your decoded voice will begin streaming back out of your speaker mid-sentence!
   - Press **Spacebar** again to stop; the final 320 ms tail flushes in ~20–40 ms and the full stitched over is archived in Section 4 (`Received Overs`) for one-click **Replay**.
   - *(If you prefer to review before keying, check **Preview before TX** — the encoder still runs live while you talk so the preview appears almost instantly when you stop.)*
5. Slide **Loopback Loss %** to `25%` or `40%` and repeat to hear graceful stride-interleaved erasure infilling.

---

## 3. Live On-Air Testing with Stock Data2G v1.0

1. Start **unmodified Data2G v1.0** configured for your transceiver/audio interface with its default TCP control (`8300`) and KISS (`8100`) ports enabled.
2. Tune both stations to the agreed legal frequency (USB, data mode, ALC minimal / clean TX audio per Data2G documentation).
3. In Phonelink Section 2:
   - Set **Transport Mode** → `data2g`
   - Enter **My Callsign (FROM)** (both stations use their own callsign)
   - Pick matching **Data2G Submode** on both stations:
     - `n10-qpsk-r1/3` (500 Hz, great general HF starting point for `r8_225`)
     - `n10-qpsk-r1/5` (500 Hz, deeper weak-signal margin)
     - `n20-qpsk-r1/3` (1000 Hz, faster airtime on strong signals)
   - Optionally check **DUP Control (+3 dB ctrl)** on tough fading paths.
   - Click **Apply / Connect Transport** — the top badge should turn amber: `LIVE DATA2G (n10-qpsk-r1/3, MTU 37B)`.
4. **(Optional) Enable Soft-RX Turbo Tap** in Section 1:
   - Select your **RX Radio Source** (the same capture interface or virtual audio tap carrying 12 kHz-resampled/raw receiver audio into Data2G).
   - Check **Soft-RX Turbo Tap**. Whenever stock Data2G drops codewords on a weak `0xA3` over, the tap passively rescues them in the background and upgrades/plays the CRC-verified speech automatically (`[Turbo-RX X->Y/N]`).
5. **Recommended On-Air Test Progression:**
   - Start with clean 5–8 s overs (`r8_225`, `n10-qpsk-r1/3`) and verify `FROM <CALL>` + SNR logging.
   - Record raw 12 kHz RX audio (e.g., via SDR or audio recorder) so weak-signal overs can be replayed offline for reproducible SNR/WER comparisons.
   - Keep **Preview before TX** enabled during initial tests so you can verify packet count and bitrate before keying the transmitter.

---

## 4. Environment Variables Reference

| Variable | Description |
|---|---|
| `PHONELINK_PYTHON` | Override Python executable used by `scripts/phonelink_desktop.sh` |
| `PHONELINK_MODELS_DIR` | Directory containing `.pt` codec & prior checkpoints |
| `DATA2G_ROOT` | Path to unmodified Data2G checkout (for optional Soft-RX Turbo Tap) |
| `PHONELINK_VOICE_PYTHON` | Separate venv Python with `faster-whisper` (optional Voice-Actor TX) |
| `PHONELINK_WHISPER_MODEL` | Override local Whisper TX model (`small.en` default; `base.en` for faster CPU laptops) |
| `PHONELINK_KITTEN_PYTHON` | Separate venv Python with `onnxruntime` + `phonemizer` (optional Voice-Actor) |
| `PHONELINK_KITTEN_MODEL_DIR` | Local KittenTTS ONNX snapshot directory |
| `KITTENTTS_ROOT` | Path to KittenTTS Python source if not pip-installed |
