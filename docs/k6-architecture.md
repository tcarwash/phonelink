# On-K6 encoding and decoding investigation

Status: design hypothesis + **freestanding ARM decoder compiled only**, not a
working K6 module or firmware integration. Keep this outside Flux.

## What fits now

`k6/phonelink_codec.c` is generated from the frozen wire dictionary. It
validates a 13-byte-header frame, CRC-16, dictionary version, and expands a
one-byte token stream to a caller-provided phoneme buffer. It needs no heap,
FPU, libc, or operating system. It does **not** synthesize audio. The receiving
side still needs a conversion from phonemes to Sotto compatible spectral
parameters or a separate compact LPC/formant synthesizer. Hardware RF is not
connected.

## Main unknown: on-device encoder

Do not assume general-purpose ASR or a transformer will run on a KD32F328
Cortex-M0. Evaluate, in this order:

1. **Formant/acoustic-unit tokenizer**: mic PCM -> low-rate LPC/mel-like
   features -> small codebook of acoustic vectors, with voicing/f0/energy
   envelope. Requires no words or phoneme recognition, but likely costs
   more bits for similar quality. Use fixed-point and existing mic path.
2. **Tiny CTC phoneme recognizer**: trained offline on noisy 8 kHz speech,
   quantized 8-bit weight matrices and narrow temporal context. Measure MACs,
   RAM peak and robustness to callsigns, numbers, accents, speech/noise.
   Only advance if the cross-compiled M0 budget and noise robustness pass.
3. **Language constrained grammar** for optional reliable ham-specific
   vocabulary (callsigns, phonetic alphabet, signal reports). This cannot
   replace unconstrained conversational speech.
4. **Hybrid escape**: when phoneme recognition confidence is poor, carry
   quantized acoustic units or vocoder parameters for that stretch. The
   receiver must have an implementation for both types.

Speech-to-text outside the K6 is the current *baseline only* and should not
be confused with successful handheld encoding.

## Planned MCU benchmarks

- Per 20 ms audio frame: cycles and worst-case IRQ occupancy; overflows.
- Include GP0 mic capture CPU, TX FIFO refill, RX storage and decoder,
  display refresh and SPI flash stalls in worst-case timing.
- Record flash code/data, RAM stack and heap (prefer heap=0), instruction
  count and disabled-interrupt window, comparing against baseline firmware.
- Run embedded C within K6 emulation, then compare to measured radio traces.
  The full K6 emulator does not presently model RF/audio/interrupt timing;
  any green emulator test is necessary but never sufficient.

## Integration discipline

- Keep the K6 codec C reference in this repo.
- Do not flash, seize the bench, edit production Flux, or modify Sotto.
- Future port should be an optional module/adapter, not an API commitment.
- The independent RFSim backend is the propagation oracle; add a real
  differential modem, timing recovery, and FEC before drawing HF claims.
