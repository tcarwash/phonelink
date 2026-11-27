# Two complementary speech encoder research tracks

Priority: **acoustic-unit encoding**, with phoneme recognition investigated
independently. They can later share a transport and hybrid packets.

## A. Direct acoustic units: the primary path

No language-model transcription. Analyzer extracts per 20 ms pitch, energy,
voicing and spectral envelope. Offline VQ codebook maps a 10-component LPC
reflection vector to a discrete unit index. Tokens preserve non-word sounds,
hesitations and nonstandard pronunciation *in principle* because nothing
decides what words the speaker intended.

Implemented in `phonelink/acoustic.py`: waveform -> LPC unit index, pitch
period, quantized energy; 3 bytes per 20 ms = 1,200 source bits/s. Separate
codebook distributed off-band (~1.28 KB float coefficients in the 32-entry
example). 12-byte file header not counted in the source bitrate.

Decoder uses pitch/noise excitation + LPC filter and writes PCM WAV.
**This first synthesizer is expected to sound robotic/noisy**, and the
codebook presently contains timbral/speaker information. It is a baseline
for CPU/rate and real audio processing, not a proof of expressive/natural
speech or HF reception. Example speech was an eSpeak-generated recording;
training and evaluating on the same sample is deliberately *not* a
generalization claim.

Near-term improvements:

1. Train a shared codebook on diverse opt-in speech; hold out speakers and
   sessions for evaluation. Compare clean audio vs actual GP0 captures.
2. The additional packed 18-bit format now implements 6-bit code, 7-bit
   pitch, and 5-bit gain. It yields 900 bps at 50 frames/sec or 450 bps at
   25 frames/sec with two 20ms analyses averaged into each 40ms unit.
   The impact on intelligibility, fillers, accents and naturalness is
   **unknown** until human listening evaluation on held-out real speech.
3. Use mel-cepstral/LSP quantization, residual excitations and pulse-shaping
   to improve voiced fricatives/umms while maintaining a simple MCU encoder.
4. Evaluate vector quantization using pretrained/learned neural audio tokens
   on desktop as an upper bound (e.g. Mimi), contrasting model complexity,
   codebook size, latency and identity disentanglement.
5. Add streaming packetization and genuine RFSim waveform modem tests after
   codec quality is acceptable. Reuse HF/VHF channel profiles; don't
   equate random byte erasures with real HF waveforms.
6. Cross compile fixed-point mic-side extractor for K6 Cortex-M0, then
   measure CPU budget and RAM against GP0 mic ISR, SPI, TX and RX tasks.
   A 10-tap LPC analyzer on a Cortex-M0 is plausible to benchmark; this is
   **not** a claim that it fits or sounds good yet.

## B. Phoneme/CTC recognition: parallel experiment

Existing text -> phoneme -> packet prototype averages extremely low bitrates
for known words, but requires text and can lose accent/fillers/identity.

Investigate a small streaming phoneme recognizer trained offline on
noise-augmented 8 kHz recordings. Comparison metrics: phoneme error rate,
callsign/number accuracy, hallucination/substitution rates, non-speech sound
retention and MCU compute. Never hide wrong callsigns with a language model.
For a tiny K6, evaluate fixed-point 1D convolutions + CTC first; if infeasible,
retain PC-only ASR as an optional high compression mode.

## Hybrid escape

A useful combined design might have:
- **Acoustic** default for conversational speech and unusual phonetics.
- **Semantic** high-confidence mode for slow HF where each bit counts.
- **Literal text/callsign** optionally added for human-verified critical data.
- **Loss concealment** and on-air mode negotiation.

Never switch a received chunk from acoustic to recognized text silently:
receivers should distinguish original content vs reconstructed guesses.

## Bitrate comparison

| Baseline | Source rate (not RF airtime) | What is preserved |
|---|---:|---|
| eSpeak phoneme stream from known transcript | ~75 bps for CQ sample | lexical pronunciation only |
| First LPC acoustic-unit prototype | 1200 bps | envelope/pitch/level, rough speech |
| Implemented 18-bit packed acoustic tokens (20 ms) | 900 bps | quality unknown |
| Implemented 18-bit packed acoustic tokens (40 ms) | 450 bps | quality unknown |
| Research reference: Kyutai Mimi | ~1100 bps | neural acoustic+semantic tokens |

Source bitrates exclude channel coding, CRC, modem acquisition and RF
bandwidth. Neither 75 bps transcript mode nor 1200 bps LPC mode has yet
been demonstrated end-to-end from a human mic over real HF.

References:
- https://github.com/kyutai-labs/moshi (Mimi 1.1 kb/s neural codec)
- https://github.com/xiph/LPCNet (LPC neural speech coder research)
- https://arxiv.org/abs/2107.03312 (SoundStream acoustic tokens)
