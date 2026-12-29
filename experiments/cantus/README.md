# Cantus v0: articulated analog/digital HF speech research

Independent experimental workbench alongside Phonelink. No core codec
changes, no hardware IO, no radio transmission, no external model downloads.

## Run

From the Phonelink root, run the entire suite with one command (new output path required):

```bash
python3 experiments/cantus/run.py --out demo/cantus/v1
```

Or run the individual stages:

```bash
python3 experiments/cantus/test_ab.py -v

# Use a fresh output directory for each sweep. All generated results are
# ignored by Git and retained under demo/cantus.
PYTHONPATH=.:/storage5/dev/rfsim python3 experiments/cantus/ab.py \
  --out demo/cantus/v1 \
  --conditions clean awgn:0 awgn:-5 mpp:0 mpp:-5 \
  --seeds 7 11 19

.voice-venv/bin/python experiments/cantus/score.py demo/cantus/v1 --threads 6

# Train lightweight receive-only spectrum predictor from local LibriSpeech
# train-clean-100. Reconstruct held-out received waveforms, independently
# of the reference speech and transcript.
PYTHONPATH=.:/storage5/dev/rfsim OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  .f5-venv/bin/python experiments/cantus/recover.py \
  --raw demo/cantus/v1 --out demo/cantus/v1-neural --train 48 --epochs 9
.voice-venv/bin/python experiments/cantus/score.py demo/cantus/v1-neural --threads 6
```

Open the listening bench directly (no server necessary):
```bash
xdg-open demo/cantus/v0/listen.html
xdg-open demo/cantus/v0-neural/listen.html
```

Blind-label samples; submit a transcript and intelligibility rating before
revealing the mode/reference, then export a listener-score JSON. To score
human transcriptions separately, run score.py with
`--human /path/to/cantus-human-scores.json`. Avoid repeatedly hearing the
same sentence: memorization biases blind transcription. The ASR scorer
records complete hypotheses and uncapped corpus WER and CER. No reference
prompt is presented; a wrong-word hallucination is an error. ASR measures
machine readability rather than actual human intelligibility.

## Baseline waveform design

16 kHz analytic IQ, 20 ms formant frames, 30 ms LPC windows on 8 kHz audio.
A 12th-order LPC root heuristic supplies F1/F2/F3, clipped to usable ranges,
with a held previous estimate if formants are implausible. Variants:

- SSB speech reference; existing prosody-only sing control.
- Single F2 with compressed amplitude or gated constant active envelope.
- F1/F2 equal power or 20/80 target split.
- F1/F2/F3 equal power or 20/70/10 target split.
- One single oscillator time-multiplexing F1/F2, phase continuous.
- Single F2 with unvoiced-event 4-class chirps substituting for selected
  frequency trajectory frames.

Power splits refer to oscillator coefficients prior to common filtering;
correlation and filtering can change measured component powers. The
common envelope is intentional for comparisons, not full amplitude-tracked
sine-wave speech. Original low pitch of sing lies partly below the passband.
No inferred phoneme labels or speaker identity metadata.

All variants pass the same positive-frequency 300–2700 Hz IQ filter and
are equalized to unit mean transmit IQ power over the complete utterance.
RFSim operates at the same 2400 Hz SNR reference bandwidth and seed for
comparable conditions. Receive filter is identical. Playback levels are
normalized afterwards without changing SNR; gain is recorded. PAPR and
99% occupied bandwidth are measured before and after TX filtering; PAPR
includes pauses. Airtime includes short leading/trailing padding and no
future acquisition/framing. Offline noncausal filtering, no CFO/clock
error in this baseline, no TX radio models.

The four chirps are 20 ms linear excursions centered at four quantized
spectral-centroid bins, two raw bits per event. This tests actual matched
filter symbol decisions from impaired IQ with *oracle event timing*.
No burst detector, synchronization, framing, FEC, packet CRC or PER:
packet error rate is N/A. BER/SER and raw symbol payload rate are reported.
Acoustic classes are not actual consonant identities.

## Learned decoder prototype

A small CPU MLP maps approximately 90 ms of received STFT context and
a waveform mode identifier to original-speech log magnitude spectra.
No reference waveform, text, source features, clean IQ, or event timing
is provided at inference. Griffin-Lim phase reconstruction is offline
and noncausal. The decoder learns only from 48 speaker-disjoint
LibriSpeech train-clean-100 clips selected by seed, with randomized clean,
AWGN and multipath training examples. VCTK is held out entirely.
This is an early recovery feasibility probe, not a production vocoder.
Training MSE measures optimization, not generalization.

## Outputs

- demo/cantus/v0: first raw 120-case sweep
- demo/cantus/v0-neural: learned-recovery sweep, 96 utterance/variant cases
- items.json: manifest (reference plus paths, RF parameters, power, bandwidth,
  chirp decisions and airtime)
- scored.json: every uncapped ASR hypothesis and edit distance
- matrix.csv / report.json: grouped results and chirp metrics
- comparison.csv / comparison.json: raw vs reconstructed ASR comparison
- listen.html: local human listening test
- training.json / decoder.pt: reproducible corpus list and learned checkpoint
- input.sha256 and asr_config.json: score resume guards

v0 used clean, AWGN 0 dB and MPP -5 dB; because their SNRs differ, the
impaired conditions cannot isolate fading from SNR. Use matched
SNRs/multiple seeds for future comparisons. Four utterances / 57 reference
words per condition is a tiny pilot, not a statistically conclusive study.

## Next steps

1. Improve validated LPC tracks and evaluate true per-formant amplitude
   tracking, dynamic F2 power allocation, bandwidth scaling and a less
   aggressive TX cutoff for F3. Compare actual unaided human scores.
2. Extract RX feature trajectories (F1/F2/F3 MAE, erasure/confidence);
   estimate envelope without oracle normalization.
3. Evaluate chirp event detection and synchronization; test phoneme-feature
   classes and meaningful consonant identity, protected bursts and data rate.
4. Train larger streaming low-latency spectral/phoneme decoders and compare
   on independent speakers and unseen utterances, including callsign/number
   errors. Test multiple SNR/seed/profile settings; use null results too.
5. Only after offline evidence, perform hardware-filter loopback/dummy-load
   tests with explicit permission and safe radio settings.

## Real-time requirement and prototype

The eventual modem must run causally, with a target of roughly 100 ms DSP
latency (before audio devices, channel acquisition, FEC/interleaving), and
must not depend on full-utterance normalization, phase reconstruction,
ASR or TTS. The offline Griffin-Lim results are a research baseline only.

Streaming feasibility probe (no actual devices):

```bash
PYTHONPATH=.:/storage5/dev/rfsim OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .f5-venv/bin/python experiments/cantus/stream.py --threads 1 \
  --causal-loopback --out demo/cantus/v0-stream-loopback
.voice-venv/bin/python experiments/cantus/score.py demo/cantus/v0-stream-loopback --threads 6
```

The causal TX uses 20 ms blocks, a 30 ms history window and a stateful
anti-alias filter, LPC root tracking, running envelope, phase accumulator,
and causal SSB filter. RX consumes 10 ms hops, has a 32 ms spectral window
and a fixed 40 ms future context; emits WOLA frames with one-pass continuous
excitation phase. This limits memory (no arbitrary utterance buffering).
Approximate first useful RX output <=80 ms, plus TX frame and filter delay;
not a measured sound-card-to-sound-card latency. A proper causal neural
vocoder is still needed. The original MLP was trained on offline signals;
streaming loopback is held-out and mismatched to that training. No ASR in
runtime; ASR remains the automated objective test only.

Initial clean v0 timing on one CPU thread across eight variants and four
clips: 0.672 ms average per 20 ms encoder frame; 0.369 ms average per
10 ms decoder hop; 0/8,368 encoder and 1/16,720 receiver missed deadlines.
Causal TX-loopback benchmark repeats inference on the causal TX waveform
with fixed gain, not a physical RF channel. See timing.json and WAV/ASR
artifacts in demo/cantus/v0-stream{,-loopback}. Streaming RX synthesis is
an experimental one-pass placeholder, not natural-sounding speech.

## LAN web workbench

Open http://10.168.1.109:8794/ from the local LAN (desktop host
`tyler-ldesktop`, port 8794). Browser-based saved-run A/B playback,
blind transcription/rating export, spectrograms and waveform views,
aggregate CSV metrics, streaming deadline metrics, and on-demand matched
waveform rendering with optional fixed-setting offline Whisper scoring.
On-demand custom oscillator weights are normalized before modulation.
Generated results are ephemeral; download WAVs and export pair JSON if
needed. No microphone or private recordings, no radio/rig access, and no
training from the web interface. ASR uses only the already-cached model.

Start manually if needed (only when port 8794 is free):

```bash
cd ~/dev/phonelink/experiments/cantus
PYTHONPATH=/storage5/dev/phonelink:/storage5/dev/rfsim python3 workbench.py --host 0.0.0.0 --port 8794
```

Managed remote_dev service `Cantus LAN workbench`, workspace
`d47cf5a73aa14f6b23dea9dc`, process `3b48ab941aae7a62d8009016`.
Use process_stop/process_restart for lifecycle management. On LAN all
interfaces HTTP, without TLS or authentication; do not port-forward it
or expose to untrusted networks. Only explicitly allowlisted public
VCTK corpus and matching generated run artifacts are served. Bounded
render concurrency and optional ASR subprocess timeouts limit resource use.

### QSO fixture benchmark and human copy tests

`qso-v0` has eight synthetic eSpeak QSO fixtures (four short exchanges, four
conversational), five waveforms and five channel settings (200 received WAVs).
The test measures exact call/report/serial/country/section recovery, complete
exchange rate, wrong versus missing fields, conversation WER and airtime.
The CW reference is a real keyed 700 Hz waveform at 20 WPM using a matched
element detector supplied with perfect carrier and dit timing. It is not a
blind-acquiring CW decoder. All modes are equal peak envelope power and the RFSim
noise reference is 2400 Hz; not mean SNR. Phone encoding is offline; streaming
RX uses the existing fixed-lookahead neural model. English eSpeak and generic
Whisper are not representative of trained listeners. The single seeded run
does not establish near-CW performance.

```sh
PYTHONPATH=.:/storage5/dev/rfsim .f5-venv/bin/python experiments/cantus/qso.py generate --out demo/cantus/qso-v1
PYTHONPATH=.:/storage5/dev/rfsim python3 experiments/cantus/qso.py score --out demo/cantus/qso-v1
```

The workbench Callsign copy view creates fresh randomized simulated callsigns,
balanced across waveform × channel cells, with no answer shown until all trials
are submitted. Raw RX means the unprocessed real demodulated channel audio
(common 300–2700 Hz passband), not IQ played as stereo; streaming RX runs the
existing trained MLP/WOLA receiver. SSB and optional human CW are references.
Replays are unlimited and counted separately from completed plays. The score
includes exact call match, CER, first-play exact match, plays per trial, time
from first playback, and mean plays for correct answers. Completed session
JSON is persisted under `demo/cantus/copy-history/` and tagged with a hash of
the DSP sources and checkpoint. Export and review completed sessions via the
workbench. Each submitted trial and the blind trial plan are atomically checkpointed to disk.
Use Pause & save to resume from history after a refresh, browser close or server restart.
End & score reveals partial results and permanently closes the session; unsubmitted
trials are not counted as errors. A checkpoint from another DSP revision is
kept for partial scoring rather than mixed with a new waveform revision.
The current unsubmitted answer is only a browser-tab draft. The synthetic calls may
coincidentally match real calls; they do not describe actual QSOs.

For the streaming variants the workbench must run with the existing neural
environment (no new model downloads):

```sh
cd experiments/cantus
PYTHONPATH=/storage5/dev/phonelink:/storage5/dev/rfsim ../../.f5-venv/bin/python workbench.py --host 0.0.0.0 --port 8794
```

The workbench is for a trusted LAN only; no RF transmission or private audio
uploads. Playback is normalized for comfortable listening **after** channel
impairment; this does not change the channel simulation SNR.

Callsign spelling is selectable: NATO/ITU phonetics, plain spoken English
letter names, or a balanced comparison of both (CW stays Morse). Spelling is
included in each trial and score cell. Different callsigns are used across
all cells to avoid memorization.

### Infinite callsign copy

Choose a session type in Callsign copy:

- **Fixed-size balanced**: the original finite grid.
- **Infinite · shuffled pool**: lazy, unbounded shuffled sweeps of the selected
  waveform × channel × spelling combinations.
- **Infinite · hypothesis feed**: two small comparison blocks followed by an
  exploratory block, with random block order, callsigns, and RF seeds. A
  comparison block uses one common TTS voice when mixed voices are selected.
  Blocks are shuffled within the hypothesis, and each callsign is new within
  the session. Comparison hypotheses, block IDs, and arm settings are saved
  with each answer; no hypothesis labels are revealed during blind playback.

Both infinite modes persist their current clip, trial plan, scheduler state,
and each submitted answer. Pause/resume is supported and End & score reports
only answered trials; continuous sessions have no planned total. Automatically
play the next clip is optional and depends on browser autoplay permission.

The operator-editable local queue is
\`demo/cantus/copy-hypotheses.json\`. Each list entry contains a unique
\`id\`, descriptive \`label\`, \`blocks\` quota, \`repeats\` per arm, and
two or more explicit \`arms\` (mode, channel, snr, spelling). Optional
\`power\` restricts it to peak or mean normalization. Queued research
comparisons are eligible only when every arm is within the selected pool.
The scheduler reloads that queue before new targeted blocks, prioritizes
eligible unfinished queued hypotheses, and otherwise rotates built-in comparisons.
Use new IDs for changed hypotheses. The guided mode is not adaptive ML or a
claim of statistical significance: it's a controlled, manually extensible
human-copy experiment. No radio is keyed.

### Experimental gated consonant residual

Callsign copy's `f12_cue` variant augments the equal-power F1/F2 waveform
with an upper-band speech residual during unvoiced/frication frames.
It uses the actual source audio, not text or discrete encoded letters. It
is not a pure two-tone or constant-envelope waveform during those frames.
The envelope is bounded and the waveform goes through the common RF mask
and peak or mean power normalization. This is presently an offline encoder,
and the residual gate uses neighboring frames. Streaming TX remains to be
validated. The cue encoder is shared by the workbench and offline classifier.

The 48 fresh synthetic callsigns in `demo/cantus/phonetic-v1/rf_metrics.json`
give median 99% occupied bandwidths of approximately 2361 Hz (SSB), 1668 Hz
(equal F1/F2), 1853 Hz (cue), and 1687 Hz (multiplexed). The cue adds about
0.38 dB PAPR on this corpus. These are clean waveform metrics, not sensitivity
or actual over-the-air results. The mean-power human hypothesis queue compares
raw cue vs raw F1/F2 vs streaming F1/F2, clean and +5/0 dB AWGN.

### Direct acoustic recovery and streaming runtime

The direct acoustic receiver consumes causal trailing 32 ms log-spectrum
frames every 20 ms and conditions on the known modulation type. It uses a
unidirectional GRU with two causal convolution layers and 36 character labels
plus CTC blank. No callsign database, grammar, or transcript is supplied to RX.
The v1 sequence trial used novel randomized TTS strings, separate callsigns
for validation/test, two held-out eSpeak voice variants, and 8 propagation/
power conditions per mode. It failed (0/960 exact in each of the test and
held-out-voice splits, including clean SSB; best validation CER ~95%). Do not
use that failed decoder to rank waveforms. The alternative isolated-word
classifier supplies known word windows (an optimistic upper-bound fixture,
not continuous recognition), then its checkpoint can optionally initialize
a fresh CTC model. TTS-only, not representative of real voices.

```sh
cd ~/dev/phonelink
export PYTHONPATH=.:/storage5/dev/rfsim
.f5-venv/bin/python experiments/cantus/word_rx.py --out demo/cantus/word-new --epochs 12
.f5-venv/bin/python experiments/cantus/phonetic_rx.py --out demo/cantus/phonetic-new \
  --init demo/cantus/word-new/word_rx.pt
.f5-venv/bin/python experiments/cantus/token_stream.py \
  --checkpoint demo/cantus/phonetic-v1/token_rx.pt
```

The incremental streaming neural core exactly preserves causal state to
floating-point precision (1000 random feature frames, max absolute log
probability error 9.54e-6; median single-thread CPU 0.245 ms, p95 0.296 ms,
20 ms frame period). Timing excludes frontend, tracking, channel IO,
word separation, and speech synthesis. This demonstrates compute headroom
only; the v1 checkpoint has not learned useful recognition.

Completed isolated-word v2 result (`demo/cantus/word-v2`, 12 epochs,
best validation 85.6%). v1 was cancelled because the process-global eSpeak
reinitialization hung; v2 uses bounded subprocess synthesis per voice/rate.
Two held-out voice variants, 72 clips each mode/condition combined. Exact
isolated symbol copy:

| Modulation | Clean | +5 dB PEP | 0 dB PEP | -5 dB PEP | -5 dB mean | HF multipath 0 dB mean |
|---|---:|---:|---:|---:|---:|---:|
| SSB | 64 | 22 | 11 | 5 | 37 | 41 |
| Equal F1/F2 | 52 | 50 | 31 | 16 | 40 | 42 |
| F2-heavy | 52 | 40 | 32 | 13 | 32 | 42 |
| Multiplexed F1/F2 | 57 | 56 | 41 | 21 | 41 | 49 |
| Gated cue | 54 | 49 | 31 | 17 | 44 | 47 |

Every cell is out of 72; no symbol boundary acquisition, actual RF, or
real human voice test. Same-base-voice test: 2007/2880 overall; unseen voice
variants: 1662/2880. The result suggests investigating the multiplexed carrier
under equal peak-power limits and adding a continuous word segmenter/CTC
warm start. The cue has only a small, inconsistent improvement relative to
equal F1/F2; no statistical claim. The additional raw mux vs equal/cue/SSB
human-copy queue blocks are for +5 and 0 dB equal peak power.

### Live result-aware guided comparisons

At the beginning of each new guided comparison block, the scheduler reads
the atomic history records, using only submitted answers with compatible
DSP revision, matching power reference and matching TTS family. It scores
eligible hypotheses by arm coverage, CER uncertainty/saturation and a local
block-repeat penalty. Operator-authored queue items remain preferred unless
all arms are saturated; every third block is still shuffled exploration.
No score or expected call is revealed during a blind session. Pending blocks
are preserved across restart; no separate monitoring process is needed.
This is a heuristic for research triage, not a fitted statistical model or
a randomized confirmatory experiment. Raw session files stay on the desktop.

### Continuous acoustic model v2/v3 (2026-12-27)

`phonetic-v2-warm` warms the CTC model from the isolated-word checkpoint.
`phonetic-v3-aligned` uses eSpeak word event timings for supervised event
emission in **training only**; the receiver at test time sees the complete
unsegmented received waveform and the modulation mode. Both use the same
320 generated training calls and the same fresh validation/test/held-out
call lists and seeds, and 5 modulations × 8 channel conditions.

| Experiment | Familiar voice test exact / 960 | CER | Held-out voice exact / 960 | CER |
|---|---:|---:|---:|---:|
| v1 from scratch (different calls/seed) | 0 | .942 | 0 | .978 |
| v2 word warm-start | 32 | .709 | 0 | .906 |
| v3 aligned + CTC | 81 | .658 | 2 | .847 |

v3 clean familiar voices: SSB 15/24, F2-heavy 13/24, equal F1/F2
11/24, cue 10/24, mux 10/24. That is genuine unsegmented recognition
but not operational copy: weak performance on distinct voice families
and impaired signals. No language model or callsign grammar.
Do not replace the existing streaming audio decoder with this prototype.

### KittenTTS source for synthetic speech

The local KittenML checkout is pinned in the readiness manifest
`demo/cantus/kitten-source.json`. The model is KittenML/kitten-tts-nano-0.8-int8,
24 kHz, eight built-in voices, CPU ONNX. The dedicated
`.cantus-tts-venv` reads the already-installed ONNX Runtime from
`.voice-venv` through a .pth file and has its own phonemizer and text processing
dependencies. No modification of the shared Phonelink Python environments.
The source is enabled only if the offline model has passed its eight-voice
probe. Source audio is generated locally from synthetic words; no live
microphone, cloning, API keys, or cloud inference. The legacy 0.8 model uses
24 kHz fixed output. Probe inference alone is ~0.22–0.45 s for a five-symbol
callsign on this desktop, with speech duration ~2.64–5.27 s; workbench
per-clip process startup is additional. Longer or shorter delivery matters
for equal peak-power comparisons and airtime.

`Speech voice` includes mixed KittenTTS voices and each individual voice.
One voice is held fixed per guided matched block. Actual voice and pinned
source signature are checkpointed, and a model signature mismatch prevents
resuming a Kitten session. Older eSpeak sessions retain the unchanged
waveform signature and remain resumable. History and per-trial details
show speech source. The natural voices are selectable, not forced over
the legacy engine. Results should be split by TTS family/voice, channel,
power definition, and airtime. Existing raw and streaming modem paths
are unchanged for eSpeak.

The natural voice transfer benchmark is:

```sh
PYTHONPATH=.:/storage5/dev/rfsim .f5-venv/bin/python experiments/cantus/kitten_rx_eval.py \
  --checkpoint demo/cantus/phonetic-v3-aligned/token_rx.pt \
  --manifest demo/cantus/phonetic-v3-aligned/manifest.json \
  --out demo/cantus/kitten-transfer-new
```

The new 17-test suite includes guided adaptive queue, preservation of
pending blocks, checkpoint compatibility, natural TTS voice provenance
and refusal to resume with changed source weights.

Completed cross-engine transfer `kitten-transfer-v1`: 48 utterances
(24 previously held-out calls × Bella/Jasper), 5 waveforms × 5 conditions,
1200 scored trials. The eSpeak-only aligned v3 decoder got 0/1200 exact,
CER .950, including 0/240 clean clips. Clean SSB CER .951 (Bella) and
.919 (Jasper), so this is an acoustic-domain failure rather than a ranking
of RF waveforms. Mean source airtime 5.03 s (Bella), 3.38 s (Jasper).
Prioritize training with multiple natural and real voices, and reserve entire
speakers/engines for independent validation. Do not use this transfer model
to score waveform merit until the clean SSB control works.

### 0 dB selective receiver (ridge v1)

The first 20 human trials with KittenTTS Bruno suggested raw carrier audio
was more readable at 0 dB peak reference than the experimental neural
speech decoder: equal two carriers 58.3% edit-based character accuracy
(2 clips), consonant residual 60% (2), mux 50% (1), SSB 0% (2),
equal streaming 8.3% (2), F2-heavy streaming 0% (1); 0/10 exact.
These small samples are exploratory, not evidence of repeatable superiority.

`ridge_rx.py` uses a 32 ms Hann STFT, 8 ms hop, median in-band
spectral-noise estimate, soft gain mask, neighboring-bin preservation,
and short causal gain release. It preserves the received phase and
does not synthesize speech or receive oracle waveform paths, SNR, or text.
Current WOLA is offline with centered frames (~16 ms future samples);
a live incremental implementation remains to be validated. It does NOT
change the transmitted waveform. `*_ridge` history rows retain a separate
receiver signature; prior eSpeak/Kitten raw and streaming sessions retain
their waveform signature.

`demo/cantus/ridge-v1/results.json` scored 48 existing KittenTTS utterances
(Bella and Jasper) × 5 waveforms × peak/mean references at nominal 0 dB
AWGN, comparing received waveform to clean reference. Median paired
SI-SDR improvements (peak): SSB +1.29 dB, equal +4.24 dB, cue +4.24 dB,
mux +3.07 dB, F2-heavy +4.63 dB. Mean: +4.53, +5.33, +5.32, +3.94,
+5.33 dB respectively. Median measured input SNR at equal 0 dB peak
reference: -18.11, -9.94, -10.06, -7.72, -8.84 dB respectively.
The nominal SNR reference is the peak limiter rather than burst average;
measured SNR depends on waveform, PAPR and passband. SI-SDR is a fidelity
metric to the clean *modulated* waveform, not human character accuracy.
Filtering took ~10 ms per utterance in the offline study.

Callsign copy → **0 dB focus** selects AWGN 0 dB only, guided mode, raw
and selective forms of SSB, F1/F2, F2-heavy, mux and cue, CW and the
original equal F1/F2 neural streaming baseline. It leaves selected
speech source and peak/mean normalization unchanged. The queue compares
raw vs selective pairs at each reference and includes filtered SSB as
a control. Keep peak and mean tests separate and hold speaker fixed
in matched blocks. No RF transmission.

### Tonal interference versus musical-noise artifacts

The next 18 human trials used **AWGN only**, 0 dB peak reference and
KittenTTS Bruno: CW 1/1, raw F2-heavy 1/2, selective RX 0/6, SSB 0/3.
The operator reported tonal noise obscured the voice tones. The STFT
mask can create tonal/musical-noise artifacts even when the input RF
noise is broadband. Good SI-SDR did not guarantee good intelligibility.

The explicit QRM comparison adds one or three persistent, randomly
placed tones (450–2550 Hz, ≥180 Hz separation) with equal total nominal
interference power: 70% tone power and 30% white noise in the common
2.4 kHz reference band. This is a controlled interference fixture,
not a model of every HF interferer. Tone frequencies/phases are seeded
independent of the desired waveform. A 5-second test measured in-band
powers .976 and .930 versus target 1.0, allowing roll-off at the
passband edges. Legacy AWGN is byte-identical. Channel-specific
signature is persisted separately for QRM sessions. The **Tonal QRM**
preset selects AWGN, one-tone and three-tone conditions at 0 dB and
guided comparison of raw/filtered Cantus, CW and SSB (including filtered
SSB). Power and speech source remain operator choices.

### 2026-12-27 — coherent QRM cancellation (no oracle)
Human trial checkpoint: 178 saved responses, including the latest 18-trial
0 dB peak-power Kitten Bruno interference session. CW was exact for its
one broadband, one single-tone and one three-tone trial; none of the
competing voice trials were exact. A raw equal F1/F2 trial missed only the
last character in single-tone QRM. Small, unbalanced single-listener
sample; do not infer a general threshold.
 
`qrm_rx.py` estimates up to four coherent tones from 640 ms prior audio
and subtracts them on subsequent 80 ms blocks, without simulator tone
frequencies, clean reference or transcript. The first 640 ms is unchanged.
It is deliberately not used for CW, since desired steady tones may be
indistinguishable from QRM. `qrm_eval.py` ran on 24 cached natural TTS
sources (Bella and Jasper), 5 voice waveforms, 4 channels, identical
noise seed within each comparison, nominal 0 dB peak-power conditions.
Per-mode median SI-SDR improvement (dB) over raw:

| Channel | SSB cancel / combined | F1/F2 equal | F2 heavy | mux | cue |
|--|--:|--:|--:|--:|--:|
| 1 tone + noise | 3.83 / 4.59 | 3.87 / 6.61 | 4.00 / 6.85 | 4.00 / 5.94 | 3.87 / 6.66 |
| 3 tones + noise | 3.94 / 4.65 | 4.03 / 6.74 | 3.91 / 6.63 | 3.88 / 5.74 | 4.04 / 6.72 |

Cancellation alone made no measurable change on the clean or AWGN
sweep; combined includes the existing selective RX and may distort clean
waveforms. Cancellation-only CPU real-time factor 0.017–0.034, not an
end-to-end streaming latency measurement. Synthetic desired chirp with
two coherent interferers gained 25 dB SIR after acquisition. Stable
simulated tones are a favorable case: drift, keying, intermittent QRM,
near-coincident tones and desired-signal false cancellation require further
testing. SI-SDR is not human or ASR intelligibility. Full results:
`demo/cantus/qrm-cancel-v1/results.json`. Workbench adds separate
experimental combined RX arms and equal F1/F2 cancellation-only, plus
QRM cancellation guided preset with matched transmitter and raw controls.
Preserves old DSP, QRM, ridge signatures and all saved sessions.

### 2026-12-27 — dual-path intelligibility: raw TX first, neural reconstruction separately

The 30 additional peak-reference Kitten Bruno QRM trials did not
establish a cancellation advantage: raw Cantus 20/54 edit-based
correct characters (37.0%, 10 trials, 2.1 plays), cancellation variants
17/48 (35.4%, 10 trials, 3.1 plays), selective RX 1/16 (6.3%, 3 trials,
2.67 plays); no exact voice copies. CW 1/1. Samples were small, not
matched by callsign and cannot establish ranking. SSB raw 5/19 and
SSB cancellation 0/12. Total 208 responses preserved. Keep QRM
cancellation optional; ordinary SSB receiver notch can suppress
stationary QRM but can also remove desired energy near the notch.

Primary architecture: raw human-copy fallback, mode-aware receiver
reconstructing clean speech from the same RF, optionally sparse robust
acoustic side information (e.g. voicing, consonant timing/class). Score
raw human exact callsign/CER/repeats, neural reconstructed speech ASR and
human copy (incl. structured QSO fields), RF bandwidth/PAPR/airtime and
end-to-end streaming latency independently. Avoid treating raw Whisper
as a human proxy or using spectral loss alone as speech readability.
Keep machine training speech and synthetic test speakers separate.

`tx_design.py` adds four separately versioned, experimental TX variants:
- f12_level: equal carriers with stronger weak syllable envelope, no RX processing;
- f12_pitch: leveled dual carriers with voiced pitch AM, incurs sidebands;
- f12_hybrid: two carriers plus speech texture, more residual energy in
  suspected consonants; not a pure two-tone or constant-envelope TX;
- ssb_level: compressed/soft-limited conventional SSB fairness control.

`tx_eval.py` generated 8 cached natural speech clips (4 calls across Bella
and Jasper) x 8 TX modes x clean/AWGN/single-tone/three-tone QRM (256).
Same source and seeded channel per mode, 0 dB peak power, base.en raw
ASR unprompted. Mean PAPR dB: SSB 17.58, compressed SSB 11.64, equal F1/F2
9.47, leveled F1/F2 7.68, pitch 10.37, hybrid 13.37. Thus leveling saves
1.79 dB crest factor over equal F1/F2, not proven intelligibility.
Clean raw ASR character error rate: SSB .18, compressed SSB .19,
equal 1.00, leveled 1.00, pitch .90, hybrid .82. Pitch and hybrid reduced
clean blank outputs (2/8 and 0/8 vs 7/8 equal); noisy ASR at/above
roughly 100% CER across variants (insertions counted). No noisy ASR
winner. Waveform output and scored JSON: demo/cantus/tx-raw-v1.
The new **Raw TX focus** preset compares raw TX arms and CW/SSB at
clean, +5/0 AWGN and 0 dB single-tone QRM. Prior modes and history
retain their signatures.

`dual_probe.py` is a separate supervised acoustic information probe:
24 distinct LibriSpeech train speakers, eight TX modes and clean/0 dB
peak noise including QRM, eight *past* 10 ms spectral frames plus current;
centered STFT adds 16 ms lookahead. Four natural TTS held-out clips,
128 scored spectral cases; 64 audio reconstructions with unprompted ASR.
Shared 192-hidden MLP, seven epochs; no transcript, clean reference
or interference parameters provided at RX. On clean heldout examples,
mean reduction in speech-band log-spectrum MSE vs constant training
mean was 49.9% equal F1/F2, 45.0% leveled, 47.4% pitch, 54.6% hybrid,
69.1% SSB. At 0 dB AWGN every variant was worse than predicting the
constant training mean; QRM was worse still. All 0 dB AWGN restored
ASR scores were ~96% CER and even clean reconstructed SSB was poor.
This is a failed baseline, NOT evidence of a waveform ranking or
clean real-time speech recovery. The offline Griffin-Lim synthesis
does not represent production vocoder quality. Need stronger
noise-robust features/augmentation, larger natural/real diversity
and pitch-aware causal speech synthesis, then evaluate machine
reconstruction with same holds and no model hallucinations of calls.
Results/checkpoint/rendered audio: demo/cantus/dual-probe-v1.
All 27 unit tests passed including checkpoint provenance; actual
Kitten Bruno renders of all four modes passed. Prior DSP, QRM, ridge,
cancel signatures unchanged. No hardware transmission.

### 2026-12-27 — speech-likeness vs weak-signal copy and hierarchical TX

Latest 28 peak-power Kitten Bruno trials (236 cumulative): equal F1/F2
0/6 clean vs 5/5 single-tone QRM exact; leveled F1/F2 4/15 clean
vs 7/12 single-tone QRM; hybrid exact 4/4 clean vs 2/4 single-tone
QRM. Compressed SSB clean exact 5/5 and one of two single-tone QRM
trials exact (7/10 edit-based correct characters aggregate). Tiny
unmatched-call samples do not establish ranking reversal. This suggests
natural speech texture and robust sparse phonetic trajectories should
be measured independently. **Noise crossover** selects a randomized
balanced 30-trial matrix (two per cell), clean/0 dB AWGN/0 dB single-tone
QRM, raw equal, level, hybrid, SSB and compressed SSB; settings editable.
Optional three-category speech-likeness on each trial, stored independently
of objective copy and repeats, no rating required. Results show count of
"mostly speech" among rated trials, with individual ratings and full
counts exported. Old records are not retroactively rated. Three guided
cross-channel factorial campaigns added.

`layer_tx.py`: hierarchical waveform with ORIGINAL equal-power F1/F2
base (not leveled), plus two RMS texture mix levels or peak-budgeted
texture. All components use same receiver passband; only transmitter changes.
The 10%, 25% ratios refer to component RMS power fractions before summing,
not a literal fraction of final coherent RF power. The third arm gates
speech texture by short-term peak headroom and solves the positive
quadratic for a post-mask waveform peak no more than 0.5 dB above the
base peak. It attenuates enhancement only; base waveform unchanged before
common PEP normalization. Offline whole-utterance normalization and peak
constraint; a streaming causal replacement remains necessary.

24 cached KittenTTS Bella/Jasper source clips, no receiver processing,
`demo/cantus/layer-v1/results.json` (72 measurements):
| Variant | Median texture component fraction | Median base loss at same PEP | Max base loss | Median OBW99 |
|---|---:|---:|---:|---:|
| layer10 | 10% | 3.316 dB | 4.325 dB | 1886 Hz |
| layer25 | 25% | 5.512 dB | 6.992 dB | 1999 Hz |
| peak budget | 4.6% | 0.500 dB | 0.500 dB | 1903 Hz |

This measures component power and PEP, not listening intelligibility.
Small average overlay power can substantially reduce baseline carrier
SNR under peak normalization; the headroom version preserves about
89% base RF power vs base alone. The speech texture may still be too
weak to improve clean copy. **Layered fallback** preset compares all
three layers, raw equal base and earlier hybrid with clean / 0 dB
AWGN / single-tone QRM. No active RX cancellation. All 30 regression
tests passed, including layer provenance, optional rating, actual Kitten
renders. Existing DSP and variant signatures retained; all 236 prior
responses preserved byte-for-byte. No temporary RF or training tasks.

### 2026-12-27 — dual-purpose coded texture (acoustic side cues)

The latest human reversal session: raw equal F1/F2 clean 1/11 edit-based
correct characters (2 trials), hybrid 15/15 (3 exact); 0 dB AWGN equal
10/16 (3), hybrid 0/21 (4). Calls unmatched, small sample, but useful
motivation for a hierarchy. Explicit acoustic cues should assist the
neural decoder WITHOUT making the human fallback unusable.

`coded_texture.py`: four public, differently shaped 64 ms pseudo-noise
codewords within 80 ms speech blocks: voiced/sonorant, transient or
onset, low unvoiced, high unvoiced. Acoustic heuristics, not actual
phoneme identities/transcript. Nominal upper rate 25 bps; fewer active
slots. Normal texture combines 60% coded, 40% natural residual component
power. Fixed global threshold was calibrated on four call texts (2 TTS
voices), then evaluated on six disjoint call texts (same two voices).
V1 continuous 0.5 dB budget: 178/384 correctly detected cues clean,
20/384 +10 dB AWGN, 0/384 0 dB AWGN. Unbudgeted 15% enhancement
cost median 4.06 dB base power, no 0 dB AWGN cues. CFO 15 Hz broke
V1's single template. Negative result, not a robust continuous data path.

`coded_event.py`: select non-voiced/onset events, allocate pulse energy
in local RF headroom, preserve equal F1/F2; exact post-mask PEP budget
0.5 dB (offline). Natural residual remains, burst itself also functions
as speech-like texture. Real audio causal template bank +/-15, 0 Hz;
6 ms bounded peak lookahead; 64 ms symbol, no given burst start or label,
soft evidence, threshold independently calibrated (0.36) on the same
distinct call split, erasures permitted. 12 heldout utterances, 162
transmitted events (3.25 events/s, nominal 6.5 bit/s before erasures),
median coded component power fraction 14.1%, median base loss 0.5 dB.
| Condition | Correct / sent | Accepted | Precision |
|--|--:|--:|--:|
| Clean | 143/162 | 153 | 93% |
| +15 AWGN | 143/162 | 155 | 92% |
| +10 AWGN | 137/162 | 143 | 96% |
| +5 AWGN | 128/162 | 131 | 98% |
| 0 AWGN | 48/162 | 49 | 98% |
| 0 QRM1 | 42/162 | 44 | 95% |
| +10 AWGN with +15 Hz CFO | 140/162 | 145 | 97% |
Uncoded negative control false detections: 54 over all 7 conditions
(e.g. 1 at 0 dB AWGN and 2 at 0 dB QRM1, over ~50 s per condition).
A mode-aware receiver must not blindly treat uncoded signals as coded
mode; no framing, FEC or CRC yet. Coarse classification correctness
means transmitted heuristic class, not validated phoneme identity.
Streaming real-input incremental receiver matched batch event decisions
on a heldout clean utterance; measured CPU RTF .195 for 10 ms blocks,
receiver code output after 64+6 ms (plus TX 80 ms block buffering and
other modem/vocoder latency). Offline TX headroom budgeting uses future
peak constraint; live encoder remains to be implemented. Raw listener
benefit is untested.

`coded_neural_probe.py`: trained small mode-specific MLP on 24 real
LibriSpeech speakers on clean, +10/+5/0 AWGN and 0 QRM1, actual
detected cue scores and randomly erased cue inputs. Causal past-frame
spectral context with 16 ms centered STFT lookahead, 100 ms delayed
cue frame alignment; no future cue before available_at. Heldout 12
Kitten TTS clips, 5000 frames per condition. Same received audio and
same model weights evaluated with actual cues, all-zero cue features,
and fixed permutation of 4 evidence channels preserving event timing.
On cue-supported frames, spectrum MSE decreased by 1.56% clean,
6.12% +10, 6.48% +5, 6.01% 0 AWGN, 9.67% 0 QRM1. At 0 dB cue
coverage only 8.0% AWGN and 5.6% QRM1, aggregate loss gains ~0.3%.
Actual cues were better than scrambled in all five conditions, but
most of the improvement may be from event timing/confidence and
small sample model; no speech synthesis, ASR or human listening test
of neural output, no generalization to unseen real speakers at test
proven. Recovered class is auxiliary conditioning not hard transcript.
Artifacts in demo/cantus/coded-texture-v1, coded-event-v1,
coded-neural-v1. 33 regression tests passed; prior mode signatures
preserved. New raw listening preset Coded texture compares coded
event/continuous and corresponding raw reference waveforms. Never
confound detector success with human intelligibility or clean speech
restoration.

### 2026-12-27 — Jasper coded-texture listening and causal acoustic/Vocos pilot

300 cumulative responses. First 14-trial Jasper coded-texture session at
peak reference: equal F1/F2 clean 0/5, AWGN0 1/5, QRM1 0/5 edit-based
characters; headroom texture 4/5, 0/6, 0/5; continuous coded texture
0/4, 3/5, 3/6; event-coded clean 6/6 exact, QRM1 1/5, no AWGN arm yet;
unbudgeted 15% coded texture 0/5, 0/6, 0/5. One sample per cell,
not a ranking; Jasper vs prior Bruno should not be pooled automatically.
Three new guided campaigns compare event-coded to equal, layer_peak,
and code_peak across clean, 0 dB AWGN, 0 dB single-tone QRM. Older
campaign entries remain saved; 64-entry active cap means last three
old streaming campaigns are currently outside the active queue.

`coded_vocos_probe.py`: actual local cached Vocos mel-24k speech vocoder
(no download), causal 2-layer GRU acoustic predictor using past spectral
context and the 100 ms delayed real cue frames. 32 real LibriSpeech
speakers, clean/+10/+5/0 dB AWGN/0 QRM1, cue dropout, eight training
epochs. Native 100-band 24 kHz mel targets aligned by frame time.
12 held-out Kitten utterances, 6 rendered for fixed unprompted Whisper
comparison; same receiver audio/model weights with cues and erasures.
Native mel copy-synthesis control got .25 character error rate, 0/6
blank. Learned Vocos with cues got .98 clean, 1.00 +5 AWGN,
1.00 0 AWGN and .97 0 QRM1 CER; erased .99/.99/.99/.99.
Raw event 1.09/1.01/1.14/1.00. No convincing ASR gain; do not deploy as
speech recovery. This is a failed baseline despite native vocoder working.
Native vocoder offline batched CPU RTF median .0107; not latency.
Cues reduce supported-frame mel MSE only .2–.5%, negligible overall.
Small dataset, real-to-TTS transfer and simplistic loss/architecture;
vocoder noncausal. Artifacts and audio in demo/cantus/coded-vocos-v1.
Next: stronger domain-matched data and representation learning with
phonetic/voicing/pitch supervision or code latent target and independent
held-out speakers. Consider structured cues with richer discriminative
information, not merely broad classes. Continue raw human tests,
especially event-coded AWGN; do not burden listener with futile model
outputs. No RF activity or new persistent server.
