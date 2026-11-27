# Phonelink symbolic speech → Sotto-TTS: offline proof of concept

2026-11-27. **Experimental and text-oracle-derived. Not an operational radio codec.**

## Hypothesis

Transmit a sequence of explicit phonetic events rather than the acoustic
parameters that Sotto ordinarily transmits. The receiver, given *only* that
event sequence, uses Sotto-TTS's existing small speech-unit tables to generate
Sotto 1200 superframes and finally PCM. It can choose a robotic table or
the higher-quality diphone table **without changing the received bytes**.

This complements rather than replaces Sotto: Sotto's ordinary vocoder is
acoustic compression, Sotto-TTS ordinarily converts typed text into Sotto
superframes *before* RF transmission, whereas this path transmits phonemes
and performs the Sotto-TTS synthesis **after** reception.

## Implemented

- `phonelink/symbolic.py`: standalone, exact-byte, versioned wire protocol.
  Frozen phoneme inventory matches the 42 phones supported by Sotto-TTS, including
  PAU; no import of Sotto is needed to encode or parse it.
- `phonelink/sotto_adapter.py`: optional, **read-only integration** with an
  independently installed Sotto checkout, not vendored into Phonelink.
- `scripts/symbolic_sotto_demo.py`: reproducible `encode`, `decode`, and
  `roundtrip` commands. Decode accepts a `.pl2` file, external table choice,
  and a WAV output path. **It accepts no text.**
- `tests/test_symbolic.py` and `tests/test_sotto_adapter.py`: version isolation,
  serialization, dictionary/version rejection, CRC, missing frames, malformed
  events, and optional actual Sotto synthesis.

## Phonetic wire v2 (proof-of-concept)

Framing is exactly 13 bytes per packet: `PL`, **version 2**, flags
(START, END), 16-bit sequence, 16-bit utterance ID, one-byte payload length,
a 16-bit SHA-256-derived *different* phone-inventory tag, and CRC16-CCITT-FALSE.
The on-wire version 1 eSpeak phoneme protocol is not changed or compatible.

Each phonetic event is exactly 3 bytes:

| Byte | Field | Meaning |
|---|---|---|
| 0, bits 0–5 | Phoneme ID | Index 0–41 in fixed 42-phone ARPAbet-style inventory |
| 0, bits 6–7 | Stress | 0, 1, 2; code 3 invalid |
| 1 | Duration | Integer 1–255 units of 10 ms, quantized |
| 2 | Pitch | 0 = not specified, 1–255 = frequency **ratio** to receiver voice's median pitch, with 128 = 1.0, logarithmic 0.5–2.0 range |

Phone ID zero represents a pause, not a null syllable. Pauses have zero
stress and no pitch. The receiver interpolates pitch hints; missing pitch
uses the selected table's voice base pitch. No words, plaintext, callsigns,
speaker ID, voice embeddings, or microphone audio are included.

Payload is divided on three-byte event boundaries. Invalid CRCs, incompatible
dictionary versions, truncated events and bad symbols are rejected. A missing
middle packet becomes a pause erasure marker, **not** a claim to restore its
true duration. An absent last frame makes a message incomplete, even if the
preceding phonemes happen to sound like a complete phrase.

The packet format has a relatively heavy 13-byte header, no FEC, no modem
acquisition/clock recovery and no speaker authentication. Bitrate is measured
from **the actual serialized packets**.

## Reproduction

The local developer checkout used for the first test:

```sh
# Run from /storage5/dev/phonelink
git clone --depth 1 https://github.com/baitisj/sotto.git build/sotto-upstream
make -C build/sotto-upstream c37 -j4

uv pip install --python .venv/bin/python numpy scipy soundfile pesq pystoi pytest

.venv/bin/python scripts/symbolic_sotto_demo.py roundtrip \
    --text "Hello world. This is a test of phoneme radio." \
    --out demo/symbolic-sotto

# The receiver does not get the text and does not read it from the report.
.venv/bin/python scripts/symbolic_sotto_demo.py decode \
    -i demo/symbolic-sotto/message.pl2 \
    -o demo/symbolic-sotto/receiver-only.wav \
    --table diphone
```

`build/` and `demo/` are gitignored, including all upstream code, speech
samples and generated WAV files. Sotto is not modified. The external Sotto
checkout must be selected explicitly if it is elsewhere: `--sotto-root PATH`.

## First experiment: 3.25-second phrase

Known text: `Hello world. This is a test of phoneme radio.`

| Measure | Result |
|---|---:|
| Phoneme events | 33 |
| Phoneme event payload | 99 bytes (243.69 bps) |
| Packets | 2 |
| Packet overhead | 26 bytes |
| Serialized Phonelink transport | **125 bytes, 307.69 bps** |
| Sotto-TTS direct acoustic superframes | **486 bytes, 1200 bps** |
| Exact event recovery | Yes, 33/33 |
| Sotto-TTS robot renderer output | 3.28 s WAV, 82 internal acoustic superframes |
| Sotto-TTS diphone renderer output | 3.28 s WAV, 82 internal acoustic superframes |

With `faster-whisper base.en` (local, CPU) on the generated WAVs, the
direct Sotto-TTS baseline and the Phonelink diphone path were both
transcribed as: `Hello world, this is a test of funny radio.`
The robotic Phonelink version gave
`Hello world, this is a test of funding radio.`

**Interpretation:** The serialized Phonelink stream is 3.9x smaller than
Sotto-TTS's acoustic frame stream *for this text-derived demonstration*,
including Phonelink's 13-byte-per-packet framing. At 62.5 bits/s of actual
payload throughput, 1,000 bits would require at least **16 seconds** on air,
for a 3.25-second sentence, before FEC, sync and PHY overhead. The example
is not real-time on such a slow link.
The transcriptions were not verbatim to the intended sentence even for
Sotto-TTS's original reference. ASR is an imperfect listening proxy;
human intelligibility, sound quality, voice preservation and error robustness
remain unmeasured. The number is **not** a live speech bitrate demonstration
because the sender starts from known text and obtains perfect oracle phonemes.

## Additional test: callsigns and questions

All three sample sentences survived the 3-byte-event v2 serialization with
100% exact event recovery. These numbers count packet framing but **exclude**
FEC and modem overhead:

| Test utterance | Events | Symbolic payload | Total wire | Wire rate | Sotto-TTS acoustic baseline |
|---|---:|---:|---:|---:|---:|
| Hello world / phoneme radio | 33 | 99 B | 125 B | 307.69 bps | 486 B |
| CQ CQ / AG7SU / five nine | 66 | 198 B | 250 B | 290.28 bps | 1,056 B |
| Is the repeater on the air tonight? | 23 | 69 B | 95 B | 370.73 bps | 306 B |

For the radio example, local faster-whisper base.en returned:

- Direct Sotto-TTS: `CQ, CQ. This is Alpha Golf 7 Sierra uniform. You're signaling 5-9.`
- Phonelink diphone: `CQ, CQ. This is alpha, alpha 7 CR uniform. You're significantly 5'9.`
- Phonelink robot: `CQ, CQ. This is Elsa, 12, 7, Sierra, uniform. Your signal is 5-9.`

**Callsigs are an important regression, not a success:** direct Sotto-TTS has
special **whole-word NATO alphabet units**; Phonelink v2 does not transmit
word boundaries or word identity, and our receiver consequently cannot splice
in those units. A future *explicit* token for selected radio words, or compact
word-boundary/word-class hints, could fix that without reverting to general
text transmission. Don't silently guess that a phoneme sequence is a callsign.

For the question, base.en read direct Sotto-TTS as
`It's the repeater on the air tonight.` and Phonelink diphone as
`is the repeater on the air tonight.` Robotic synthesis was considerably
worse (`If the receiver on the air is a nice...`). ASR is only a noisy proxy
for human hearing, not a speech quality metric.

## Next questions

1. Controlled reference set with multiple speakers, ham callsigns, numbers,
   spontaneous hesitations and question intonation. Report errors and compute
   duration/quality/bps tradeoffs, not only one utterance.
2. Remove or selectively encode pitch events and duration precision;
   current 3-byte per-phone design targets **correctness over minimal size**.
3. Compare manually verified phonetic alignments to an automatic
   **speech→phoneme** recognizer operating on real microphone audio, with
   phoneme error rate and false substitutions measured separately.
4. In simulated packet loss, separately test missing-middle vs missing-final
   frames. Develop explicit resynchronization, FEC and useful concealment.
5. Investigate a C API to pass received phones/timing to Sotto-TTS without
   its text frontend. The Python adapter is **not** a proof that this will fit
   the K6's flash, RAM or execution budget.
6. Compare generic eSpeak, Sotto robot/diphone and an authorized opt-in neural
   personal voice renderer. F5-TTS training is not complete, and a generic
   TTS interface does not automatically accept phoneme/timing packets.

No hardware radio was accessed, keyed or flashed.
