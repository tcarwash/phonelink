# Phonelink wire protocol v1 (experimental)

The byte-oriented transport is independent of modem and radio band.

## Frame

All integer fields are network-endian, no padding:

| Bytes | Field |
|---|---|
| 0..1 | Magic: ASCII `PL` |
| 2 | Protocol version = 1 |
| 3 | Flags: bit0 START, bit1 END |
| 4..5 | 16-bit per-utterance sequence number |
| 6..7 | 16-bit utterance ID |
| 8 | Payload length in bytes (0..255; actual sender always nonempty) |
| 9..10 | Lower 16-bit dictionary tag (SHA256 of canonical JSON list, **first two bytes**) |
| 11..(11+len-1) | Encoded phoneme bytes |
| last 2 | CRC16-CCITT-FALSE (init FFFF, polynomial 1021) |

Total overhead: **13 bytes per packet**. The CRC covers header + payload.

Phoneme bytes are 1..254 indexing the frozen versioned dictionary, and
`0 <byte>` is a literal ASCII fallback. Number 255 is reserved. On decode,
unknown token IDs, mismatched codebook, bad CRC and truncated escapes are
rejected; corrupted/missing frames create an explicit gap and incomplete
utterance instead of silently concatenating adjacent speech.

**Important:** packet framing/synchronization is still the modem's job. This
parser can scan concatenated valid frames and recover from some corruption,
but is not a secure streaming protocol and is not robust to every false
header/payload pattern. For a real streaming receiver, impose resource limits,
timeout partial frames, bind senders and protect against replay.

This is currently ASCII representation of eSpeak phonemes, including stress
notation, not universal IPA nor original microphone timing. Speech duration
and pitch are chosen by the receiving synthesizer; there are no prosody
fields yet.

## Ideas for v2

- Explicit token type (phoneme, raw acoustic unit, speaker, time/pitch, control)
  and incremental 20-100 ms segments for PTT streaming.
- Callsign literal field with original characters and separate phonetic
  presentation. Unknown callsigns/numbers must not be silently 'corrected'.
- Sync words, selective FEC, interleaver, loss concealment, resync/repetition.
- Compact HF frame header (13 bytes dominates short callsigns), seq window,
  session ID, and independent codebook negotiation to avoid a hard mismatch.
- Latency budget and hard realtime under codec CPU constraints; source
  prosody quantized into coarse confidence/energy/F0 events.
