# Reproducible RFSim experiment notes

Initial experiment pathway:

1. A known text phrase is phonemized and compressed.
2. A binary packet is BPSK differential phase-modulated, initially with
   rectangular pulse shapes and perfect known symbol boundaries.
3. `rfsim.apply_iq` applies modeled fading, multipath, Doppler, additive
   noise per burst at a selected SNR and seed.
4. The received complex samples pass through the actual differential phase
   demodulator. Optional (7,4) Hamming hard-decision FEC is decoded.
5. Compare exact packet payload and frame CRC, then calculate BER and PER.

These are **actual demodulated bit errors**, not RFSim's aggregate waveform
error metric; nevertheless the carrier/timing, interference and FEC models are
deliberately incomplete.

Use HF conditions `mpg`, `mpp`, `mpd`, `nvis-d`, and high-latitude
`hilat-*` as separate test cases. The synthetic profiles do not imply
performance in a particular geographic radio path. At 31.25 baud, a 27-byte
packet needs at least ~6.9 s without FEC, so the 2.89-second reference phrase
is **not realtime**. FEC rate increases airtime further.

## Priorities

1. Add differential carrier and sample-clock tracking, pulse shaping, preamble
   acquisition, and real demodulator framing without an oracle.
2. Add a robust soft-decision FEC and interleaver with controlled bandwidth.
3. Compare HF MFSK/FSK/PSK transport options with a genuine common RFSim
   impairment suite and codec-level speech reconstruction.
4. Report throughput/latency/talkspurt buffering and graceful speech loss.
5. Later compare acquired K6 radio/SDR capture profiles, never re-label
   synthetic results as field measurements.

## Voice quality and semantic accuracy

The primary failure measures are callsign and digit/number substitutions,
intelligibility (human listening or independent ASR), wrong phonemes, speaker
identity loss, listening effort and mouth-to-ear latency. BER/PER alone cannot
establish a good voice codec.

Keep source recordings and any speech model licensing/consent provenance
separate from Git by default. No remote uploading of private speech data.
