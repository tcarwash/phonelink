# Opt-in PC speaker profiles / portable voice packs

Proposed architecture, **not yet genuine voice cloning**.

## Voice identity is independent from transmitted speech

```
mic audio -> [acoustic-content tokenizer] -> (content tokens, time/f0/energy)
                                              | HF data link
                                              v
Radio transport (Data2G session header / KISS FROM callsign, not vocoder)
            -> identify sender by CALLSIGN
                      |
PC receiver -> callsign-keyed opt-in voice registry/cache (off-band)
            -> speaker-conditioned renderer -> reconstructed speech

K6 receiver -> embedded generic LPC/formant renderer
            (no voice-pack download, small fixed codebook only)
```

**No callsign, voice profile ID, speaker embedding, or voice model weights
inside the vocoder bitstream.** Radio/session-layer callsign identification
(e.g. Data2G's `BCAST OPEN PHONELINK FROM <call>`) provides a lookup key.
A PC can optionally fetch a user-approved, signed voice profile *out of band*
via its own secure network connection. The K6 simply renders a generic voice.
Caller identity is metadata rather than the acoustic payload, and a claimed
callsign is not proof of the sender's identity.

**This requires disentanglement:** an LPC/spectral token stream inherently
contains voice identity and channel artifacts. Swapping a voice profile on
those tokens will not magically sound like a chosen person. Train the
PC-quality encoder to normalize content units against a speaker style vector
or learn a factorized semantic/acoustic representation with a separate
speaker-conditioned synthesizer. Treat speaker identity as an explicit
conditioning variable, not a property inferred from callsign strings.

## A proposed downloadable package

- `profile_id`: stable opaque identifier, decoupled from callsign.
- `speaker_callsign`: optional asserted display association, not proof.
- `model_family`, `model_revision`: runtime compatibility negotiation.
- `digest`: SHA256 of all included model and reference files.
- `publisher_public_key`: an independently confirmed signing identity.
- `signature`: authenticates manifest + digests; a callsign alone doesn't.
- `language`, `available_profiles`, `size`, `expires`: packaging and cache.
- `permissions`: **opt-in** for arbitrary-message playback, redistribution,
  expiration/revocation and permitted use; human confirmation of voice
  ownership/permission must be done outside the software.
- `source`: explicitly specified URL / directory under operator control.

Default workflow: the operator explicitly opts to publish their voice pack;
recipient explicitly opts to download/install it. Never auto-clone from
ambient QSOs or infer consent from an over-the-air callsign. Provide visible
indication on PC when a synthetic/cloned voice is being used, and an immediate
way to switch to a generic voice or delete local cached profiles. Restrict
voice pack rendering to authorized uses, since reusable voices can impersonate
a speaker in content they never said.

Do not run downloaded code or deserialize arbitrary pickle data; only load
audited model tensors and verified data with bounded sizes. A profile hash is
an integrity check, **not** authorization. Authenticity requires signature
verification against a trusted identity and user choice.

## What the first prototype does

`phonelink/voice_profiles.py` accepts only example local eSpeak-NG presets
with a manifest. Those represent two synthetic voices (no real ham's
likeness) and can already be selected by PC decoding:

```sh
PYTHONPATH=. python3 -m phonelink.cli decode -i demo/cq.pl \
  -o demo/cq-voice-b.wav \
  --voice-pack examples/voicepacks/synthetic-feminine.json
```

There is no Internet registry, audio voice-clone model, profile signatures,
consented real-person voice pack or working speaker-conditioned *acoustic*
decoder yet. A future branch should evaluate speaker embeddings and
natural-sounding speech synthesis on PC, and test whether listener
recognition and accent fidelity survive the content/identity split.

## Experiments

1. Collect **opt-in** parallel read samples from volunteer hams, different
   microphones/channels, accent/background/noise; separate train/test by
   sentence and session.
2. Evaluate style preservation on identical content tokens with multiple
   consenting target voices. Measure identity similarity, intonation,
   accent/callsign intelligibility, latency and artifacts.
3. Test mismatch: unknown speakers, changing channel conditions, weak HF
   SNR, lost acoustic tokens, unavailable/expired voice packs.
4. Prefer on-PC neural synthesis for speaker identity, preserving a simple
   on-K6 generic output that does not depend on profile downloads.
