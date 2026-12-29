"""Contender C: low-rate quantized FARGAN-feature codec for buffered PL4 speech.

Pipeline: speech -> 20 FARGAN/LPCNet features per 10 ms (RADE's
``lpcnet_demo -features``) -> encoder -> FSQ latents at 25 or 12.5 Hz ->
PL4/Data2G -> bidirectional decoder with erasure flags -> 20 features ->
FARGAN (RADE's ``lpcnet_demo -fargan-synthesis``) -> speech.

No text, phonemes or ASR anywhere in the path. The decoder is
non-causal (it sees the whole buffered utterance) and is trained to fill
erased latent spans, so a lost packet becomes plausible-sounding speech
that is *marked* as reconstructed rather than silence.

``features`` has no torch dependency; ``model`` needs torch (the ROCm
venv at ~/.local/share/phonelink/f5-venv on tyler-ldesktop).
"""
