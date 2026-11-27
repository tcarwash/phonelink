"""Minimal synchronous eSpeak-NG ctypes bridge: no Python TTS dependencies.

eSpeak-NG is an external, separately licensed runtime requirement. This is
strictly an offline prototype and NOT a production-quality voice codec.
"""
from __future__ import annotations

import ctypes as C
import ctypes.util
import wave
from pathlib import Path


class EspeakError(RuntimeError):
    pass


class Espeak:
    """Process-global eSpeak engine. Use sequentially, not across threads."""

    def __init__(self, voice: str = "en-us", rate: int = 165):
        name = ctypes.util.find_library("espeak-ng") or "libespeak-ng.so.1"
        try:
            lib = C.CDLL(name)
        except OSError as e:
            raise EspeakError("Install libespeak-ng and espeak-ng-data") from e
        self.lib = lib
        lib.espeak_Initialize.argtypes = [C.c_int, C.c_int, C.c_char_p, C.c_int]
        lib.espeak_Initialize.restype = C.c_int
        # AUDIO_OUTPUT_RETRIEVAL = 1 (PCM delivered synchronously to callback)
        self.sample_rate = lib.espeak_Initialize(1, 0, None, 0)
        if self.sample_rate <= 0:
            raise EspeakError("eSpeak-NG initialization failed; check its data directory")

        lib.espeak_SetVoiceByName.argtypes = [C.c_char_p]
        lib.espeak_SetVoiceByName.restype = C.c_int
        if lib.espeak_SetVoiceByName(voice.encode("ascii")) != 0:
            raise EspeakError(f"eSpeak-NG voice not found: {voice}")

        lib.espeak_SetParameter.argtypes = [C.c_int, C.c_int, C.c_int]
        lib.espeak_SetParameter.restype = C.c_int
        lib.espeak_SetParameter(1, rate, 0)  # espeakRATE

        lib.espeak_TextToPhonemes.argtypes = [C.POINTER(C.c_void_p), C.c_int, C.c_int]
        lib.espeak_TextToPhonemes.restype = C.c_char_p

        self._cbtype = C.CFUNCTYPE(C.c_int, C.POINTER(C.c_short), C.c_int, C.c_void_p)
        self._chunks: list[bytes] = []

        @self._cbtype
        def callback(wav, samples, _events):
            if samples > 0 and bool(wav):
                self._chunks.append(C.string_at(wav, samples * 2))
            return 0

        self._callback = callback  # keep callback alive!
        lib.espeak_SetSynthCallback.argtypes = [self._cbtype]
        lib.espeak_SetSynthCallback.restype = C.c_int
        lib.espeak_SetSynthCallback(self._callback)
        lib.espeak_Synth.argtypes = [
            C.c_void_p, C.c_size_t, C.c_uint, C.c_int,
            C.c_uint, C.c_uint, C.c_void_p, C.c_void_p,
        ]
        lib.espeak_Synth.restype = C.c_int
        lib.espeak_Synchronize.argtypes = []
        lib.espeak_Synchronize.restype = C.c_int

    def phonemize(self, text: str) -> str:
        if not text.strip():
            return ""
        raw = text.encode("utf-8")
        buffer = C.create_string_buffer(raw)
        cursor = C.c_void_p(C.addressof(buffer))
        segments: list[bytes] = []
        # On supported versions, processing the full input sets cursor to NULL;
        # long utterances can require multiple iterations.
        for _ in range(max(1, len(raw) + 1)):
            piece = self.lib.espeak_TextToPhonemes(C.byref(cursor), 1, 0)
            if piece:
                segments.append(piece)
            if not cursor.value:
                break
        else:
            raise EspeakError("eSpeak phonemizer failed to terminate")
        return b" ".join(segments).decode("ascii")

    def render(self, content: str, *, is_phonemes: bool = True) -> bytes:
        self._chunks = []
        if not content.strip():
            return b""
        # Wrapped [[...]] is essential: the flag by itself does not select
        # literal phoneme rendering correctly with all eSpeak-NG versions.
        value = f"[[{content}]]" if is_phonemes else content
        data = value.encode("utf-8")
        buf = C.create_string_buffer(data)
        flags = 0x101 if is_phonemes else 1  # espeakPHONEMES | UTF8
        rc = self.lib.espeak_Synth(C.addressof(buf), len(data) + 1, 0, 0, 0, flags, None, None)
        if rc or self.lib.espeak_Synchronize():
            raise EspeakError(f"eSpeak synthesis failed (code {rc})")
        return b"".join(self._chunks)

    def render_wav(self, content: str, output: str | Path, *, is_phonemes: bool = True) -> float:
        pcm = self.render(content, is_phonemes=is_phonemes)
        with wave.open(str(output), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(self.sample_rate)
            stream.writeframes(pcm)
        return len(pcm) / 2 / self.sample_rate
