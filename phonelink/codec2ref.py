"""Codec2 external reference (700C) via system libcodec2, no bundling.

Roadmap step 1 baseline: an existing low-rate parametric codec run through
the channel as the floor to beat. Codec2 is LGPL, so it is used here as an
external reference only -- never vendored into the repo. Requires the system
``libcodec2`` (e.g. Debian ``libcodec2-dev``); import fails cleanly without it.

700C: 28 bits per 40 ms frame = 700 bps source rate (before any framing).
API: 8 kHz 16-bit mono PCM in, same out.
"""
from __future__ import annotations

import ctypes
from pathlib import Path

MODE_700C = 8
BPS_700C = 700.0
FRAME_MS = 40

_lib = None
_lib_error: str | None = None


def _load():
    global _lib, _lib_error
    if _lib is not None or _lib_error is not None:
        return _lib
    for name in ("libcodec2.so.1.2", "libcodec2.so"):
        try:
            lib = ctypes.CDLL(name)
        except OSError:
            continue
        lib.codec2_create.restype = ctypes.c_void_p
        lib.codec2_create.argtypes = [ctypes.c_int]
        lib.codec2_destroy.argtypes = [ctypes.c_void_p]
        lib.codec2_samples_per_frame.restype = ctypes.c_int
        lib.codec2_samples_per_frame.argtypes = [ctypes.c_void_p]
        lib.codec2_bits_per_frame.restype = ctypes.c_int
        lib.codec2_bits_per_frame.argtypes = [ctypes.c_void_p]
        lib.codec2_encode.argtypes = [ctypes.c_void_p,
                                        ctypes.POINTER(ctypes.c_ubyte),
                                        ctypes.POINTER(ctypes.c_short)]
        lib.codec2_decode.argtypes = [ctypes.c_void_p,
                                        ctypes.POINTER(ctypes.c_short),
                                        ctypes.POINTER(ctypes.c_ubyte)]
        _lib = lib
        return lib
    _lib_error = "libcodec2 not found (need system libcodec2, e.g. libcodec2-dev)"
    return None


def available() -> bool:
    return _load() is not None


def require():
    lib = _load()
    if lib is None:
        raise RuntimeError(_lib_error)
    return lib


class Codec2700C:
    """One encoder/decoder pair. Not thread-safe; make one per worker."""

    def __init__(self):
        lib = require()
        self._lib = lib
        self._enc = lib.codec2_create(MODE_700C)
        self._dec = lib.codec2_create(MODE_700C)
        if not self._enc or not self._dec:
            raise RuntimeError("codec2_create(700C) failed")
        self.samples_per_frame = int(lib.codec2_samples_per_frame(self._enc))
        self.bits_per_frame = int(lib.codec2_bits_per_frame(self._enc))
        self.bytes_per_frame = (self.bits_per_frame + 7) // 8

    def __del__(self):
        try:
            if getattr(self, "_enc", None):
                self._lib.codec2_destroy(self._enc)
            if getattr(self, "_dec", None):
                self._lib.codec2_destroy(self._dec)
        except Exception:
            pass

    def encode(self, pcm16: bytes) -> bytes:
        """8 kHz s16le PCM -> packed 700C frames (last partial frame dropped)."""
        import numpy as np

        spf = self.samples_per_frame
        bpf = self.bytes_per_frame
        n = (len(pcm16) // 2) // spf
        out = bytearray()
        speech = (ctypes.c_short * spf)()
        bits = (ctypes.c_ubyte * bpf)()
        for i in range(n):
            frame = np.frombuffer(pcm16, dtype=np.int16, count=spf, offset=i * spf * 2)
            ctypes.memmove(speech, frame.tobytes(), spf * 2)
            self._lib.codec2_encode(self._enc, bits, speech)
            out += bytes(bits)
        return bytes(out)

    def decode(self, frames: bytes) -> bytes:
        """Packed 700C frames -> 8 kHz s16le PCM. Short tail is zero-padded."""
        bpf = self.bytes_per_frame
        spf = self.samples_per_frame
        n = len(frames) // bpf
        out = bytearray()
        speech = (ctypes.c_short * spf)()
        bits = (ctypes.c_ubyte * bpf)()
        for i in range(n):
            ctypes.memmove(bits, frames[i * bpf:(i + 1) * bpf], bpf)
            self._lib.codec2_decode(self._dec, speech, bits)
            out += bytes(speech)
        return bytes(out)


def pcm_wav_to_s16(path: Path, lead_silence_s: float = 0.0) -> tuple[bytes, int]:
    """Any sox-readable audio -> 8 kHz mono s16 bytes. Returns (pcm, rate)."""
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "in.s16"
        subprocess.run(["sox", str(path), "-r", "8000", "-c", "1", "-b", "16",
                        "-e", "signed-integer", "-t", "raw", str(raw)],
                       check=True, capture_output=True)
        pcm = raw.read_bytes()
    if lead_silence_s:
        pcm = b"\x00" * int(8000 * lead_silence_s) * 2 + pcm
    return pcm, 8000


def s16_to_wav(pcm: bytes, path: Path, rate: int = 8000) -> None:
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "out.s16"
        raw.write_bytes(pcm)
        subprocess.run(["sox", "-t", "raw", "-r", str(rate), "-c", "1",
                        "-b", "16", "-e", "signed-integer", str(raw),
                        str(path)], check=True, capture_output=True)
