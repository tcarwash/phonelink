"""Cross-platform native audio I/O for the Phonelink Desktop PTT Client.

Automatically selects the best available native backend:
1. `sounddevice` (PortAudio) — native on Windows, macOS, and Linux when installed.
2. PipeWire / PulseAudio (`pactl` + `parecord` + `paplay`/`pacat`) — native on Linux
   desktops with zero extra pip dependencies and human-readable device names.

Supports both one-shot WAV capture/playback AND real-time chunked streaming:
- `NativeMicRecorder(..., on_pcm=cb)` streams live 40 ms 16 kHz mono int16 chunks.
- `NativeAudioPlayer` streams continuous gapless 16 kHz mono int16 PCM to the speaker.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import io
import shutil
import subprocess
import threading
import wave
from typing import Callable

import numpy as np

try:
    import sounddevice as _sd  # type: ignore
except Exception:
    _sd = None


@dataclass(frozen=True)
class AudioDevice:
    id: str           # backend identifier (PulseAudio name or sounddevice index str)
    label: str        # human-readable label for UI dropdown
    is_monitor: bool = False


def backend_name() -> str:
    if _sd is not None:
        return "sounddevice"
    if shutil.which("parecord") and shutil.which("paplay") and shutil.which("pactl"):
        return "pulseaudio"
    return "none"


def _pactl_parse(kind: str) -> list[AudioDevice]:
    """Parse `pactl list sources` or `pactl list sinks` into human-readable AudioDevices."""
    p = subprocess.run(["pactl", "list", kind], text=True, capture_output=True, check=False)
    if p.returncode != 0:
        return []
    devices: list[AudioDevice] = []
    cur_name: str | None = None
    cur_desc: str | None = None
    for raw in p.stdout.splitlines():
        line = raw.strip()
        if line.startswith(("Source #", "Sink #")):
            if cur_name:
                is_mon = cur_name.endswith(".monitor")
                devices.append(AudioDevice(cur_name, cur_desc or cur_name, is_monitor=is_mon))
            cur_name, cur_desc = None, None
        elif line.startswith("Name: "):
            cur_name = line[6:].strip()
        elif line.startswith("Description: "):
            cur_desc = line[13:].strip()
    if cur_name:
        is_mon = cur_name.endswith(".monitor")
        devices.append(AudioDevice(cur_name, cur_desc or cur_name, is_monitor=is_mon))
    return devices


def list_input_devices(*, include_monitors: bool = False) -> list[AudioDevice]:
    if _sd is not None:
        out = []
        for idx, info in enumerate(_sd.query_devices()):
            if info.get("max_input_channels", 0) > 0:
                out.append(AudioDevice(str(idx), f"{info['name']}"))
        return out
    devs = _pactl_parse("sources")
    if not include_monitors:
        non_mon = [d for d in devs if not d.is_monitor]
        if non_mon:
            return non_mon
    return devs


def list_output_devices() -> list[AudioDevice]:
    if _sd is not None:
        out = []
        for idx, info in enumerate(_sd.query_devices()):
            if info.get("max_output_channels", 0) > 0:
                out.append(AudioDevice(str(idx), f"{info['name']}"))
        return out
    return _pactl_parse("sinks")


def pcm16_to_wav_bytes(pcm: np.ndarray, sr: int = 16000) -> bytes:
    arr = np.asarray(pcm, dtype=np.int16).reshape(-1)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(arr.tobytes())
    return buf.getvalue()


class NativeMicRecorder:
    """Streams live 16 kHz mono int16 PCM from a chosen mic device with live VU & PCM callbacks."""

    def __init__(
        self,
        device_id: str | None = None,
        sample_rate: int = 16000,
        on_level: Callable[[float, float], None] | None = None,
        on_pcm: Callable[[np.ndarray], None] | None = None,
    ):
        self.device_id = device_id
        self.sample_rate = int(sample_rate)
        self.on_level = on_level
        self.on_pcm = on_pcm
        self._chunks: list[np.ndarray] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._sd_stream = None
        self._thread: threading.Thread | None = None
        self._recording = False

    def start(self, *, capture: bool = True) -> None:
        """Start streaming from the mic. If capture=False, only drives the live VU meter."""
        self.stop()
        self._stop.clear()
        with self._lock:
            self._chunks.clear()
        self._recording = capture

        if _sd is not None:
            dev_idx = int(self.device_id) if self.device_id is not None and self.device_id.isdigit() else None

            def cb(indata, frames, time_info, status):
                pcm = np.clip(np.round(indata[:, 0] * 32767.0), -32768, 32767).astype(np.int16)
                self._handle_chunk(pcm)

            self._sd_stream = _sd.InputStream(
                samplerate=self.sample_rate, channels=1, dtype="float32",
                blocksize=int(self.sample_rate * 0.04), device=dev_idx, callback=cb,
            )
            self._sd_stream.start()
            return

        if not shutil.which("parecord"):
            raise RuntimeError("No native audio capture backend found (install sounddevice or pulseaudio-utils)")
        cmd = [
            "parecord", "--raw", "--format=s16le", f"--rate={self.sample_rate}",
            "--channels=1", "--latency-msec=40",
        ]
        if self.device_id:
            cmd.append(f"--device={self.device_id}")
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def _handle_chunk(self, pcm: np.ndarray) -> None:
        if self._recording:
            chunk_copy = pcm.copy()
            with self._lock:
                self._chunks.append(chunk_copy)
            if self.on_pcm and len(chunk_copy):
                try:
                    self.on_pcm(chunk_copy)
                except Exception:
                    pass
        if self.on_level and len(pcm):
            f = pcm.astype(np.float32) / 32768.0
            rms = float(np.sqrt(np.mean(f * f)))
            peak = float(np.max(np.abs(f)))
            self.on_level(rms, peak)

    def _read_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        chunk_bytes = int(self.sample_rate * 0.04) * 2  # 40 ms
        while not self._stop.is_set():
            raw = self._proc.stdout.read(chunk_bytes)
            if not raw:
                break
            n = len(raw) - (len(raw) % 2)
            if n > 0:
                pcm = np.frombuffer(raw[:n], dtype=np.int16)
                self._handle_chunk(pcm)

    def stop(self) -> bytes:
        """Stop streaming and return captured 16 kHz mono WAV bytes."""
        self._stop.set()
        if self._sd_stream is not None:
            try:
                self._sd_stream.stop()
                self._sd_stream.close()
            except Exception:
                pass
            self._sd_stream = None
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None
        with self._lock:
            pcm = np.concatenate(self._chunks) if self._chunks else np.zeros(0, dtype=np.int16)
            self._chunks.clear()
        return pcm16_to_wav_bytes(pcm, self.sample_rate)


class NativeAudioPlayer:
    """Gapless streaming 16 kHz mono int16 speaker output (sounddevice or PipeWire/PulseAudio)."""

    def __init__(self, device_id: str | None = None, sample_rate: int = 16000, gain: float = 1.0):
        self.device_id = device_id
        self.sample_rate = int(sample_rate)
        self.gain = float(gain)
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._sd_stream = None
        self._buf = deque()
        self._buf_rem = np.zeros(0, dtype=np.int16)

    def set_gain(self, gain: float) -> None:
        with self._lock:
            self.gain = max(0.0, min(2.0, float(gain)))

    def set_device(self, device_id: str | None) -> None:
        with self._lock:
            if device_id != self.device_id:
                self.device_id = device_id
                self._close_unlocked()

    def _ensure_open_unlocked(self) -> None:
        if _sd is not None:
            if self._sd_stream is not None:
                return
            dev_idx = int(self.device_id) if self.device_id is not None and self.device_id.isdigit() else None

            def cb(outdata, frames, time_info, status):
                out = np.zeros(frames, dtype=np.int16)
                filled = 0
                with self._lock:
                    while filled < frames:
                        if len(self._buf_rem) == 0:
                            if not self._buf:
                                break
                            self._buf_rem = self._buf.popleft()
                        take = min(frames - filled, len(self._buf_rem))
                        out[filled:filled + take] = self._buf_rem[:take]
                        self._buf_rem = self._buf_rem[take:]
                        filled += take
                outdata[:, 0] = out

            self._sd_stream = _sd.OutputStream(
                samplerate=self.sample_rate, channels=1, dtype="int16",
                blocksize=int(self.sample_rate * 0.04), device=dev_idx, callback=cb,
            )
            self._sd_stream.start()
            return

        if self._proc is not None and self._proc.poll() is None:
            return
        pa_bin = shutil.which("pacat") or shutil.which("paplay")
        if not pa_bin:
            return
        if pa_bin.endswith("pacat"):
            cmd = [
                pa_bin, "--playback", "--raw", "--format=s16le",
                f"--rate={self.sample_rate}", "--channels=1", "--latency-msec=60",
            ]
        else:
            cmd = [
                pa_bin, "--raw", "--format=s16le",
                f"--rate={self.sample_rate}", "--channels=1",
            ]
        if self.device_id:
            cmd.append(f"--device={self.device_id}")
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def write(self, pcm_int16: np.ndarray) -> None:
        arr = np.asarray(pcm_int16, dtype=np.int16).reshape(-1)
        if len(arr) == 0:
            return
        with self._lock:
            if self.gain != 1.0:
                arr = np.clip(np.round(arr.astype(np.float32) * self.gain), -32768, 32767).astype(np.int16)
            self._ensure_open_unlocked()
            if self._sd_stream is not None:
                self._buf.append(arr.copy())
            elif self._proc is not None and self._proc.stdin is not None:
                try:
                    self._proc.stdin.write(arr.tobytes())
                    self._proc.stdin.flush()
                except OSError:
                    self._close_unlocked()

    def finish_utterance(self) -> None:
        """Let the current PulseAudio stream drain cleanly and release the sink when idle."""
        with self._lock:
            proc = self._proc
            self._proc = None
        if proc is not None:
            def _drain(p: subprocess.Popen):
                try:
                    if p.stdin:
                        p.stdin.close()
                    p.wait(timeout=15)
                except Exception:
                    try:
                        p.kill()
                    except Exception:
                        pass
            threading.Thread(target=_drain, args=(proc,), daemon=True).start()

    def _close_unlocked(self) -> None:
        if self._sd_stream is not None:
            try:
                self._sd_stream.stop()
                self._sd_stream.close()
            except Exception:
                pass
            self._sd_stream = None
        self._buf.clear()
        self._buf_rem = np.zeros(0, dtype=np.int16)
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.terminate()
            except Exception:
                pass
            self._proc = None

    def close(self) -> None:
        with self._lock:
            self._close_unlocked()


def play_wav_bytes(wav_bytes: bytes, device_id: str | None = None) -> None:
    """Non-blocking playback of WAV bytes on the chosen output speaker."""
    def _worker():
        if _sd is not None:
            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                sr = wf.getframerate()
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
            dev_idx = int(device_id) if device_id is not None and device_id.isdigit() else None
            _sd.play(pcm, sr, device=dev_idx)
            _sd.wait()
            return
        if shutil.which("paplay"):
            cmd = ["paplay"]
            if device_id:
                cmd.append(f"--device={device_id}")
            p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                p.communicate(wav_bytes, timeout=60)
            except Exception:
                p.kill()

    threading.Thread(target=_worker, daemon=True).start()
