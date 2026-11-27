"""Tests for the optional SoundFile PCM WAV backend (no Torch dependency)."""
from __future__ import annotations

import sys
import types

import numpy as np
import pytest

# F5-TTS is optional: the core/CI install deliberately excludes its
# heavy audio runtime. Exercise these tests when SoundFile is installed.
sf = pytest.importorskip("soundfile")

from phonelink.f5_audio_compat import install_pcm_wav_backend, load_pcm_wav


@pytest.fixture
def fake_torch(monkeypatch):
    """The unit-test venv needs no ROCm packages or GPU."""
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(from_numpy=lambda arr: arr))


@pytest.mark.parametrize("channels", (1, 2))
def test_wav_tensor_layout_pcm_normalized_and_ranges(tmp_path, fake_torch, channels):
    sample_rate = 24000
    seconds = 0.2
    tt = np.arange(int(seconds * sample_rate)) / sample_rate
    mono = .25 * np.sin(2 * np.pi * 440 * tt)
    audio = mono if channels == 1 else np.stack((mono, mono / 2), axis=1)
    path = tmp_path / "reference.wav"
    sf.write(path, audio, sample_rate, subtype="PCM_16")

    got, rate = load_pcm_wav(path)
    assert rate == sample_rate
    assert got.dtype == np.float32
    assert got.shape == (channels, len(mono))
    assert np.max(np.abs(got)) <= .25 + 2e-4
    original, _ = sf.read(path, dtype="float32", always_2d=True)
    assert np.allclose(got, original.T)

    part, rate = load_pcm_wav(path, frame_offset=200, num_frames=100)
    assert part.shape == (channels, 100)
    assert rate == sample_rate
    assert np.array_equal(part, got[:, 200:300])
    channels_last, _ = load_pcm_wav(path, channels_first=False)
    assert channels_last.shape == (len(mono), channels)
    assert np.array_equal(channels_last, original)


def test_wav_rejects_formats_and_invalid_parameters(tmp_path, fake_torch):
    wav = tmp_path / "sample.wav"
    sf.write(wav, np.zeros(200), 24000, subtype="PCM_16")
    with pytest.raises(ValueError, match="PCM"):
        flt = tmp_path / "float.wav"
        sf.write(flt, np.zeros(200), 24000, subtype="FLOAT")
        load_pcm_wav(flt)
    with pytest.raises(ValueError, match="WAV"):
        load_pcm_wav(tmp_path / "some.mp3")
    with pytest.raises(ValueError, match="normalized"):
        load_pcm_wav(wav, normalize=False)
    with pytest.raises(ValueError, match="range"):
        load_pcm_wav(wav, frame_offset=-1)
    with pytest.raises(ValueError, match="unexpected"):
        load_pcm_wav(wav, backend="something")


def test_patch_changes_torchaudio_load_only_inside_f5_process(monkeypatch, fake_torch):
    original = lambda *args, **kwargs: None
    dummy = types.SimpleNamespace(load=original, save="original-save")
    monkeypatch.setitem(sys.modules, "torchaudio", dummy)
    install_pcm_wav_backend()
    assert dummy.load is load_pcm_wav
    assert dummy.save == "original-save"
