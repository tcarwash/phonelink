import numpy as np
import pytest

codec2ref = pytest.importorskip("phonelink.codec2ref")

pytestmark = pytest.mark.skipif(not codec2ref.available(),
                               reason="system libcodec2 missing")


def test_700c_parameters():
    c = codec2ref.Codec2700C()
    assert c.bits_per_frame == 28
    assert c.samples_per_frame == 320  # 40 ms at 8 kHz


def test_700c_silence_roundtrip_is_quiet():
    c = codec2ref.Codec2700C()
    pcm = (np.zeros(c.samples_per_frame * 4, dtype=np.int16)).tobytes()
    out = np.frombuffer(c.decode(c.encode(pcm)), dtype=np.int16)
    assert len(out) == c.samples_per_frame * 4
    assert np.abs(out).mean() < 500


def test_700c_tone_roundtrip_keeps_energy():
    c = codec2ref.Codec2700C()
    t = np.arange(c.samples_per_frame * 4) / 8000.0
    pcm = (8000 * np.sin(2 * np.pi * 200 * t)).astype(np.int16).tobytes()
    out = np.frombuffer(c.decode(c.encode(pcm)), dtype=np.int16).astype(float)
    assert np.abs(out).mean() > 500
