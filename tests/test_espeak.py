import wave
import pytest
from phonelink.espeak import Espeak


@pytest.fixture(scope="module")
def engine():
    try:
        return Espeak()
    except Exception:
        pytest.skip("eSpeak-NG library missing")


def test_synthesize(engine, tmp_path):
    phones = engine.phonemize("CQ CQ calling AG7SU")
    assert phones.isascii() and phones
    wavfile = tmp_path / "voice.wav"
    secs = engine.render_wav(phones, wavfile)
    assert secs > 1
    with wave.open(str(wavfile), "rb") as wf:
        assert wf.getframerate() == engine.sample_rate
        assert wf.getnchannels() == 1
        assert wf.getnframes() > engine.sample_rate


def test_direct_phonemes(engine):
    a = engine.render("hello world", is_phonemes=False)
    b = engine.render(engine.phonemize("hello world"))
    assert len(a) > 4000 and len(b) > 4000
    assert abs(len(a)-len(b)) < len(a)*0.8
