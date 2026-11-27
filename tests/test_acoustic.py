import numpy as np
import pytest

from phonelink.acoustic import (
    RATE, FRAME, Codebook, analyze, train, encode, unpack, synthesize,
    save_wav, read_wav, measure,
)


def fixture_audio():
    t = np.arange(RATE) / RATE
    voiced = .10 * np.sin(2*np.pi*180*t[:RATE//2])
    rng = np.random.default_rng(99)
    noise = .035*rng.standard_normal(RATE//4)
    return np.r_[voiced, noise, np.zeros(RATE//4)]


def test_non_neural_audio_units_roundtrip(tmp_path):
    original = fixture_audio()
    features = analyze(original)
    assert features.frames == 50
    assert (features.pitch_period > 0).sum() > 3
    assert (features.energy == 0).sum() > 5
    codebook = train(features, size=8)
    codebook.save(tmp_path / "model.npz")
    model2 = Codebook.load(tmp_path / "model.npz")
    packed = encode(features, codebook)
    assert packed == encode(features, model2)
    assert len(packed) == 12+50*3
    units = unpack(packed, model2)
    assert units.shape == (50, 3)
    rebuilt = synthesize(packed, model2)
    assert len(rebuilt) == len(original)
    assert np.isfinite(rebuilt).all()
    assert np.sqrt(np.mean(rebuilt**2)) > 1e-4
    save_wav(tmp_path / "out.wav", rebuilt)
    assert len(read_wav(tmp_path / "out.wav")) == len(rebuilt)
    assert measure(packed, 50, codebook)["source_bitrate_bps"] == 1200


def test_dictionary_mismatch():
    a = fixture_audio()
    fs = analyze(a)
    a_model = train(fs, size=8, seed=1)
    b_model = train(fs, size=8, seed=2)
    if a_model.tag != b_model.tag:
        with pytest.raises(ValueError, match="dictionary"):
            unpack(encode(fs, a_model), b_model)


def test_bad_packed_payload():
    fs = analyze(fixture_audio())
    book = train(fs, size=8)
    enc = encode(fs, book)
    with pytest.raises(ValueError):
        unpack(enc[:-1], book)
    with pytest.raises(ValueError):
        unpack(b"BAD!" + enc[4:], book)


@pytest.mark.parametrize("bad", [[], [float("nan")], [[1., 2.]]])
def test_invalid_input(bad):
    with pytest.raises(ValueError):
        analyze(np.asarray(bad))


def test_small_training_set():
    fs = analyze(np.ones(160)*.1)
    with pytest.raises(ValueError):
        train(fs, size=10)
