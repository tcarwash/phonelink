import numpy as np
import pytest

from phonelink import acoustic as a, acoustic_packed as p


@pytest.mark.parametrize("hop,rate", [(1, 900), (2, 450)])
def test_packed_acoustic_unit_roundtrip(hop, rate):
    t = np.arange(a.RATE)/a.RATE
    wav = 0.10*np.sin(2*np.pi*170*t)
    fs = a.analyze(wav)
    model = a.train(fs, size=16, seed=1)
    pkt = p.encode(fs, model, hop=hop)
    units, recovered_hop = p.unpack(pkt, model)
    assert recovered_hop == hop
    assert len(units) == len(fs.energy)
    assert len(pkt) == p.HEAD.size + ((len(fs.energy)//hop)*18+7)//8
    report = p.measure(pkt, model)
    assert report["source_bps"] == rate
    pcm = p.synthesize(pkt, model)
    assert len(pcm) == len(wav)
    assert np.isfinite(pcm).all()
    assert np.sqrt(np.mean(pcm**2)) > 1e-4


def test_odd_frame_count_padding():
    n = a.FRAME*51
    wav = .1*np.sin(np.arange(n)*2*np.pi*150/a.RATE)
    fs = a.analyze(wav)
    model = a.train(fs, size=8)
    pkt = p.encode(fs, model, hop=2)
    assert len(p.unpack(pkt, model)[0]) == 52


def test_wrong_codebook_tag():
    x = a.analyze(np.sin(np.arange(a.RATE)*.3)*.1)
    book = a.train(x, size=8)
    pkt = bytearray(p.encode(x, book))
    pkt[4] ^= 1
    with pytest.raises(ValueError, match="codebook"):
        p.unpack(bytes(pkt), book)


def test_large_codebook_not_supported():
    x = a.analyze(.1*np.sin(np.arange(a.RATE*2)*.3))
    book = a.train(x, size=65)
    with pytest.raises(ValueError, match="64"):
        p.encode(x, book)
