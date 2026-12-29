import itertools
import random

import numpy as np
import pytest

from phonelink import acoustic as a, acoustic_packed as p, pav2f, pl4, rs_erasure as rs


# --- Reed-Solomon erasure code ---------------------------------------------

def _random_packets(k, seed=1, lo=1, hi=40):
    rng = random.Random(seed)
    return [bytes(rng.randrange(256) for _ in range(rng.randint(lo, hi))) for _ in range(k)]


def test_rs_recovers_every_erasure_pattern_up_to_m():
    k, m = 4, 3
    data = _random_packets(k)
    parity = rs.encode(data, m)
    length = len(parity[0])
    everything = {i: d for i, d in enumerate(data)} | {k + j: v for j, v in enumerate(parity)}
    for lost in itertools.combinations(range(k + m), m):
        kept = {i: v for i, v in everything.items() if i not in lost}
        rows = rs.recover(k, kept)
        for i in range(k):
            assert rows[i][:len(data[i])] == data[i]
            assert not rows[i][len(data[i]):].strip(b"\0")
            assert len(rows[i]) in (len(data[i]), length)


def test_rs_exact_bytes_with_padding():
    data = [b"\x01\x02\x03", b"\xff", b"\x00\x00\x07\x00"]
    parity = rs.encode(data, 2)
    rows = rs.recover(3, {1: data[1], 3: parity[0], 4: parity[1]})
    assert rows[0] == data[0].ljust(4, b"\0")
    assert rows[2] == data[2]


def test_rs_large_k():
    data = _random_packets(60, seed=5)
    parity = rs.encode(data, 20)
    received = {i: data[i] for i in range(60) if i % 3}            # lose 20 data
    received |= {60 + j: parity[j] for j in range(20)}
    rows = rs.recover(60, received)
    for i in range(60):
        assert rows[i][:len(data[i])] == data[i]


def test_rs_not_enough_packets():
    data = _random_packets(5)
    parity = rs.encode(data, 2)
    with pytest.raises(ValueError, match="need 5"):
        rs.recover(5, {0: data[0], 1: data[1], 5: parity[0], 6: parity[1]})


def test_rs_limits():
    with pytest.raises(ValueError):
        rs.encode([b"x"] * 250, 7)
    with pytest.raises(ValueError):
        rs.encode([], 1)
    assert rs.encode([b"x"], 0) == []


# --- PL4 framing -------------------------------------------------------------

def _units(n, bits=18):
    return [pl4.Unit((i * 7919) % (1 << bits), 1) for i in range(n)]


@pytest.mark.parametrize("bits", [8, 13, 18, 24])
def test_word_packing_roundtrip(bits):
    words = [u.word for u in _units(37, bits)]
    assert pl4.unpack_words(pl4.pack_words(words, bits), bits) == words


@pytest.mark.parametrize("mtu", [17, 24, 64, 200])
def test_packetize_respects_mtu_and_roundtrips(mtu):
    units = _units(150)
    pkts = pl4.packetize(units, bits=18, codec_id=1, codebook_tag=0xBEEF,
                         utterance=9, mtu=mtu, parity=0)
    assert all(len(x) <= mtu for x in pkts)
    u = pl4.reassemble(pkts, bits=18)
    assert u.complete and u.utterance == 9 and u.k == len(pkts)
    assert u.descriptor == pl4.Descriptor(1, 0xBEEF, 0, 150)
    words = [w for s in u.segments for w in s.words]
    assert words == [x.word for x in units]
    starts = [s.start_frame for s in u.segments]
    assert starts[0] == 0 and starts == sorted(starts)


def test_header_is_four_bytes_and_flags():
    pkts = pl4.packetize(_units(40), bits=18, codec_id=1, codebook_tag=1,
                         utterance=3, mtu=24, parity=2)
    heads = [pl4.parse(x)[0] for x in pkts]
    k = heads[0].k
    assert heads[0].flags & pl4.START
    assert heads[k - 1].flags & pl4.END
    assert all(h.flags == pl4.PARITY for h in heads[k:])
    assert [h.index for h in heads] == list(range(k + 2))


def test_missing_packet_is_reported_not_joined():
    pkts = pl4.packetize(_units(60), bits=18, codec_id=1, codebook_tag=1,
                         utterance=1, mtu=24, parity=0)
    k = len(pkts)
    u = pl4.reassemble([x for i, x in enumerate(pkts) if i != 2], bits=18)
    assert u.missing == (2,) and not u.complete
    assert u.descriptor is not None and u.k == k


def test_descriptor_survives_loss_of_first_packet():
    pkts = pl4.packetize(_units(60), bits=18, codec_id=2, codebook_tag=7,
                         utterance=1, mtu=24, parity=0)
    u = pl4.reassemble(pkts[1:], bits=18)
    assert u.descriptor == pl4.Descriptor(2, 7, 0, 60)


def test_parity_restores_lost_data_packets():
    units = _units(80)
    pkts = pl4.packetize(units, bits=18, codec_id=1, codebook_tag=1,
                         utterance=4, mtu=24, parity=3)
    k = pl4.parse(pkts[0])[0].k
    for lost in itertools.combinations(range(len(pkts)), 3):
        u = pl4.reassemble([x for i, x in enumerate(pkts) if i not in lost], bits=18)
        assert u.complete
        assert [w for s in u.segments for w in s.words] == [x.word for x in units]
        assert u.parity_used == any(i < k for i in lost)


def test_parity_insufficient_reports_missing():
    pkts = pl4.packetize(_units(80), bits=18, codec_id=1, codebook_tag=1,
                         utterance=4, mtu=24, parity=1)
    u = pl4.reassemble([x for i, x in enumerate(pkts) if i not in (1, 2)], bits=18)
    assert u.missing == (1, 2) and not u.parity_used


def test_utterance_filter_duplicates_and_rejects():
    a1 = pl4.packetize(_units(20), bits=18, codec_id=1, codebook_tag=1, utterance=1, mtu=24)
    a2 = pl4.packetize(_units(30), bits=18, codec_id=1, codebook_tag=1, utterance=2, mtu=24)
    junk = [b"\x00\x01\x00\x01\x05", b"\x47\x01\x00\x01\x05", b"\x40\x01\x00\x00\x05", b"\x40"]
    u = pl4.reassemble(a2 + a1 + [a1[0]] + junk, bits=18, utterance=1)
    assert u.complete and u.duplicates == 1 and u.rejected == len(junk)
    assert [w for s in u.segments for w in s.words] == [x.word for x in _units(20)]


def test_parse_rejects_bad_headers():
    for bad in (b"\x00\x00\x00\x01\x00",      # version 0
                b"\x41\x00\x00\x01\x00",      # reserved bit
                b"\x40\x00\x00\x00\x00",      # k = 0
                b"\x40\x00\x02\x01\x00",      # index >= k without PARITY
                b"\x48\x00\x00\x01\x00"):     # PARITY with data index
        with pytest.raises(ValueError):
            pl4.parse(bad)


def test_packetize_limits():
    with pytest.raises(ValueError):
        pl4.packetize([], bits=18, codec_id=1, codebook_tag=1, utterance=1)
    with pytest.raises(ValueError, match="MTU"):
        pl4.packetize(_units(3), bits=18, codec_id=1, codebook_tag=1, utterance=1, mtu=12)
    with pytest.raises(ValueError, match="too long"):
        pl4.packetize(_units(2000), bits=18, codec_id=1, codebook_tag=1, utterance=1, mtu=17)


# --- PAV2-F codec over PL4 ---------------------------------------------------

def _speech_like():
    t = np.arange(a.RATE) / a.RATE
    tone1 = 0.1 * np.sin(2 * np.pi * 170 * t)
    tone2 = 0.1 * np.sin(2 * np.pi * 230 * t) * (1 + 0.3 * np.sin(2 * np.pi * 3 * t))
    return np.concatenate([tone1, np.zeros(a.FRAME * 20), tone2])


@pytest.fixture(scope="module")
def model_and_features():
    fs = a.analyze(_speech_like())
    return a.train(fs, size=16, seed=1), fs


@pytest.mark.parametrize("hop", [1, 2])
def test_pav2f_lossless_matches_pav2(model_and_features, hop):
    model, fs = model_and_features
    pkts = pav2f.encode_packets(fs, model, hop=hop, mtu=40, parity=0)
    dec = pav2f.decode_packets(pkts, model)
    ref, _ = p.unpack(p.encode(fs, model, hop=hop), model)
    n = (fs.frames + hop - 1) // hop * hop
    assert dec.hop == hop and len(dec.units) == n and not dec.gap.any()
    voiced = ref[:, 2] > 0
    assert np.array_equal(dec.units[voiced], ref[voiced])
    assert not dec.units[~voiced, 2].any()


def test_pav2f_silence_run_collapses(model_and_features):
    model, fs = model_and_features
    units = pav2f.tokenize(fs, model, hop=1)
    runs = [u for u in units if u.word >> 12 == pav2f.SILENCE_INDEX]
    assert len(runs) == 1 and runs[0].frames == 20
    assert sum(u.frames for u in units) == fs.frames
    assert len(units) == fs.frames - 19


def test_pav2f_gap_marks_only_lost_frames(model_and_features):
    model, fs = model_and_features
    pkts = pav2f.encode_packets(fs, model, hop=1, mtu=40, parity=0)
    full = pav2f.decode_packets(pkts, model)
    segs = pl4.reassemble(pkts, bits=pav2f.BITS).segments
    assert len(segs) > 4
    lost_frames = range(segs[3].start_frame, segs[4].start_frame)
    dec = pav2f.decode_packets([x for i, x in enumerate(pkts) if i != 3], model)
    assert dec.utterance.missing == (3,)
    assert list(np.flatnonzero(dec.gap)) == list(lost_frames)
    keep = ~dec.gap
    assert np.array_equal(dec.units[keep], full.units[keep])


def test_pav2f_parity_recovers_exactly(model_and_features):
    model, fs = model_and_features
    pkts = pav2f.encode_packets(fs, model, hop=2, mtu=40, parity=4)
    full = pav2f.decode_packets(pkts, model)
    rng = random.Random(3)
    lost = set(rng.sample(range(len(pkts)), 4))
    dec = pav2f.decode_packets([x for i, x in enumerate(pkts) if i not in lost], model)
    assert dec.utterance.complete and not dec.gap.any()
    assert np.array_equal(dec.units, full.units)


def test_pav2f_descriptor_lost_needs_hop(model_and_features):
    model, fs = model_and_features
    pkts = pav2f.encode_packets(fs, model, hop=1, mtu=40, parity=0)
    k = pl4.parse(pkts[0])[0].k
    rest = [x for i, x in enumerate(pkts) if i not in (0, k - 1)]
    with pytest.raises(ValueError, match="descriptor"):
        pav2f.decode_packets(rest, model)
    dec = pav2f.decode_packets(rest, model, hop=1)
    assert dec.gap.any() and not dec.gap.all()


def test_pav2f_wrong_codebook(model_and_features):
    model, fs = model_and_features
    other = a.train(fs, size=16, seed=7)
    pkts = pav2f.encode_packets(fs, model)
    with pytest.raises(ValueError, match="codebook"):
        pav2f.decode_packets(pkts, other)


def _il_units(n, bits=12):
    return [pl4.Unit(i % (1 << bits), 1) for i in range(n)]


def _il_place(utt):
    """Latent position -> word from strided segments."""
    out = {}
    for seg in utt.segments:
        for j, w in enumerate(seg.words):
            out[seg.start_frame + j * seg.stride] = w
    return out


def test_interleave_lossless_matches_contiguous():
    units = _il_units(100)
    kw = dict(bits=12, codec_id=3, codebook_tag=7, utterance=5, mtu=43)
    a = pl4.reassemble(pl4.packetize(units, **kw), bits=12, utterance=5)
    b = pl4.reassemble(pl4.packetize(units, interleave=True, **kw), bits=12, utterance=5)
    assert _il_place(a) == _il_place(b)
    assert len(a.segments[0].words) and all(s.stride == 1 for s in a.segments)
    assert any(s.stride > 1 for s in b.segments)


def test_interleave_drop_scatters_erasures():
    units = _il_units(100)
    kw = dict(bits=12, codec_id=3, codebook_tag=7, utterance=5, mtu=43)
    pk = pl4.packetize(units, interleave=True, **kw)
    k = pl4.parse(pk[0])[0].k
    assert k > 3
    doomed = 2
    utt = pl4.reassemble([p for i, p in enumerate(pk) if i != doomed], bits=12, utterance=5)
    assert utt.missing == (doomed,)
    got = _il_place(utt)
    assert set(range(100)) - set(got) == set(range(doomed, 100, k))
    assert all(got[t] == t % (1 << 12) for t in got)


def test_interleave_descriptor_survives_both_ends_lost():
    units = _il_units(100)
    kw = dict(bits=12, codec_id=3, codebook_tag=7, utterance=5, mtu=43)
    pk = pl4.packetize(units, interleave=True, **kw)
    k = pl4.parse(pk[0])[0].k
    assert k > 3
    utt = pl4.reassemble([p for i, p in enumerate(pk) if i not in (0, k - 1)],
                         bits=12, utterance=5)
    assert utt.descriptor is not None and utt.descriptor.frames == 100


def test_interleave_respects_mtu():
    for n in (1, 7, 100, 500):
        pk = pl4.packetize(_il_units(n), bits=18, codec_id=3, codebook_tag=1,
                           utterance=0, mtu=43, interleave=True)
        assert all(len(p) <= 43 for p in pk)
        utt = pl4.reassemble(pk, bits=18, utterance=0)
        assert _il_place(utt) == {i: i % (1 << 18) for i in range(n)}


def test_pav2f_synthesize_and_measure(model_and_features):
    model, fs = model_and_features
    pkts = pav2f.encode_packets(fs, model, hop=2, mtu=64, parity=2)
    dec = pav2f.decode_packets(pkts, model)
    pcm = pav2f.synthesize(dec, model)
    assert len(pcm) == len(dec.units) * a.FRAME and np.isfinite(pcm).all()
    seconds = fs.frames * a.FRAME / a.RATE
    report = pav2f.measure(pkts, speech_seconds=seconds)
    assert report["parity_packets"] == 2
    assert report["total_bytes"] == sum(map(len, pkts))
