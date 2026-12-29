import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from phonelink import pl4
from scripts.codec_harness import (ccodec_pack_indices, ccodec_recover,
                                   ccodec_unpack_word, ccodec_word_bits,
                                   chunk_bytes, dtx_pack_levels, erased_runs,
                                   reassemble_chunks)


def test_chunk_roundtrip_no_loss():
    blob = bytes(range(256)) * 4
    pk = chunk_bytes(blob, mtu=64)
    stream, gap = reassemble_chunks(pk, len(blob), mtu=64)
    assert stream == blob
    assert gap == 0.0


def test_chunk_loss_zeroes_only_missing_span():
    blob = bytes(range(256)) * 4
    mtu, cap = 64, 64 - 2
    pk = chunk_bytes(blob, mtu=mtu)
    assert len(pk) > 2
    stream, gap = reassemble_chunks(pk[1:], len(blob), mtu=mtu)
    assert gap == 1 / len(pk)
    assert stream[cap:] == blob[cap:]
    assert stream[:cap] == b"\x00" * cap


LEVELS = (8, 8, 8, 8)


def test_ccodec_word_bits_and_radix_roundtrip():
    assert ccodec_word_bits(LEVELS) == 12
    rng = np.random.default_rng(0)
    idx = rng.integers(0, 8, size=(37, 4))
    words = ccodec_pack_indices(idx, LEVELS)
    assert all(0 <= w < 4096 for w in words)
    back = np.array([ccodec_unpack_word(w, LEVELS) for w in words])
    assert (back == idx).all()


def test_erased_runs_edge_cases():
    assert erased_runs([]) == []
    assert erased_runs(np.zeros(5, dtype=bool)) == []
    assert erased_runs(np.ones(3, dtype=bool)) == [(0, 3)]
    assert erased_runs(np.array([1, 1, 0, 1, 0, 0, 1])) == [(0, 2), (3, 4), (6, 7)]


def test_ccodec_pl4_drop_marks_only_lost_latents():
    rng = np.random.default_rng(1)
    idx = rng.integers(0, 8, size=(100, 4))
    words = ccodec_pack_indices(idx, LEVELS)
    pk = pl4.packetize([pl4.Unit(w, 1) for w in words], bits=12, codec_id=3,
                       codebook_tag=7, utterance=5, mtu=43)
    assert len(pk) > 3  # middle packet carries no descriptor copy
    full = pl4.reassemble(pk, bits=12, utterance=5)
    assert full.descriptor is not None and full.descriptor.frames == 100
    assert not full.missing
    doomed = full.segments[2]
    assert doomed.index == 2
    span = set(range(doomed.start_frame, doomed.start_frame + len(doomed.words)))
    got, erased, _silent = ccodec_recover(
        pl4.reassemble([p for i, p in enumerate(pk) if i != 2], bits=12, utterance=5),
        LEVELS, 12, expect_latents=100)
    assert set(np.nonzero(erased)[0]) == span
    assert (got[~erased] == idx[~erased]).all()


def test_dtx_spans_collapse_and_expand():
    rng = np.random.default_rng(2)
    idx = rng.integers(0, 8, size=(100, 6))
    pl = dtx_pack_levels((8,) * 6)
    assert pl == (8, 8, 8, 8, 8, 7)
    spans = [(10, 25), (60, 64)]
    words = ccodec_pack_indices(idx, (8,) * 6, pack_levels=pl, dtx_spans=spans)
    assert len(words) < 100  # spans collapsed to run words
    assert max(words) < 2 ** 18
    pk = pl4.packetize([pl4.Unit(w, 1) for w in words], bits=18, codec_id=3,
                       codebook_tag=9, utterance=6, mtu=43)
    got, erased, silent = ccodec_recover(
        pl4.reassemble(pk, bits=18, utterance=6), (8,) * 6, 18,
        pack_levels=pl, expect_latents=100)
    assert len(got) == 100 and not erased.any()
    assert set(np.nonzero(silent)[0]) == set(range(10, 25)) | set(range(60, 64))
    keep = ~silent
    assert (got[keep] == np.minimum(idx, [8, 8, 8, 8, 8, 6])[keep]).all()


def test_dtx_last_dim_clamp_keeps_words_in_range():
    idx = np.full((4, 6), 7)
    pl = dtx_pack_levels((8,) * 6)
    assert max(ccodec_pack_indices(idx, (8,) * 6, pack_levels=pl)) < 8 ** 5 * 7
