"""Tests for Data2G KISS transport framing, Phonelink v2 packet protocol, and Soft-RX bit mapping."""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from phonelink.data2g_kiss import (
    FEND,
    FESC,
    KissDeframer,
    LoopbackKissTransport,
    kiss_encode,
    parse_bcast_status,
)
from phonelink.air_client import LiveVoiceActorTxSession
from phonelink.air_proto import (
    AcousticBurst,
    BurstReassembler,
    GRAY_BITS,
    MAGIC_ACOUSTIC_ZFREE,
    VoiceActorBurst,
    pack_acoustic_block,
    pack_ipa_inner,
    pack_ipa_inner_v2,
    pack_voice_actor_packets,
    unpack_acoustic_packets,
    unpack_ipa_inner,
    unpack_ipa_inner_v2,
)
from phonelink.paths import find_codec_checkpoints, find_prior_checkpoints


def test_kiss_encode_decode_escapes_fend_and_fesc():
    pay = bytes([0x00, FEND, 0x11, FESC, 0xDC, 0xDD, 0xFF])
    wire = kiss_encode(3, pay, cmd=0)
    assert wire[0] == FEND and wire[-1] == FEND
    assert FEND not in wire[1:-1]
    d = KissDeframer()
    out = []
    for b in wire:
        out.extend(d.feed(bytes([b])))
    assert out == [(3, 0, pay)]


def test_parse_bcast_status_lines():
    ev = parse_bcast_status("BCAST 2 HEARD W1AW -5.4", expected_port=2)
    assert ev is not None and ev.kind == "HEARD" and ev.from_call == "W1AW" and abs(ev.snr_db - (-5.4)) < 1e-6
    ev2 = parse_bcast_status("BCAST 2 HEARD -3.1", expected_port=2)
    assert ev2 is not None and ev2.kind == "HEARD" and ev2.from_call is None and abs(ev2.snr_db - (-3.1)) < 1e-6
    ev3 = parse_bcast_status("BCAST 2 LOST 3", expected_port=2)
    assert ev3 is not None and ev3.kind == "LOST" and ev3.lost_count == 3
    assert parse_bcast_status("BCAST 5 HEARD W1AW 4.0", expected_port=2) is None
    ev4 = parse_bcast_status("BCAST * MISSED n10-qpsk-r1/3 6 -9.2", expected_port=2)
    assert ev4 is not None and ev4.kind == "MISSED" and abs(ev4.snr_db - (-9.2)) < 1e-6


def test_acoustic_0xa3_exact_mtu_zero_free_and_partial_loss():
    rng = np.random.default_rng(42)
    pb = 40
    mtu = pb - 3
    for D in (4, 6):
        idx = rng.integers(0, 8, size=(75, D))
        pkts = pack_acoustic_block(idx, mtu=mtu, burst_id=19, stride=8, zero_free=True)
        assert all(len(p) == mtu for p in pkts)
        assert all(p[0] == MAGIC_ACOUSTIC_ZFREE and 0 not in p for p in pkts)
        full = unpack_acoustic_packets(pkts, from_call="W1AW", snr_db=-4.0)
        assert np.array_equal(full.idx, idx)
        assert not full.erased.any()
        if len(pkts) >= 3:
            partial = unpack_acoustic_packets(pkts[1:-1])
            assert partial.rx_pkts == len(pkts) - 2
            assert np.array_equal(partial.idx[~partial.erased], idx[~partial.erased])
            assert partial.erased.any()


def test_acoustic_0xa3_cobs_codeword_bit_map_alignment():
    """Verify every (t, d, b) FSQ bit lands at the exact Data2G COBS codeword offset."""
    rng = np.random.default_rng(7)
    pb = 40
    mtu = pb - 3
    L, D = 80, 6
    idx = rng.integers(0, 8, size=(L, D))
    pkts = pack_acoustic_block(idx, mtu=mtu, burst_id=5, stride=8, zero_free=True)
    # Emulate Data2G kisslink.pack_frames for exact-MTU zero-free packets:
    # each CW is [0x00][mtu+1][pkt][0x00] (exact length pb)
    cw_bits = np.stack([
        np.unpackbits(np.frombuffer(bytes([0x00, mtu + 1]) + p + bytes([0x00]), dtype=np.uint8))
        for p in pkts
    ], axis=0)
    assert cw_bits.shape == (len(pkts), pb * 8)

    # Check bit positions directly (same formula as soft_rx_tap._build_zfree_cobs_bit_map)
    expected_bits = GRAY_BITS[idx]  # (L, D, 3)
    n_pkts = len(pkts)
    for p in range(n_pkts):
        k = 0
        for t in range(p, L, n_pkts):
            for d in range(D):
                for b in range(3):
                    byte_idx = 8 + (k // 7)
                    bit_in_byte = 1 + (k % 7)
                    assert cw_bits[p, byte_idx * 8 + bit_in_byte] == expected_bits[t, d, b]
                    k += 1


def test_voice_actor_huffman_ipa_and_loopback_reassembly():
    ids = [156, 53, 51, 54, 57, 16, 61, 102, 53, 61, 175, 4]
    inner = pack_ipa_inner(ids, tempo_code=2)
    got_ids, got_tc = unpack_ipa_inner(inner)
    assert got_ids == ids and got_tc == 2

    pkts = pack_voice_actor_packets(ids, tempo_code=2, mtu=20, burst_id=7)
    assert all(len(p) <= 20 for p in pkts)
    reasm = BurstReassembler()
    received = []
    tr = LoopbackKissTransport(
        from_call="W1AW", mode="n10-qpsk-r1/5", loss_rate=0.0,
        on_rx_frame=lambda ev: (b := reasm.push(ev.payload, from_call=ev.from_call, snr_db=ev.snr_db)) and received.append(b),
    )
    tr.send_frames(pkts)
    assert len(received) == 1 and isinstance(received[0], VoiceActorBurst)
    assert received[0].ipa_ids == ids and received[0].from_call == "W1AW"


def test_voice_actor_bigram_v2_roundtrip_and_savings():
    # Include common symbols plus a rare/unseen symbol (200) to exercise ESC path
    ids = [
        156, 53, 51, 54, 57, 16, 61, 102, 53, 61, 175, 16,
        85, 70, 177, 87, 125, 147, 16, 62, 50, 86, 16, 56, 43, 62, 16, 200,
    ] * 3
    v1 = pack_ipa_inner(ids, tempo_code=2)
    v2 = pack_ipa_inner_v2(ids, tempo_code=2)
    got_ids, got_tc = unpack_ipa_inner_v2(v2)
    assert got_ids == ids and got_tc == 2
    assert len(v2) < len(v1)


def test_soft_chase_accumulator_combines_and_expires():
    from phonelink.soft_rx_tap import SoftChaseAccumulator

    acc = SoftChaseAccumulator(ttl_s=10.0)
    a = np.ones((2, 16), dtype=np.float32) * 1.5
    b = np.ones((2, 16), dtype=np.float32) * 2.0
    c1, s1 = acc.push_and_sum("n10-qpsk-r1/5", 2, a, now=100.0)
    assert c1 == 1 and np.allclose(s1, a)
    c2, s2 = acc.push_and_sum("n10-qpsk-r1/5", 2, b, now=105.0)
    assert c2 == 2 and np.allclose(s2, a + b)
    # After TTL expiry, starts fresh
    c3, s3 = acc.push_and_sum("n10-qpsk-r1/5", 2, b, now=120.0)
    assert c3 == 1 and np.allclose(s3, b)


def test_neural_ipa_0x65_roundtrip_and_savings():
    ckpt = Path(__file__).resolve().parent.parent / "demo/ccodec/runs/ipa-lm-tiny/best.pt"
    if not ckpt.is_file():
        return
    from phonelink.ipa_neural_coder import NeuralIPACoder

    coder = NeuralIPACoder(ckpt)
    dv_npz = Path(__file__).resolve().parent.parent / "demo/ccodec/dev-clean-ipa.npz"
    if dv_npz.is_file():
        dv = np.load(dv_npz)
        ids = dv["ipa"][int(dv["offsets"][0]):int(dv["offsets"][1])].tolist()
    else:
        ids = [156, 53, 51, 54, 57, 16, 61, 102, 53, 61, 16, 62, 50, 86, 16, 56, 43, 62, 16] * 2
    v2 = pack_ipa_inner_v2(ids, tempo_code=2)
    v3 = coder.encode(ids, tempo_code=2)
    got_ids, got_tc = coder.decode(v3)
    assert got_ids == ids and got_tc == 2
    if dv_npz.is_file():
        assert len(v3) < len(v2)


def test_voice_actor_slow_transcription_never_sends_after_finish():
    release = threading.Event()

    class SlowPool:
        def transcribe_pcm16(self, pcm, **kwargs):
            release.wait(5.0)
            return {"text": "late words", "dur": 1.0}

        def phonemize(self, text):
            return [1, 2, 3]

    sent = []
    sess = LiveVoiceActorTxSession(
        SlowPool(), mtu=64, live_tx=True, nato=False, next_burst_id=lambda: 1,
        on_send_phrase=lambda pkts, text, tx_r: sent.append(text), finish_timeout_s=0.2,
    )
    sess.push_pcm(np.full(16000, 4000, dtype=np.int16))
    try:
        sess.finish()
    except RuntimeError as e:
        assert "dropped" in str(e)
    else:
        raise AssertionError("finish() should report the dropped tail")
    release.set()
    sess._worker.join(5.0)
    assert not sess._worker.is_alive() and sent == []


def test_models_dir_env_discovery(tmp_path, monkeypatch):
    (tmp_path / "r8-stream-225.pt").write_bytes(b"stub")
    (tmp_path / "r8-stream-225-prior.pt").write_bytes(b"stub")
    monkeypatch.setenv("PHONELINK_MODELS_DIR", str(tmp_path))
    codecs = find_codec_checkpoints()
    priors = find_prior_checkpoints()
    assert codecs["r8_225"] == tmp_path / "r8-stream-225.pt"
    assert priors[6] == tmp_path / "r8-stream-225-prior.pt"


def test_persistent_settings_and_qso_log(tmp_path):
    from phonelink.settings import append_qso_log, load_settings, save_settings

    sp = tmp_path / "settings.json"
    lp = tmp_path / "qso_log.csv"
    save_settings({"from_call": "W1AW", "default_voice": "Bruno", "call_voice_map": {"K1ABC": "Luna"}}, sp)
    loaded = load_settings(sp)
    assert loaded["from_call"] == "W1AW"
    assert loaded["default_voice"] == "Bruno"
    assert loaded["call_voice_map"] == {"K1ABC": "Luna"}

    append_qso_log({"direction": "RX", "callsign": "W1AW", "codec": "voice_actor", "mode": "n10-qpsk-r1/3", "snr_db": -6.2, "packets": "1/1", "notes": "Jasper"}, lp)
    lines = lp.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2 and "W1AW" in lines[1] and "-6.2" in lines[1]
