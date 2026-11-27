"""Phonelink v2 symbolic wire tests. Do not depend on Sotto for CI."""
import binascii
import struct

import pytest

from phonelink import symbolic, wire


def sample():
    return (symbolic.Event("PAU", 12),
            symbolic.Event("HH", 7),
            symbolic.Event("EH", 12, stress=1,
                           pitch=symbolic.pitch_to_byte(1.25)),
            symbolic.Event("L", 8),
            symbolic.Event("OW", 17, stress=1),
            symbolic.Event("PAU", 20))


@pytest.mark.parametrize("mtu", [16, 19, 22, 64, 255, 268])
def test_v2_roundtrip(mtu):
    events = sample() * 11
    packets = symbolic.packetize(events, mtu=mtu, utterance=3)
    assert packets and all(len(p) <= mtu for p in packets)
    sc = symbolic.scan_stream(b"garbage" + b"".join(packets))
    recovered = symbolic.recover(sc.frames)
    assert sc.crc_rejects == 0
    assert recovered.complete
    assert recovered.utterance == 3
    assert recovered.events == events
    assert len(packets) * symbolic.OVERHEAD + len(events) * 3 == sum(map(len, packets))


def test_version_boundary_and_old_compatibility():
    a = symbolic.packetize(sample())
    assert wire.scan_stream(b"".join(a)).version_rejects
    assert not wire.scan_stream(b"".join(a)).frames
    b = wire.packetize("h@l'oU")
    assert symbolic.scan_stream(b"".join(b)).version_rejects
    assert not symbolic.scan_stream(b"".join(b)).frames


def test_crc_dictionary_and_invalid_events():
    packet = bytearray(symbolic.packetize(sample())[0])
    packet[-3] ^= 16
    assert symbolic.scan_stream(bytes(packet)).crc_rejects == 1
    packet = bytearray(symbolic.packetize(sample())[0])
    packet[symbolic.HEAD.size - 1] ^= 1
    packet[-2:] = struct.pack(">H", binascii.crc_hqx(packet[:-2], 0xffff))
    assert symbolic.scan_stream(bytes(packet)).dictionary_rejects == 1
    packet = bytearray(symbolic.packetize(sample())[0])
    packet[symbolic.HEAD.size] = 255  # reserved stress=3, phone=63
    packet[-2:] = struct.pack(">H", binascii.crc_hqx(packet[:-2], 0xffff))
    assert symbolic.scan_stream(bytes(packet)).malformed_rejects == 1


@pytest.mark.parametrize("event", [
    ("NOPE", 7, 0, 0), ("L", 0, 0, 0), ("L", 256, 0, 0),
    ("L", 7, 3, 0), ("L", 7, 1, 256), ("PAU", 7, 1, 0),
    ("PAU", 7, 0, 12),
])
def test_bad_events_rejected(event):
    with pytest.raises(ValueError):
        symbolic.Event(*event)


def test_erasure_marker_and_incomplete_packet():
    packets = symbolic.packetize(sample() * 10, mtu=19)
    assert len(packets) > 3
    sc = symbolic.scan_stream(b"".join(packets[:1] + packets[2:]))
    rec = symbolic.recover(sc.frames)
    assert not rec.complete
    assert rec.missing_frames == 1
    assert symbolic.Event("PAU", 20) in rec.events
    assert rec.good_frames == len(packets) - 1


def test_trailing_missing_end_not_hidden():
    packets = symbolic.packetize(sample()*3, mtu=19)
    rec = symbolic.recover(symbolic.scan_stream(b"".join(packets[:-1])).frames)
    assert not rec.complete


def test_dupes_and_unknown_utterance():
    packets = symbolic.packetize(sample(), mtu=19)
    result = symbolic.recover(symbolic.scan_stream(b"".join(packets + packets)).frames)
    assert result.complete
    assert result.duplicate_frames == len(packets)
    assert not symbolic.recover((), utterance=100).complete


def test_pitch_semantics():
    assert symbolic.byte_to_pitch(0) is None
    assert symbolic.byte_to_pitch(symbolic.pitch_to_byte(1)) == 1
    for r in (0.5, 0.7, 1.35, 2.0):
        assert abs(symbolic.byte_to_pitch(symbolic.pitch_to_byte(r)) - r) < 0.011
    for r in (-1, 0, 0.49, 2.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            symbolic.pitch_to_byte(r)


def test_empty_and_invalid_mtu():
    with pytest.raises(ValueError):
        symbolic.packetize(())
    for mtu in (0, 15, 269):
        with pytest.raises(ValueError):
            symbolic.packetize(sample(), mtu=mtu)


def test_no_text_carried():
    blob = b"".join(symbolic.packetize(sample()))
    assert b"Hello" not in blob
    assert b"AG7SU" not in blob
    assert symbolic.from_bytes(symbolic.to_bytes(sample())) == sample()
