"""Isolated Phonelink v3 radio-word wire tests: Sotto not needed."""
import binascii
import struct

import pytest

from phonelink import symbolic as v2, symbolic_v3 as v3, wire


def utterance():
    return (
        v2.Event("PAU", 10),
        v2.Event("DH", 12),
        v2.Event("IH", 8, stress=1),
        v3.WordEvent("alfa"),
        v2.Event("PAU", 20),
        v3.WordEvent("golf"),
        v3.WordEvent("seven"),
        v3.WordEvent("sierra"),
        v3.WordEvent("uniform"),
        v2.Event("PAU", 20),
    )


@pytest.mark.parametrize("mtu", [16, 19, 22, 64, 255, 268])
def test_v3_roundtrip_and_event_boundaries(mtu):
    events = utterance() * 7
    packets = v3.packetize(events, mtu=mtu, utterance=50)
    assert len(packets) >= 1
    assert all(len(p) <= mtu for p in packets)
    scan = v3.scan_stream(b"noise" + b"".join(packets))
    result = v3.recover(scan.frames)
    assert result.complete
    assert result.events == events
    assert result.utterance == 50
    assert len(packets) * v3.OVERHEAD + len(events)*3 == sum(map(len,packets))


def test_legacy_protocol_isolation():
    pkt = v3.packetize(utterance())[0]
    assert v2.scan_stream(pkt).version_rejects == 1
    assert wire.scan_stream(pkt).version_rejects == 1
    pkt2 = v2.packetize((v2.Event("L", 20),))[0]
    assert v3.scan_stream(pkt2).version_rejects == 1
    assert not v3.scan_stream(pkt2).frames
    pkt1 = wire.packetize("hello")[0]
    assert v3.scan_stream(pkt1).version_rejects == 1


def test_explicit_word_only_never_guessed():
    data = v3.to_bytes([v2.Event("G", 12), v2.Event("AO", 15),
                        v2.Event("L", 10), v2.Event("F", 10)])
    assert all(isinstance(e, v2.Event) for e in v3.from_bytes(data))
    word = v3.to_bytes([v3.WordEvent("golf")])
    assert len(word) == 3
    assert v3.from_bytes(word) == (v3.WordEvent("golf"),)
    assert b"golf" not in word


def test_all_37_radio_units_have_unique_ids():
    assert len(v3.WORDS) == 37
    assert len(set(v3.WORDS)) == 37
    for word in v3.WORDS:
        assert v3.from_bytes(v3.to_bytes([v3.WordEvent(word)])) == (v3.WordEvent(word),)


@pytest.mark.parametrize("bad", ["goulf", "ag7su", "cq", "", "GOLF"])
def test_word_validation(bad):
    with pytest.raises(ValueError):
        v3.WordEvent(bad)


def test_crc_and_dictionary_and_reserved_payloads():
    original = v3.packetize(utterance())[0]
    bad = bytearray(original)
    bad[-3] ^= 1
    assert v3.scan_stream(bytes(bad)).crc_rejects == 1

    bad = bytearray(original)
    bad[v3.HEAD.size - 1] ^= 1
    bad[-2:] = struct.pack(">H", binascii.crc_hqx(bad[:-2], 0xffff))
    assert v3.scan_stream(bytes(bad)).dictionary_rejects == 1

    for first, second in ((0xff,0), (0xc0,1), (0xc0|37,0)):
        bad = bytearray(original)
        bad[v3.HEAD.size:v3.HEAD.size+2] = bytes([first, second])
        bad[-2:] = struct.pack(">H", binascii.crc_hqx(bad[:-2], 0xffff))
        assert v3.scan_stream(bytes(bad)).malformed_rejects == 1


def test_missing_middle_and_duplicate_and_missing_tail():
    packets = v3.packetize(utterance()*5,mtu=19)
    sc=v3.scan_stream(b"".join(packets[:1]+packets[2:]))
    result=v3.recover(sc.frames)
    assert not result.complete
    assert result.missing_frames == 1
    assert v2.Event("PAU",20) in result.events

    duplicate=v3.recover(v3.scan_stream(b"".join(packets + packets)).frames)
    assert duplicate.complete and duplicate.duplicate_frames == len(packets)
    without_tail=v3.recover(v3.scan_stream(b"".join(packets[:-1])).frames)
    assert not without_tail.complete


def test_empty_and_bad_sizes():
    with pytest.raises(ValueError):
        v3.packetize([])
    for mtu in (15, 269):
        with pytest.raises(ValueError):
            v3.packetize(utterance(),mtu=mtu)
    for bad in (bytes([0xc0, 0, 0, 5]), bytes([0xc1,1,0])):
        with pytest.raises(ValueError):
            v3.from_bytes(bad)
