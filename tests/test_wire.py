import pytest
from phonelink import wire, codebook


@pytest.mark.parametrize("mtu", [14, 16, 24, 64, 255])
def test_roundtrip(mtu):
    phones = "s,i:kj'u: DIs Iz 'ag s'Ev@n s'u: " * 20
    frames = wire.packetize(phones, mtu=mtu)
    assert all(len(f) <= mtu for f in frames)
    scan = wire.scan_stream(b"".join(frames))
    recovered = wire.recover(scan.frames)
    assert recovered.phonemes == phones
    assert recovered.complete


def test_one_frame():
    frames = wire.packetize("hello")
    assert len(frames) == 1
    recovered = wire.recover(wire.scan_stream(frames[0]).frames)
    assert recovered.complete


def test_erase_middle():
    frames = wire.packetize("h@l'oU w'3:ld "*20, mtu=18)
    assert len(frames) >= 3
    scan = wire.scan_stream(b"".join(frames[:1]+frames[2:]))
    result = wire.recover(scan.frames)
    assert not result.complete
    assert result.missing_frames >= 1


def test_bit_flip_crc():
    pkt = bytearray(wire.packetize("hello world")[0])
    pkt[-3] ^= 0x80
    scan = wire.scan_stream(bytes(pkt))
    assert not scan.frames
    assert scan.crc_rejects == 1


def test_invalid_mtu():
    for mtu in [0, 12, 512]:
        with pytest.raises(ValueError):
            wire.packetize("abc", mtu=mtu)


def test_detects_codebook_version_mismatch():
    pkt = bytearray(wire.packetize("hello")[0])
    pkt[wire.HEAD.size - 1] ^= 1
    import binascii, struct
    pkt[-2:] = struct.pack(">H", binascii.crc_hqx(pkt[:-2], 0xFFFF))
    result = wire.scan_stream(bytes(pkt))
    assert not result.frames
    assert result.codebook_rejects == 1


def test_multiple_concatenated_utterances():
    a = wire.packetize("hello", utterance=1)
    b = wire.packetize("world", utterance=2)
    scanned = wire.scan_stream(b"".join(a+b))
    assert wire.recover(scanned.frames, utterance=1).phonemes == "hello"
    assert wire.recover(scanned.frames, utterance=2).phonemes == "world"


def test_noise_before_frames():
    packets = wire.packetize("hello")
    scan = wire.scan_stream(b"noise123" + b"".join(packets))
    assert len(scan.frames) == len(packets)
