import pytest
from phonelink import wire


def test_escaped_byte_never_split():
    phones = "a\nb\tc"
    packets = wire.packetize(phones, mtu=15)
    decoded = wire.recover(wire.scan_stream(b"".join(packets)).frames)
    assert decoded.complete
    assert decoded.phonemes == phones


def test_escaped_byte_too_small_mtu():
    with pytest.raises(ValueError):
        wire.packetize("\n", mtu=14)
