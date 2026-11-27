import pytest
from phonelink.rfsim_bridge import modulate, demodulate, simulate
from phonelink.wire import packetize


@pytest.mark.parametrize("payload", [b"hello", b"\x00\xff\x55\x80"])
def test_dbpsk_loopback(payload):
    assert demodulate(modulate(payload, sps=64), sps=64) == payload


def test_rfsim_awgn():
    pytest.importorskip("rfsim")
    packets = packetize("h@l'oU w'3:ld", mtu=40)
    case = simulate(packets, profile="awgn", baud=125, snr_db=30, seed=7)
    assert case.good_frames == case.frames
    assert case.bit_errors == 0
