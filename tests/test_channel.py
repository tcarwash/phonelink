from phonelink.channel import impair
from phonelink import wire


def test_deterministic():
    frames = wire.packetize("abc"*100, mtu=18)
    a = impair(frames, loss=.4, ber=.002, burst_start=.1, seed=42)
    b = impair(frames, loss=.4, ber=.002, burst_start=.1, seed=42)
    assert a == b
    assert a.dropped > 0
    assert a.corrupted >= 0


def test_clean():
    frames = wire.packetize("abc" * 15, mtu=20)
    s = impair(frames)
    assert s.data == b"".join(frames)
    assert s.dropped == s.corrupted == s.burst_dropped == 0
