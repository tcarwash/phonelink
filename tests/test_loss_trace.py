import os

import pytest

pytest.importorskip("data2g")

from phonelink import loss_trace as lt  # noqa: E402

MODE = "qpsk-r1/2"


def _trace(ok, acquired=True):
    return lt.Trace(MODE, "awgn", 0.0, 1, len(ok), acquired, tuple(ok), 1.0, 0.0, 20.0,
                    2500.0, "test")


def test_best_mtu_is_one_packet_per_codeword():
    mtu = lt.best_mtu(MODE)
    packets = [os.urandom(mtu) for _ in range(5)]
    assert len(lt.codewords(packets, MODE)) == 5
    assert len(lt.codewords([os.urandom(mtu + 4)] * 5, MODE)) > 5


def test_deliver_all_ok():
    packets = [bytes([i]) * 60 for i in range(1, 5)]
    n = lt.burst_codewords(packets, MODE)
    assert lt.deliver(packets, _trace([True] * n)) == packets


def test_deliver_drops_only_packets_in_failed_codeword():
    mtu = lt.best_mtu(MODE)
    packets = [bytes([i]) * mtu for i in range(1, 6)]
    n = lt.burst_codewords(packets, MODE)
    ok = [True] * n
    ok[3] = False                      # codeword 0 is the control stand-in
    assert lt.deliver(packets, _trace(ok)) == [p for i, p in enumerate(packets) if i != 2]
    ok[0] = False                      # losing the control alone costs no data
    assert len(lt.deliver(packets, _trace(ok))) == 4


def test_deliver_unacquired_burst_loses_everything():
    packets = [b"\x01\x02\x03"] * 3
    n = lt.burst_codewords(packets, MODE)
    assert lt.deliver(packets, _trace([True] * n, acquired=False)) == []


def test_deliver_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="codewords"):
        lt.deliver([b"x" * 50] * 3, _trace([True] * 9))


def test_real_modem_trace_clean_channel(tmp_path):
    tr = lt.cached_trace(tmp_path, MODE, "awgn", 12.0, 3, 3)
    assert tr.acquired and tr.crc_ok == (True, True, True)
    assert tr.burst_seconds > 1 and tr.snr_ref_bw_hz > 0
    again = lt.cached_trace(tmp_path, MODE, "awgn", 12.0, 3, 3)
    assert again == tr and len(list(tmp_path.iterdir())) == 1


def test_trace_json_roundtrip():
    tr = _trace([True, False, True])
    assert lt.Trace.from_json(tr.to_json()) == tr
