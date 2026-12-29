"""Unit tests for standalone Deep-DV non-coherent M-FSK modem."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from phonelink.mfsk_dv import frame_payload, tx_rx_mfsk, unframe_payload


def test_mfsk_frame_crc_roundtrip_and_reject():
    pay = b"phonelink-0x65-test"
    fr = frame_payload(pay)
    got, ok = unframe_payload(fr)
    assert ok and got == pay
    bad = bytearray(fr)
    bad[-1] ^= 0x01
    _, ok_bad = unframe_payload(bytes(bad))
    assert not ok_bad


def test_mfsk_64_clean_and_deep_snr():
    pay = b"\x65\x80\x12\x00HelloDeepDV!"
    r0 = tx_rx_mfsk(pay, M=64, sym_dur_s=0.150, snr_db_2500=-10.0, repeats=1, seed=1)
    assert r0["ok"] and r0["ber"] == 0.0 and r0["payload"] == pay

    r1 = tx_rx_mfsk(pay, M=64, sym_dur_s=0.150, snr_db_2500=-16.0, repeats=2, seed=2)
    assert r1["ok"] and r1["payload"] == pay and r1["bw_hz"] > 400


def test_mfsk_64_soft_viterbi_fec_roundtrip():
    pay = b"\x65\x80\x12\x00HelloDeepDV!"
    r = tx_rx_mfsk(pay, M=64, sym_dur_s=0.150, snr_db_2500=-14.0, repeats=1, fec=True, seed=3)
    assert r["ok"] and r["fec"] and r["payload"] == pay


def test_rigctl_client_init():
    from phonelink.rigctl import RigctldClient

    rc = RigctldClient("127.0.0.1", 4532)
    assert rc.host == "127.0.0.1" and rc.port == 4532
