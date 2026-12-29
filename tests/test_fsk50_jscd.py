"""Unit tests for Direct 50-FSK Phoneme-Per-Tone + TinyIPALM Soft-Trellis JSCD."""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def test_fsk50_jscd_clean_and_deep_snr():
    ckpt = Path(__file__).resolve().parent.parent / "demo/ccodec/runs/ipa-lm-tiny/best.pt"
    dv_npz = Path(__file__).resolve().parent.parent / "demo/ccodec/dev-clean-ipa.npz"
    if not (ckpt.is_file() and dv_npz.is_file()):
        return
    from phonelink.fsk50_jscd import FSK50JSCDModem

    modem = FSK50JSCDModem(ckpt)
    dv = np.load(dv_npz)
    ids = dv["ipa"][int(dv["offsets"][0]):min(int(dv["offsets"][1]), int(dv["offsets"][0]) + 40)].tolist()
    r = modem.tx_rx(ids, sym_dur_s=0.120, guard_s=0.013, channel="awgn", snr_db=-14.0, seed=7)
    assert r["ok"] and len(r["ipa_ids"]) == r["n_syms"]
    assert r["jscd_ser"] <= r["hard_ser"] + 0.05
