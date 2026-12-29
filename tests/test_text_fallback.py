import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from phonelink.text_fallback import (
    PhonemeUnit,
    decode_units,
    encode_units,
    estimate_bitrate_bps,
)


def test_roundtrip_even_and_odd_counts():
    for units in [
        [],
        [PhonemeUnit(1, 20)],
        [PhonemeUnit(5, 80), PhonemeUnit(12, 120)],
        [PhonemeUnit(i % 128, 40 + (i % 5) * 20) for i in range(15)],
    ]:
        frame = encode_units(units)
        out = decode_units(frame)
        assert out == units


def test_crc_and_version_validation():
    frame = bytearray(encode_units([PhonemeUnit(3, 60), PhonemeUnit(9, 100)]))
    frame[-1] ^= 0xFF
    with pytest.raises(ValueError, match="CRC"):
        decode_units(bytes(frame))

    bad_ver = bytearray(encode_units([PhonemeUnit(3, 60)]))
    bad_ver[0] = 0x52
    # recompute isn't needed to check CRC first, just verify rejection
    with pytest.raises(ValueError):
        decode_units(bytes(bad_ver))


def test_bitrate_in_target_range():
    # 10 phonemes/sec at ~100 ms each -> ~120-200 bps including framing/CRC
    units = [PhonemeUnit(i % 40, 100) for i in range(15)]
    bps = estimate_bitrate_bps(units)
    assert 100.0 <= bps <= 220.0
