import pytest
from phonelink.fec import encode, decode


@pytest.mark.parametrize("sample", [b"\x00", b"\xff", b"abc", bytes(range(128))])
def test_clean(sample):
    coded, nbits = encode(sample)
    assert nbits == len(sample) * 14
    original, corrected = decode(coded, len(sample))
    assert original == sample
    assert corrected == 0


@pytest.mark.parametrize("pos", range(14))
def test_correct_single_bit(pos):
    sample = b"f"
    packed, _ = encode(sample)
    broken = bytearray(packed)
    broken[pos//8] ^= 1 << (7 - pos % 8)
    recovered, corrected = decode(bytes(broken), len(sample))
    assert recovered == sample
    assert corrected == 1
