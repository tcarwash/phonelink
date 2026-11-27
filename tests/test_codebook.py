import pytest
from phonelink import codebook


@pytest.mark.parametrize("value", [
    "h@l'oU w'3:ld", "f'aIv n'aIn", "a" * 1000,
    "", "CQ CQ", "\n", "\t", " !@#$%0123 ",
])
def test_codebook(value):
    assert codebook.decode(codebook.encode(value)) == value


def test_nonascii():
    with pytest.raises(ValueError):
        codebook.encode("naïve")


def test_invalid_tokens():
    with pytest.raises(ValueError):
        codebook.decode(b"\xff")
    with pytest.raises(ValueError):
        codebook.decode(b"\x00")


def test_tag_is_versioned():
    assert 0 <= codebook.codebook_tag() < 65536
    assert len(codebook.tokens()) <= 254
