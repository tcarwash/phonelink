"""Narrow, opt-in ASR callsign punctuation repair."""
import pytest

from phonelink.ham import normalize_hyphenated_callsign





def test_radio_aware_scoring_does_not_modify_content():
    from phonelink.ham import radio_aware_words_for_scoring as score
    a = score("Hello, this is AG7SU.", "AG7SU")
    b = score("Hello, this is Alpha Golf 7 Sierra uniform.", "AG7SU")
    c = score("Hello, this is Alfa Golf Seven Sierra Uniform.", "AG7SU")
    assert a == b == c
    assert score("This is Alpha Golf Seven Sierra uniform.") != a
    assert score("Golf is a sport.", "AG7SU") == ["golf", "is", "a", "sport"]


def test_exact_known_callsign_only():
    assert normalize_hyphenated_callsign("This is AG-7SU.", "AG7SU") == "This is AG7SU."
    assert normalize_hyphenated_callsign("AG7-SU calling", "AG7SU") == "AG7SU calling"
    assert normalize_hyphenated_callsign("ag-7su calling", "AG7SU") == "AG7SU calling"


def test_no_guess_or_partial_match():
    text = "AG-7SW, AG-7SUZ, and XY-7SU are not AG7SU."
    assert normalize_hyphenated_callsign(text, "AG7SU") == text
    assert normalize_hyphenated_callsign("a golf seven sierra uniform", "AG7SU") ==            "a golf seven sierra uniform"
    assert normalize_hyphenated_callsign("AG7SU", "AG7SU") == "AG7SU"


@pytest.mark.parametrize("bad", ["", "AG-7SU", "ag7su", "AG7SU/P", "A7", "AB123456"])
def test_bad_known_callsign(bad):
    with pytest.raises(ValueError):
        normalize_hyphenated_callsign("AG-7SU", bad)
