import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "asr_score", Path(__file__).resolve().parent.parent / "scripts" / "asr_score.py")
asr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(asr)


def test_normalize_spells_digits_and_drops_punctuation():
    assert asr.normalize("Your signal is 5-9, AG7SU!") == \
        ["your", "signal", "is", "five", "nine", "ag", "seven", "su"]
    assert asr.normalize("It's 42.") == ["its", "forty", "two"]


def test_wer_counts_edits_per_reference_word():
    ref = "the cat sat on the mat".split()
    assert asr.wer(ref, ref) == 0
    assert asr.wer(ref, "the cat sat on mat".split()) == 1 / 6          # deletion
    assert asr.wer(ref, "the dog sat on the mat".split()) == 1 / 6      # substitution
    assert asr.wer(ref, "the cat sat on the big mat".split()) == 1 / 6  # insertion
    assert asr.wer(ref, []) == 1
    assert asr.wer([], []) == 0
