"""Optional callsign spelling using the ITU phonetic alphabet.

This is transcription-side normalization, not callsign detection from live
microphone audio. It preserves words only when the transcript is correct.
"""
from __future__ import annotations
import re

WORDS = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "Alpha Bravo Charlie Delta Echo Foxtrot Golf Hotel India Juliett Kilo Lima "
    "Mike November Oscar Papa Quebec Romeo Sierra Tango Uniform Victor Whiskey "
    "Xray Yankee Zulu".split()))
DIGITS = dict(zip("0123456789",
    "Zero One Two Three Four Five Six Seven Eight Nine".split()))
CALL = re.compile(r"\b[A-Z]{1,3}[0-9][A-Z]{1,4}\b")


def expand_callsigns(transcript: str) -> str:
    def replace(match):
        return " ".join(WORDS.get(c, DIGITS.get(c, c)) for c in match.group())
    return CALL.sub(replace, transcript)
