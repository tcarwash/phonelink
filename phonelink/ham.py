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


def normalize_hyphenated_callsign(transcript: str, known_callsign: str) -> str:
    """Remove ASR-inserted hyphens ONLY for an explicitly supplied exact callsign.

    This is orthographic normalization, not callsign recognition or permission
    to turn an uncertain phonetic guess into an asserted identity. If the
    letter/digit sequence differs at all, the candidate is left untouched.
    """
    if not re.fullmatch(r"[A-Z]{1,3}[0-9]{1,2}[A-Z]{1,4}", known_callsign):
        raise ValueError("known_callsign must be a plain conventional callsign")
    candidate = re.compile(r"(?<![A-Za-z0-9])(?:[A-Za-z0-9]+-)+[A-Za-z0-9]+(?![A-Za-z0-9])")

    def replace(m: re.Match[str]) -> str:
        return known_callsign if m.group().replace("-", "").upper() == known_callsign else m.group()

    return candidate.sub(replace, transcript)


def radio_aware_words_for_scoring(transcript: str, known_callsign: str | None = None) -> list[str]:
    """Evaluation-only word normalization for an explicitly known callsign.

    The sequence 'Alfa Golf Seven Sierra Uniform' and 'AG7SU' are equivalent
    *when reporting recognition errors*. This does NOT correct ASR, alter
    transmitted content, infer identity, or change the synthesizer.
    """
    words = re.findall(r"[a-z0-9]+", transcript.casefold())
    if not known_callsign:
        return words
    # Reuse exact validation; we don't need to transform the source here.
    normalize_hyphenated_callsign("", known_callsign)
    targets = []
    for char in known_callsign:
        if char.isdigit():
            targets.append({char, DIGITS[char].casefold()})
        else:
            variants = {WORDS[char].casefold()}
            if char == "A":
                variants.add("alfa")  # NATO spelling, upstream Sotto table
            if char == "X":
                variants.add("xray")
            targets.append(variants)
    result = []
    at = 0
    while at < len(words):
        if (at + len(targets) <= len(words)
                and all(words[at + j] in expected for j, expected in enumerate(targets))):
            result.append(known_callsign.casefold())
            at += len(targets)
        else:
            result.append(words[at])
            at += 1
    return result


def expand_callsigns(transcript: str) -> str:
    def replace(match):
        return " ".join(WORDS.get(c, DIGITS.get(c, c)) for c in match.group())
    return CALL.sub(replace, transcript)
