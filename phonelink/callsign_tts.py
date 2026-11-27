"""Speech-only ham callsign expansion for TTS; no changes to enrollment metadata."""
from __future__ import annotations

import re

# Uppercase callsign-like tokens only. Do not rewrite ordinary words, FT8, or
# lowercase prose. Real international allocations are broader than this
# conservative pattern; as-written remains available for exceptions.
CALLSIGN = re.compile(r"(?<![A-Za-z0-9])([A-Z]{1,3}[0-9][A-Z]{1,4})(?![A-Za-z0-9])")
DIGITS = ("zero", "one", "two", "three", "four",
          "five", "six", "seven", "eight", "nine")
ITU = ("Alfa", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot",
       "Golf", "Hotel", "India", "Juliett", "Kilo", "Lima", "Mike",
       "November", "Oscar", "Papa", "Quebec", "Romeo", "Sierra",
       "Tango", "Uniform", "Victor", "Whiskey", "X-ray",
       "Yankee", "Zulu")
MODES = ("raw", "letters", "phonetic")


def expand_callsigns(text: str, mode: str = "raw") -> str:
    """Expand likely uppercase ham callsigns for F5 pronunciation only.

    Preserve the exact user text when mode='raw'. The transformation is
    deterministic and must be identical for paired A/B comparisons.
    """
    if mode not in MODES:
        raise ValueError("Callsign pronunciation must be raw, letters, or phonetic")
    if mode == "raw":
        return text

    def replace(match: re.Match[str]) -> str:
        token = match.group(1)
        units = [
            DIGITS[int(char)] if char.isdigit()
            else (ITU[ord(char)-ord("A")] if mode == "phonetic" else char)
            for char in token
        ]
        # Separating units (especially S and U) avoids reading "SU" as one
        # syllable. ITU spelling is intentionally space-separated speech.
        return (" ".join(units) if mode == "phonetic"
                else ", ".join(units))
    return CALLSIGN.sub(replace, text)
