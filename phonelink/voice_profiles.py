"""Local PC playback voice profiles.

The current adapter selects an installed eSpeak-NG synthetic voice preset.
A real user-submitted voice pack would require a separately consented and
licensed speaker model, authenticated distribution and a compatible decoder;
none of those claims are made by this small prototype.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import re

IDENTIFIER = re.compile(r"^[a-z0-9][a-z0-9._-]{2,95}$")
CALLSIGN = re.compile(r"^[A-Z0-9/]{3,24}$")


@dataclass(frozen=True)
class VoiceProfile:
    profile_id: str
    label: str
    engine: str
    preset: str
    language: str
    speaker_callsign: str | None
    permission: str

    @staticmethod
    def load(path: str | Path) -> "VoiceProfile":
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
        if obj.get("schema") != 1:
            raise ValueError("Unsupported voice profile version")
        if obj.get("engine") != "espeak-ng":
            raise ValueError("Only local eSpeak-NG example voices supported")
        if not IDENTIFIER.fullmatch(obj.get("profile_id", "")):
            raise ValueError("Invalid profile identifier")
        if not isinstance(obj.get("label"), str) or not 1 <= len(obj["label"]) <= 80:
            raise ValueError("Invalid display label")
        if not isinstance(obj.get("preset"), str) or not 1 <= len(obj["preset"]) <= 32:
            raise ValueError("Invalid eSpeak preset")
        if not isinstance(obj.get("language"), str) or not 2 <= len(obj["language"]) <= 16:
            raise ValueError("Invalid language")
        call = obj.get("speaker_callsign")
        if call is not None and not CALLSIGN.fullmatch(call):
            raise ValueError("Invalid callsign")
        permission = obj.get("permission")
        if permission not in ("synthetic-demo", "owner-authorized"):
            raise ValueError("Permission must be explicit")
        if call and permission != "owner-authorized":
            raise ValueError("Real callsign profiles need owner authorization")
        return VoiceProfile(
            obj["profile_id"], obj["label"], obj["engine"], obj["preset"],
            obj["language"], call, permission,
        )
