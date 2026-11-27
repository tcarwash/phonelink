import json
import pytest
from pathlib import Path
from phonelink.voice_profiles import VoiceProfile
from phonelink.espeak import Espeak


ROOT = Path(__file__).resolve().parents[1]


def test_builtin_voice_profiles_are_distinct():
    a = VoiceProfile.load(ROOT/"examples/voicepacks/synthetic-default.json")
    b = VoiceProfile.load(ROOT/"examples/voicepacks/synthetic-feminine.json")
    assert a.preset != b.preset
    assert not a.speaker_callsign and not b.speaker_callsign
    # Just proves same phonemes can drive two local synthetic voices.
    try:
        v1 = Espeak(a.preset).render("hello there", is_phonemes=False)
        v2 = Espeak(b.preset).render("hello there", is_phonemes=False)
    except Exception:
        pytest.skip("eSpeak runtime missing")
    assert v1 != v2


def test_cannot_create_fake_self_authorized_callsign(tmp_path):
    profile = json.loads((ROOT/"examples/voicepacks/synthetic-default.json").read_text())
    profile["speaker_callsign"] = "AG7SU"
    (tmp_path/"v.json").write_text(json.dumps(profile))
    with pytest.raises(ValueError, match="authorization"):
        VoiceProfile.load(tmp_path/"v.json")
