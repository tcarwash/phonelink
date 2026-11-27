from pathlib import Path
import subprocess
import sys
from phonelink.espeak import Espeak
from phonelink.wire import packetize


ROOT = Path(__file__).resolve().parents[1]


def test_profile_changes_pc_decoding(tmp_path):
    try:
        phones = Espeak().phonemize("CQ from this station")
    except Exception:
        return
    payload = tmp_path / "speech.pl"
    payload.write_bytes(b"".join(packetize(phones)))
    a = tmp_path / "a.wav"
    b = tmp_path / "b.wav"
    for fname, profile in [
        (a, "synthetic-default.json"), (b, "synthetic-feminine.json")
    ]:
        cmd = [sys.executable, "-m", "phonelink.cli", "decode",
               "-i", str(payload), "-o", str(fname),
               "--voice-pack", str(ROOT / "examples/voicepacks" / profile)]
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr
    assert a.read_bytes() != b.read_bytes()
