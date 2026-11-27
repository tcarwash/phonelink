"""Run the minimal browser-state regression harness without a browser or GPU."""
from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js required for UI state test")
def test_voice_tts_button_recovers_after_success_failure_and_stalled_fetch():
    repo = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        ["node", str(repo / "tests" / "voice_tts_button_ui.cjs")],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "button recovery and RFsim A/B UI tests passed" in result.stdout
