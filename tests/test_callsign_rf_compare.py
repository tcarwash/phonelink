"""RFsim/voice A/B contract: deterministic speech text and private WAV artifacts."""
import json
import shutil
import subprocess
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from phonelink.callsign_tts import expand_callsigns
from phonelink.voice_tts import VoiceTTSService, TTSLabError
from phonelink.workbench import WorkbenchStore


@pytest.mark.parametrize("mode,expected", [
    ("raw", "CQ AG7SU, VK3TR and FT8."),
    ("letters", "CQ A, G, seven, S, U, V, K, three, T, R and FT8."),
    ("phonetic", "CQ Alfa Golf seven Sierra Uniform, Victor Kilo three Tango Romeo and FT8."),
])
def test_callsign_modes_do_not_mutate_non_callsign_text(mode, expected):
    original = "CQ AG7SU, VK3TR and FT8."
    assert expand_callsigns(original, mode) == expected
    assert original == "CQ AG7SU, VK3TR and FT8."


def test_callsign_boundaries_and_rejection():
    assert expand_callsigns("AG7SU/portable; (AG7SU).", "letters") == (
        "A, G, seven, S, U/portable; (A, G, seven, S, U).")
    assert expand_callsigns("preAG7SUpost AG7SU2 ag7su", "letters") == (
        "preAG7SUpost AG7SU2 ag7su")
    with pytest.raises(ValueError):
        expand_callsigns("AG7SU", "unknown")


def test_simulated_fm_playback_scaling_avoids_wholesale_clipping(tmp_path):
    np = pytest.importorskip("numpy")
    scipy = pytest.importorskip("scipy.io.wavfile")
    from scripts.tts_rfsim_to_pcm import convert
    fs = 24000
    x = .15*np.sin(2*np.pi*1000*np.arange(fs)/fs)
    x[500] = 7.0
    x[600] = -8.0
    source = tmp_path/"sim.float.wav"
    target = tmp_path/"play.wav"
    scipy.write(source, fs, x.astype(np.float32))
    stats = convert(source,target)
    read_fs,pcm = scipy.read(target)
    assert read_fs == fs and pcm.dtype == np.int16
    assert 0 < stats["playback_gain"] <= 1
    assert stats["clipped_fraction"] < .001
    assert np.max(np.abs(pcm)) <= int(.981*32767)
    assert np.count_nonzero(pcm) > fs//2


def test_compare_pairs_same_reference_and_realistic_rf_command(tmp_path, monkeypatch):
    from phonelink import voice_tts as mod

    store = WorkbenchStore(tmp_path/"private")
    sid = store.new_session("AG7SU", True)["id"]
    service = VoiceTTSService(store)
    service.folder(sid).mkdir(parents=True, exist_ok=True)
    fake_rfsim = tmp_path/"rfsim"
    fake_rfsim.write_text("offline fake command")
    monkeypatch.setattr(mod, "RFSIM_CLI", fake_rfsim)
    ckpt = tmp_path/"model_last.pt"
    ckpt.write_bytes(b"test-only")
    monkeypatch.setattr(service, "checkpoint", lambda _sid: ckpt)
    monkeypatch.setattr(service, "speak_validate", lambda *_args: None)

    observed = []
    def synthesize(jid, current_sid, sentence, fine, pronunciation):
        observed.append((sentence, fine, pronunciation))
        idx = len(observed)
        ident = f"{idx:032x}"
        path = service.folder(sid)/"generated"/f"{ident}.wav"
        path.parent.mkdir(exist_ok=True)
        with wave.open(str(path), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(24000)
            output.writeframes(b"\\0\\0"*1000)
        return {
            "audio_url":f"/api/voice-tts/session/{sid}/generated/{ident}.wav",
            "reference_clip_id":"a"*32,
            "spoken_text":expand_callsigns(sentence,pronunciation),
        }

    monkeypatch.setattr(service, "_speak", synthesize)
    commands = []
    def fake_run(command, **kwargs):
        commands.append(command)
        if command[0] == str(fake_rfsim):
            shutil.copyfile(command[2], command[3])
        else:
            assert command[0] == str(fake_rfsim.parent/"python")
            shutil.copyfile(command[2], command[3])
            return SimpleNamespace(returncode=0, stdout='{"playback_gain":0.8}', stderr="")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    service.jobs["test"] = {"id":"test"}
    text = "CQ this is AG7SU."
    report = service._compare("test", sid, text, "letters")
    assert observed == [(text, False, "letters"), (text, True, "letters")]
    assert report["spoken_text"] == "CQ this is A, G, seven, S, U."
    assert report["channel"]["profile"] == "uhf-mobile"
    assert [row["name"] for row in report["models"]] == ["pretrained", "fine-tuned"]
    assert len(commands) == 8
    assert all(str(command[0]) == str(fake_rfsim) and
               command[command.index("--mode")+1] == "fm" and
               command[command.index("--seed")+1] == "42"
               for command in commands[::2])
    assert [cmd[cmd.index("--snr-db")+1] for cmd in commands[::2]] == ["30","12","30","12"]
    for model in report["models"]:
        for key in ("clean","strong","challenging"):
            assert model["audio"][key].startswith("/api/voice-tts/session/"+sid+"/generated/")
            filename = model["audio"][key].rsplit("/",1)[-1]
            assert (service.folder(sid)/"generated"/filename).is_file()
    assert not list((service.folder(sid)/"generated").glob("*.float.wav"))
    assert json.loads((service.folder(sid)/"latest_comparison.json").read_text()) == report
    assert service.status(sid)["latest_comparison"] == report
