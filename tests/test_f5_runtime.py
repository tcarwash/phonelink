"""No GPU or F5 package required: test runtime marker handling safely."""
import json
from pathlib import Path

from phonelink.f5_runtime import runtime_info, accelerator_subprocess_env
from phonelink.workbench import WorkbenchStore
from phonelink.voice_tts import VoiceTTSService, TTSLabError
import pytest


def fixture_runtime(tmp_path: Path, *, gpu: bool, pci: str = "1002:73df",
                    override: str | None = "10.3.0"):
    env = tmp_path / ".f5-venv"
    (env / "bin").mkdir(parents=True, exist_ok=True)
    (env / "bin" / "python").touch()
    (env / ".phonelink-ready").touch()
    info = {
        "schema": 1, "backend": "rocm6.3" if gpu else "cpu",
        "torch_version": "2.9.1+rocm6.3" if gpu else "2.9.1+cpu",
        "gpu_verified": gpu, "device_name": "AMD",
        "amd_pci_id": pci, "hsa_override_gfx_version": override,
        "f5_api_import_verified": True,
    }
    (env / ".phonelink-runtime.json").write_text(json.dumps(info))
    return env


def test_requires_marker_and_valid_metadata(tmp_path):
    assert runtime_info(tmp_path) == {}
    env = fixture_runtime(tmp_path, gpu=True)
    assert runtime_info(tmp_path)["gpu_verified"]
    (env / ".phonelink-ready").unlink()
    assert runtime_info(tmp_path) == {}
    (env / ".phonelink-ready").touch()
    (env / ".phonelink-runtime.json").write_text("{this is not JSON")
    assert runtime_info(tmp_path) == {}


def test_scoped_hardware_override_only_for_verified_specific_gpu(tmp_path):
    fixture_runtime(tmp_path, gpu=True)
    assert accelerator_subprocess_env(tmp_path) == {"HSA_OVERRIDE_GFX_VERSION": "10.3.0"}
    fixture_runtime(tmp_path, gpu=False)
    assert accelerator_subprocess_env(tmp_path) == {}
    fixture_runtime(tmp_path, gpu=True, pci="1002:74a0")
    assert accelerator_subprocess_env(tmp_path) == {}
    fixture_runtime(tmp_path, gpu=True, override="12.3.4")
    assert accelerator_subprocess_env(tmp_path) == {}


def test_status_reflects_actual_setup_metadata_not_hardcoded(tmp_path, monkeypatch):
    import phonelink.voice_tts as m
    home = tmp_path / "app"
    external = tmp_path / "upstream"
    (external / "src/f5_tts/train").mkdir(parents=True)
    (external / "src/f5_tts/train/finetune_cli.py").touch()
    fixture_runtime(home, gpu=True)
    monkeypatch.setattr(m, "REPO", home)
    monkeypatch.setattr(m, "F5_REPO", external)
    monkeypatch.setattr(m, "F5_PY", home / ".f5-venv/bin/python")
    service = VoiceTTSService(WorkbenchStore(tmp_path / "private"))
    status = service.engine_status()
    assert status["installed"] and status["gpu_verified"]
    assert status["torch_backend"] == "rocm6.3"
    assert status["torch_version"] == "2.9.1+rocm6.3"
    fixture_runtime(home, gpu=False)
    status = service.engine_status()
    assert status["installed"] and not status["gpu_verified"]
    sid = service.store.new_session("AG7SU", True)["id"]
    with pytest.raises(TTSLabError, match="GPU operation not verified"):
        service.finetune(sid, 1)
