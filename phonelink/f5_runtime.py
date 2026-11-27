"""Read-only verified F5-TTS runtime metadata; no heavyweight Torch imports.

The setup script writes this private JSON only after a successful import and
an actual accelerator kernel. A marker alone is insufficient for GPU claims.
"""
from __future__ import annotations

import json
from pathlib import Path


def runtime_info(repo: Path) -> dict:
    home = Path(repo) / ".f5-venv"
    data = home / ".phonelink-runtime.json"
    if not (home / ".phonelink-ready").is_file() or not data.is_file():
        return {}
    try:
        info = json.loads(data.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if (not isinstance(info, dict) or info.get("schema") != 1
            or info.get("f5_api_import_verified") is not True
            or not isinstance(info.get("gpu_verified"), bool)
            or not isinstance(info.get("torch_version"), str)
            or not isinstance(info.get("backend"), str)):
        return {}
    return info


def accelerator_subprocess_env(repo: Path) -> dict[str, str]:
    """Apply only an explicitly verified, allowlisted GPU override."""
    info = runtime_info(repo)
    if not info.get("gpu_verified"):
        return {}
    if (info.get("amd_pci_id") == "1002:73df"
            and info.get("hsa_override_gfx_version") == "10.3.0"):
        return {"HSA_OVERRIDE_GFX_VERSION": "10.3.0"}
    return {}
