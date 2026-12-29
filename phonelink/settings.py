"""Cross-platform persistent station settings & QSO log paths for Phonelink."""
from __future__ import annotations

import csv
import datetime as dt
import json
import os
from pathlib import Path
import sys
from typing import Any


def user_config_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData/Roaming"))
        return base / "Phonelink"
    if sys.platform == "darwin":
        return Path.home() / "Library/Application Support/Phonelink"
    base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "phonelink"


def settings_path() -> Path:
    return user_config_dir() / "settings.json"


def qso_log_path() -> Path:
    return user_config_dir() / "qso_log.csv"


DEFAULT_SETTINGS: dict[str, Any] = {
    "from_call": "N0CALL",
    "transport": "loopback",
    "d2g_host": "127.0.0.1",
    "d2g_cmd_port": 8300,
    "d2g_kiss_port": 8100,
    "mode": "n10-qpsk-r1/3",
    "dup_ctrl": False,
    "loopback_loss": 0.0,
    "codec": "voice_actor",
    "live_tx": True,
    "block_cws": 2,
    "preview_tx": False,
    "autoplay_rx": True,
    "nato_prompt": True,
    "ptt_hold_mode": False,
    "tx_timeout_s": 60,
    "rx_gain": 1.0,
    "default_voice": "Jasper",
    "call_voice_map": {},
    "input_device_label": "",
    "output_device_label": "",
    "tap_device_label": "",
    "soft_rx_enabled": False,
}


def load_settings(path: Path | None = None) -> dict[str, Any]:
    p = path or settings_path()
    out = dict(DEFAULT_SETTINGS)
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                out.update(data)
        except Exception:
            pass
    return out


def save_settings(cfg: dict[str, Any], path: Path | None = None) -> Path:
    p = path or settings_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    merged = dict(DEFAULT_SETTINGS)
    merged.update(cfg)
    p.write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return p


def append_qso_log(entry: dict[str, Any], path: Path | None = None) -> Path:
    p = path or qso_log_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    fields = ["utc", "direction", "callsign", "codec", "mode", "snr_db", "packets", "notes"]
    write_header = not p.is_file()
    with p.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            w.writeheader()
        row = {
            "utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "direction": entry.get("direction", "RX"),
            "callsign": entry.get("callsign", ""),
            "codec": entry.get("codec", ""),
            "mode": entry.get("mode", ""),
            "snr_db": "" if entry.get("snr_db") is None else f"{float(entry['snr_db']):.1f}",
            "packets": entry.get("packets", ""),
            "notes": entry.get("notes", ""),
        }
        w.writerow(row)
    return p
