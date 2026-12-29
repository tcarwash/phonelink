"""Minimal TCP rigctld (Hamlib) PTT & frequency control client for non-Data2G modems.

Zero external dependencies — talks directly to Hamlib's standard `rigctld` daemon
(default `127.0.0.1:4532`). Used by standalone Phonelink modems like Deep-DV
`64-FSK` / `16-FSK` that transmit directly via the operator's audio device instead
of Data2G's KISS server.
"""
from __future__ import annotations

import socket


class RigctldClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 4532, timeout: float = 2.0):
        self.host = str(host).strip() or "127.0.0.1"
        self.port = int(port)
        self.timeout = float(timeout)

    def _cmd(self, line: str) -> str:
        with socket.create_connection((self.host, self.port), timeout=self.timeout) as s:
            s.settimeout(self.timeout)
            s.sendall((line.strip() + "\n").encode("ascii"))
            data = s.recv(1024).decode("ascii", errors="replace").strip()
        return data

    def set_ptt(self, on: bool) -> bool:
        """Key (`on=True`) or unkey (`on=False`) the transceiver via `T 1` / `T 0`."""
        resp = self._cmd(f"T {1 if on else 0}")
        return resp.startswith("RPRT 0")

    def get_freq(self) -> int | None:
        resp = self._cmd("f")
        try:
            return int(float(resp.splitlines()[0].strip()))
        except Exception:
            return None

    def set_freq(self, hz: int) -> bool:
        resp = self._cmd(f"F {int(hz)}")
        return resp.startswith("RPRT 0")
