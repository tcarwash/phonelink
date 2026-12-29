"""Standalone Data2G v1.0 broadcast KISS/Command transport client (read-only Data2G).

Speaks the documented Data2G v1.0 host interface (Data2G `docs/broadcast.md` §5):
  - Command TCP port (default 127.0.0.1:8300):
      MODES
      BCAST OPEN PHONELINK [FROM <CALLSIGN>]
      BCAST MODE <port> [DUP] <mode>
      BCAST CLOSE <port>
    Parses incoming statuses:
      BCAST <port> HEARD [<call>] <snr_db>
      BCAST <port> LOST <count>
      BCAST * MISSED <mode> <n_cw> [<snr_db>]
      BUSY ON / BUSY OFF / PTT ON / PTT OFF
  - KISS TCP port (default 127.0.0.1:8100):
      Standard FEND (0xC0) / FESC (0xDB) / TFEND (0xDC) / TFESC (0xDD) framing
      with port in the high nibble: (port << 4) | (cmd & 0x0F).

Also provides `LoopbackKissTransport` for safe offline/dry-run testing (with
configurable packet drop rate) before ever connecting to a live radio!
"""
from __future__ import annotations

from dataclasses import dataclass, field
import random
import socket
import threading
import time
from typing import Callable

FEND = 0xC0
FESC = 0xDB
TFEND = 0xDC
TFESC = 0xDD


def kiss_encode(port: int, payload: bytes, cmd: int = 0) -> bytes:
    """Encode one KISS frame for `port` (0..15) and `cmd` (0..15)."""
    if not (0 <= port <= 15 and 0 <= cmd <= 15):
        raise ValueError("KISS port and cmd must be 0..15")
    hdr = bytes([(port << 4) | cmd])
    body = bytearray()
    for b in hdr + payload:
        if b == FEND:
            body.extend((FESC, TFEND))
        elif b == FESC:
            body.extend((FESC, TFESC))
        else:
            body.append(b)
    return bytes([FEND]) + bytes(body) + bytes([FEND])


class KissDeframer:
    """Incremental byte-stream KISS deframer -> yields (port, cmd, payload)."""

    def __init__(self):
        self._buf = bytearray()
        self._in_frame = False
        self._esc = False

    def feed(self, data: bytes) -> list[tuple[int, int, bytes]]:
        frames: list[tuple[int, int, bytes]] = []
        for b in data:
            if b == FEND:
                if self._in_frame and len(self._buf) >= 1:
                    hdr = self._buf[0]
                    frames.append(((hdr >> 4) & 0x0F, hdr & 0x0F, bytes(self._buf[1:])))
                self._buf.clear()
                self._in_frame = True
                self._esc = False
                continue
            if not self._in_frame:
                continue
            if self._esc:
                if b == TFEND:
                    self._buf.append(FEND)
                elif b == TFESC:
                    self._buf.append(FESC)
                else:
                    self._buf.append(b)
                self._esc = False
            elif b == FESC:
                self._esc = True
            else:
                self._buf.append(b)
        return frames


@dataclass
class ModeInfo:
    name: str
    bw_hz: int
    bytes_per_cw: int
    max_cw: int
    sec_at_1: float
    sec_at_max: float

    @property
    def best_single_cw_mtu(self) -> int:
        """Largest command-0 KISS frame that fits cleanly inside 1 codeword (broadcast.md §3)."""
        return max(8, min(253, self.bytes_per_cw - 3))


@dataclass
class RxFrameEvent:
    payload: bytes
    from_call: str | None = None
    snr_db: float | None = None
    timestamp: float = field(default_factory=time.time)


@dataclass
class StatusEvent:
    kind: str  # "HEARD" | "LOST" | "MISSED" | "BUSY" | "PTT" | "INFO" | "ERROR"
    detail: str
    from_call: str | None = None
    snr_db: float | None = None
    lost_count: int = 0
    timestamp: float = field(default_factory=time.time)


# Fallback table when offline / loopback (matches Data2G v1.0 submodes)
BUILTIN_MODES: dict[str, ModeInfo] = {
    "n10-qpsk-r1/2": ModeInfo("n10-qpsk-r1/2", 500, 61, 16, 3.72, 23.88),
    "n10-qpsk-r1/3": ModeInfo("n10-qpsk-r1/3", 500, 40, 16, 3.72, 23.88),
    "n10-qpsk-r1/5": ModeInfo("n10-qpsk-r1/5", 500, 23, 16, 3.72, 23.88),
    "n4-qpsk-r1/3":  ModeInfo("n4-qpsk-r1/3",  200, 38, 12, 7.75, 42.35),
    "qpsk-r1/3":     ModeInfo("qpsk-r1/3",    1200, 77, 16, 2.30, 19.55),
    "qpsk-r1/5":     ModeInfo("qpsk-r1/5",    1200, 46, 16, 2.30, 19.55),
}


def parse_bcast_status(line: str, expected_port: int | None = None) -> StatusEvent | None:
    """Parse one Data2G command-port status line (docs/broadcast.md §5)."""
    parts = line.strip().split()
    if not parts:
        return None
    if parts[0] in ("BUSY", "PTT") and len(parts) >= 2:
        return StatusEvent(kind=parts[0], detail=parts[1].upper())
    if parts[0] != "BCAST" or len(parts) < 3:
        return None
    if parts[1] == "*" and parts[2] == "MISSED":
        snr = None
        if len(parts) >= 6:
            try:
                snr = float(parts[5])
            except ValueError:
                pass
        return StatusEvent(kind="MISSED", detail=" ".join(parts[3:]), snr_db=snr)
    try:
        port = int(parts[1])
    except ValueError:
        return None
    if expected_port is not None and port != expected_port:
        return None
    verb = parts[2].upper()
    if verb == "HEARD" and len(parts) >= 4:
        # Format: BCAST n HEARD [call] snr (snr is always the last token)
        try:
            snr = float(parts[-1])
        except ValueError:
            snr = None
        from_call = parts[3] if len(parts) >= 5 else None
        return StatusEvent(kind="HEARD", detail=line.strip(), from_call=from_call, snr_db=snr)
    if verb == "LOST" and len(parts) >= 4:
        try:
            k = int(parts[3])
        except ValueError:
            k = 1
        return StatusEvent(kind="LOST", detail=line.strip(), lost_count=k)
    return None


class Data2GKissClient:
    """Live TCP client for Data2G v1.0 command (8300) + KISS (8100) ports."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        cmd_port: int = 8300,
        kiss_port: int = 8100,
        group: str = "PHONELINK",
        from_call: str | None = None,
        mode: str = "n10-qpsk-r1/3",
        dup_ctrl: bool = False,
        on_rx_frame: Callable[[RxFrameEvent], None] | None = None,
        on_status: Callable[[StatusEvent], None] | None = None,
    ):
        self.host = host
        self.cmd_port = int(cmd_port)
        self.kiss_port = int(kiss_port)
        self.group = group.strip().upper()
        self.from_call = from_call.strip().upper() if from_call else None
        self.mode = mode
        self.dup_ctrl = bool(dup_ctrl)
        self.on_rx_frame = on_rx_frame
        self.on_status = on_status

        self._cmd_sock: socket.socket | None = None
        self._kiss_sock: socket.socket | None = None
        self._cmd_lock = threading.Lock()
        self._reply_ev = threading.Event()
        self._reply_lines: list[str] = []
        self._collecting_modes = False
        self._stop = threading.Event()
        self.port_num: int | None = None
        self.modes: dict[str, ModeInfo] = dict(BUILTIN_MODES)
        self._last_heard_call: str | None = None
        self._last_heard_snr: float | None = None
        self.connected = False

    def connect(self, timeout: float = 5.0) -> int:
        """Open command & KISS sockets, query MODES, open PHONELINK group, set TX mode."""
        self._stop.clear()
        self._cmd_sock = socket.create_connection((self.host, self.cmd_port), timeout=timeout)
        self._cmd_sock.settimeout(1.0)
        self._kiss_sock = socket.create_connection((self.host, self.kiss_port), timeout=timeout)
        self._kiss_sock.settimeout(1.0)

        threading.Thread(target=self._cmd_reader, daemon=True).start()
        threading.Thread(target=self._kiss_reader, daemon=True).start()

        # Query supported modes (optional; keeps BUILTIN_MODES fallback)
        try:
            lines = self._send_cmd("MODES", wait_for_ok=True, timeout=3.0)
            parsed = {}
            for ln in lines:
                ps = ln.split()
                if len(ps) >= 7 and ps[0] == "MODE":
                    parsed[ps[1]] = ModeInfo(ps[1], int(ps[2]), int(ps[3]), int(ps[4]), float(ps[5]), float(ps[6]))
            if parsed:
                self.modes = parsed
        except Exception:
            pass

        open_cmd = f"BCAST OPEN {self.group}" + (f" FROM {self.from_call}" if self.from_call else "")
        reply = self._send_cmd(open_cmd, wait_for_ok=False, timeout=3.0)
        port_num = None
        for ln in reply:
            ps = ln.split()
            if len(ps) >= 3 and ps[0] == "BCAST" and ps[1] == "PORT":
                port_num = int(ps[2])
                break
        if port_num is None:
            self.close()
            raise RuntimeError(f"Data2G refused '{open_cmd}': {reply}")
        self.port_num = port_num
        self.set_mode(self.mode, dup_ctrl=self.dup_ctrl)
        self.connected = True
        return port_num

    def set_mode(self, mode: str, dup_ctrl: bool = False) -> None:
        if self.port_num is None:
            raise RuntimeError("not connected")
        self.mode = mode
        self.dup_ctrl = bool(dup_ctrl)
        cmd = f"BCAST MODE {self.port_num} {'DUP ' if self.dup_ctrl else ''}{self.mode}"
        reply = self._send_cmd(cmd, wait_for_ok=False, timeout=3.0)
        if not any(ln.strip().startswith("OK") for ln in reply):
            raise RuntimeError(f"Data2G refused '{cmd}': {reply}")

    def current_mtu(self) -> int:
        mi = self.modes.get(self.mode)
        return mi.best_single_cw_mtu if mi else 37

    def send_frames(self, frames: list[bytes]) -> None:
        """Queue one or more payload frames on our opened KISS port (sent under one PTT)."""
        if not self.connected or self._kiss_sock is None or self.port_num is None:
            raise RuntimeError("Data2G KISS client not connected")
        blob = b"".join(kiss_encode(self.port_num, f, cmd=0) for f in frames)
        try:
            self._kiss_sock.sendall(blob)
        except OSError as e:
            self.connected = False
            raise RuntimeError(
                f"Data2G KISS socket closed ({e}). Check that Data2G is running and listening on "
                f"{self.host}:{self.kiss_port}, then click 'Apply / Connect & Save Settings'."
            ) from e

    def _send_cmd(self, cmd: str, *, wait_for_ok: bool, timeout: float = 3.0) -> list[str]:
        with self._cmd_lock:
            self._reply_lines.clear()
            self._collecting_modes = wait_for_ok
            self._reply_ev.clear()
            assert self._cmd_sock is not None
            self._cmd_sock.sendall((cmd + "\r").encode("ascii"))
            if not self._reply_ev.wait(timeout):
                raise TimeoutError(f"Timeout waiting for reply to {cmd!r}")
            return list(self._reply_lines)

    def _cmd_reader(self) -> None:
        buf = b""
        while not self._stop.is_set() and self._cmd_sock is not None:
            try:
                chunk = self._cmd_sock.recv(4096)
                if not chunk:
                    break
                buf += chunk
                while b"\r" in buf or b"\n" in buf:
                    sep = b"\r" if (b"\r" in buf and (b"\n" not in buf or buf.index(b"\r") < buf.index(b"\n"))) else b"\n"
                    raw_line, buf = buf.split(sep, 1)
                    line = raw_line.decode("ascii", errors="replace").strip()
                    if not line:
                        continue
                    ev = parse_bcast_status(line, expected_port=self.port_num)
                    if ev is not None:
                        if ev.kind == "HEARD":
                            self._last_heard_call = ev.from_call
                            self._last_heard_snr = ev.snr_db
                        if self.on_status:
                            self.on_status(ev)
                        continue
                    self._reply_lines.append(line)
                    if self._collecting_modes:
                        if line in ("OK", "WRONG"):
                            self._collecting_modes = False
                            self._reply_ev.set()
                    else:
                        self._reply_ev.set()
            except socket.timeout:
                continue
            except OSError:
                break
        self.connected = False

    def _kiss_reader(self) -> None:
        deframer = KissDeframer()
        while not self._stop.is_set() and self._kiss_sock is not None:
            try:
                chunk = self._kiss_sock.recv(4096)
                if not chunk:
                    break
                for port, cmd, payload in deframer.feed(chunk):
                    if self.port_num is not None and port == self.port_num and cmd == 0 and payload:
                        if self.on_rx_frame:
                            self.on_rx_frame(RxFrameEvent(
                                payload=payload,
                                from_call=self._last_heard_call,
                                snr_db=self._last_heard_snr,
                            ))
            except socket.timeout:
                continue
            except OSError:
                break

    def close(self) -> None:
        self._stop.set()
        if self.connected and self.port_num is not None and self._cmd_sock is not None:
            try:
                self._cmd_sock.sendall(f"BCAST CLOSE {self.port_num}\r".encode("ascii"))
            except OSError:
                pass
        for s in (self._cmd_sock, self._kiss_sock):
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass
        self._cmd_sock = None
        self._kiss_sock = None
        self.connected = False


class LoopbackKissTransport:
    """Safe offline dry-run transport simulating Data2G KISS broadcast + packet loss."""

    def __init__(
        self,
        from_call: str = "N0CALL",
        mode: str = "n10-qpsk-r1/3",
        loss_rate: float = 0.0,
        snr_db: float = -4.0,
        on_rx_frame: Callable[[RxFrameEvent], None] | None = None,
        on_status: Callable[[StatusEvent], None] | None = None,
    ):
        self.from_call = from_call.strip().upper()
        self.mode = mode
        self.loss_rate = float(loss_rate)
        self.snr_db = float(snr_db)
        self.on_rx_frame = on_rx_frame
        self.on_status = on_status
        self.modes = dict(BUILTIN_MODES)
        self.connected = True
        self.port_num = 1
        self._rng = random.Random()

    def set_mode(self, mode: str, dup_ctrl: bool = False) -> None:
        self.mode = mode

    def current_mtu(self) -> int:
        mi = self.modes.get(self.mode)
        return mi.best_single_cw_mtu if mi else 37

    def send_frames(self, frames: list[bytes]) -> None:
        """Pass frames through KISS encode/decode + simulated random codeword loss."""
        deframer = KissDeframer()
        lost = 0
        delivered = []
        for f in frames:
            wire = kiss_encode(1, f, cmd=0)
            if self.loss_rate > 0.0 and self._rng.random() < self.loss_rate:
                lost += 1
                continue
            for _, _, pay in deframer.feed(wire):
                delivered.append(pay)
        if self.on_status:
            self.on_status(StatusEvent(
                kind="HEARD",
                detail=f"BCAST 1 HEARD {self.from_call} {self.snr_db:+.1f} (loopback)",
                from_call=self.from_call,
                snr_db=self.snr_db,
            ))
            if lost:
                self.on_status(StatusEvent(kind="LOST", detail=f"BCAST 1 LOST {lost} (loopback)", lost_count=lost))
        if self.on_rx_frame:
            for pay in delivered:
                self.on_rx_frame(RxFrameEvent(payload=pay, from_call=self.from_call, snr_db=self.snr_db))

    def close(self) -> None:
        self.connected = False
