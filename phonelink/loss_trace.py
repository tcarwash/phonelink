"""Codeword-level loss traces through Data2G's real HF modem (PL4 step 2).

Stage 1, trace: a burst of ``n_cw`` codewords with random payloads goes
through ``data2g.modem.modulate``, ``data2g.hfchannel.apply_channel``
(Watterson fading, carrier offset, sample-clock offset, AWGN) and
``data2g.modem.receive`` + ``decode_received``. Recorded: whether the burst
was acquired and each codeword's CRC result (a CRC pass also has to match
the sent payload). Codeword 0 stands in for the broadcast control codeword:
it is sent and costs airtime but is not required, as Data2G's receiver can
find data without it (Data2G docs/broadcast.md section 2).

Codewords are scrambled LDPC/polar blocks, so whether one decodes does not
depend on its content: a trace replays onto any payload of the same burst
shape.

Stage 2, replay: PL4 packets are packed into data codewords exactly as the
KISS broadcast link packs frames (``data2g.kisslink.pack_frames``), the
trace's CRC results are applied, and ``kisslink.unpack_frames`` returns the
packets a receiver would deliver.

Simplifications (also stored in each trace): plain modem decode (no group
CRC masks, no DUP control, no arq.phy decision-directed rescue, so slightly
pessimistic); one independent fading realization per burst (one burst per
utterance). SNR follows Data2G's hfchannel convention: average transmitted
power against noise in ``config.SNR_REF_BW_HZ``. Data2G is read-only here.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import subprocess

import numpy as np

TRACE_VERSION = 1
DATA2G_ROOT = Path("/storage5/dev/Data2G")
CHANNEL_NAMES = ("awgn", "mpg", "mpp", "mpd", "mps", "mpa", "mpl", "nvis-d")
SIMPLIFICATIONS = ("plain decode_received, no group masks/DUP/DD rescue; "
                   "one fading realization per burst; codeword 0 = control stand-in, not required")


def _data2g():
    try:
        from data2g import codes, config, hfchannel, kisslink, modem
        from data2g.waveform.sync import SyncError
    except ImportError as e:  # pragma: no cover - environment specific
        raise RuntimeError("Data2G not importable: add /storage5/dev/Data2G to PYTHONPATH") from e
    return codes, config, hfchannel, kisslink, modem, SyncError


def _preset(channel: str):
    _, _, hfchannel, _, _, _ = _data2g()
    if channel == "awgn":
        return None
    if channel in hfchannel.FADING_PRESETS:
        return hfchannel.FADING_PRESETS[channel]
    if channel in hfchannel.ITU_PRESETS:
        return hfchannel.ITU_PRESETS[channel]
    raise ValueError(f"unknown channel {channel!r}")


def data2g_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(DATA2G_ROOT), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


@dataclass(frozen=True)
class Trace:
    mode: str
    channel: str
    snr_db: float
    seed: int
    n_cw: int
    acquired: bool
    crc_ok: tuple[bool, ...]
    burst_seconds: float
    cfo_hz: float
    ppm: float
    snr_ref_bw_hz: float
    data2g_commit: str
    simplifications: str = SIMPLIFICATIONS
    version: int = TRACE_VERSION

    @property
    def data_ok(self) -> tuple[bool, ...]:
        return self.crc_ok[1:] if self.acquired else (False,) * (self.n_cw - 1)

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    @staticmethod
    def from_json(text: str) -> "Trace":
        d = json.loads(text)
        d["crc_ok"] = tuple(d["crc_ok"])
        return Trace(**d)


def payload_bytes(mode: str) -> int:
    codes, config, *_ = _data2g()
    return codes.payload_bytes(config.SUBMODES[mode])


def burst_seconds(mode: str, n_cw: int) -> float:
    _, config, _, _, modem, _ = _data2g()
    return float(modem.burst_seconds(config.SUBMODES[mode], n_cw))


def make_trace(mode: str, channel: str, snr_db: float, seed: int, n_cw: int, *,
               cfo_range_hz: float = 50.0, ppm: float = 20.0) -> Trace:
    codes, config, hfchannel, _, modem, SyncError = _data2g()
    spec = config.SUBMODES[mode]
    if not 2 <= n_cw <= config.max_codewords(spec.sync_band):
        raise ValueError("n_cw must cover the control stand-in plus at least one data codeword")
    pb = codes.payload_bytes(spec)
    # Payloads and carrier offset depend on the seed only, so an SNR sweep
    # at one seed sees the same burst and the same fading draw.
    rng = np.random.default_rng([seed, n_cw])
    payloads = [rng.bytes(pb) for _ in range(n_cw)]
    cfo = float(rng.uniform(-cfo_range_hz, cfo_range_hz))
    x = modem.modulate(payloads, spec)
    x = np.concatenate([np.zeros(config.FS // 2), x, np.zeros(config.FS)])
    y = hfchannel.apply_channel(x, snr_db=snr_db, freq_offset_hz=cfo, ppm=ppm,
                                fading_preset=_preset(channel), seed=seed)
    acquired = False
    ok = [False] * n_cw
    try:
        burst = modem.decode_received(modem.receive(y))
        if burst.submode.name == spec.name and len(burst.payloads) == n_cw:
            acquired = True
            ok = [bool(c) and got == sent
                  for c, got, sent in zip(burst.crc_ok, burst.payloads, payloads)]
    except SyncError:
        pass
    return Trace(mode, channel, float(snr_db), int(seed), int(n_cw), acquired, tuple(ok),
                 round(float(modem.burst_seconds(spec, n_cw)), 4), round(cfo, 3), ppm,
                 float(config.SNR_REF_BW_HZ), data2g_commit())


def trace_path(cache: Path, mode: str, channel: str, snr_db: float, seed: int, n_cw: int) -> Path:
    name = f"{mode.replace('/', '_')}__{channel}__{snr_db:+.1f}dB__s{seed}__n{n_cw}.json"
    return Path(cache) / name


def cached_trace(cache: Path, mode: str, channel: str, snr_db: float, seed: int,
                 n_cw: int) -> Trace:
    path = trace_path(cache, mode, channel, snr_db, seed, n_cw)
    if path.exists():
        trace = Trace.from_json(path.read_text())
        if trace.version == TRACE_VERSION:
            return trace
    trace = make_trace(mode, channel, snr_db, seed, n_cw)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(trace.to_json())
    tmp.replace(path)
    return trace


# --- replay -----------------------------------------------------------------

def best_mtu(mode: str) -> int:
    """Largest PL4 packet that still occupies a single codeword.

    KISS broadcast framing adds COBS (1 byte below 254), a terminating
    zero, and a zero before any frame that would start a codeword.
    """
    return min(payload_bytes(mode) - 3, 4 + 1 + 255)


def codewords(packets: list[bytes], mode: str) -> list[bytes]:
    _, _, _, kisslink, _, _ = _data2g()
    return kisslink.pack_frames(list(packets), payload_bytes(mode))


def burst_codewords(packets: list[bytes], mode: str) -> int:
    """Codewords on air for one utterance: data codewords + control stand-in."""
    return len(codewords(packets, mode)) + 1


def deliver(packets: list[bytes], trace: Trace) -> list[bytes]:
    """Packets a Data2G broadcast receiver would hand to PL4 for this trace."""
    _, _, _, kisslink, _, _ = _data2g()
    cws = codewords(packets, trace.mode)
    if len(cws) + 1 != trace.n_cw:
        raise ValueError(f"trace has {trace.n_cw} codewords, packets need {len(cws) + 1}")
    frames, _lost = kisslink.unpack_frames(cws, list(trace.data_ok))
    return [frame for frame, _cmd in frames]
