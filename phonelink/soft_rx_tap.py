"""Read-only Soft-RX Audio Tap with Turbo-JSCD rescue for stock Data2G v1.0.

Leaves Data2G 100% untouched! Passively taps the RX audio input (PipeWire /
PulseAudio or cross-platform `sounddevice` at Data2G's 12 kHz sample rate),
runs Data2G's unmodified read-only OFDM demodulator (`modem.receive` +
`modem.burst_soft`), validates exact `PHONELINK` group CRC-16/32 masks, and
whenever a `0xA3` COBS-transparent acoustic burst has failed codewords:
  1. Pins known deterministic framing bits (COBS length byte, `0xA3` header,
     MSB-1 bits on every 7-bit payload byte, trailing 0x00 padding).
  2. Runs iterative Turbo-JSCD (`MultiDimTokenPriorNet` <-> exact full-column
     Data2G layered BP) across ALL k info columns (including punctured hubs!).
  3. Accepts ONLY codewords that pass both LDPC syndrome AND exact `PHONELINK`
     group CRC-16/32 (zero false accepts!).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from typing import Callable

import numpy as np
import torch

from .air_proto import (
    AcousticBurst,
    MAGIC_ACOUSTIC_ZFREE,
    _parse_acoustic_header,
    unpack_acoustic_packets,
)
from .paths import find_data2g_root, find_prior_checkpoints
from .turbo_prior import (
    MultiDimTokenPriorNet,
    bit_llrs_to_dim_probs_nd,
    exact_map_bit_extrinsics_nd,
    load_multidim_prior,
)


def _import_data2g():
    """Import read-only Data2G from PYTHONPATH, DATA2G_ROOT env, or sibling checkout."""
    d2g_root = find_data2g_root()
    if d2g_root is not None and str(d2g_root) not in sys.path:
        sys.path.insert(0, str(d2g_root))
    from data2g import codes, config, kisslink, ldpc, modem  # type: ignore
    from data2g.arq import phy as d2g_phy  # type: ignore
    from data2g.arq.burst import ctl_mask  # type: ignore
    from data2g.waveform.sync import SyncError  # type: ignore
    return codes, config, kisslink, ldpc, modem, d2g_phy, ctl_mask, SyncError


def data2g_available() -> bool:
    try:
        _import_data2g()
        return True
    except Exception:
        return False


def _layered_bp_full(dec, ldpc_mod, ch: np.ndarray, iters: int):
    b = ch.shape[0]
    tot = ch.copy()
    c2v = np.zeros((b, dec.n_edges + 1), np.float32)
    for _ in range(iters):
        for e, p, ev, v in dec.layers:
            m = np.where(p, np.float32(dec.BIG), tot[:, dec.var[np.where(p, 0, e)]] - c2v[:, e])
            neg = m < 0
            sgn = np.where(neg, np.float32(-1), np.float32(1))
            sprod = np.where(np.logical_xor.reduce(neg, axis=-1, keepdims=True), np.float32(-1), np.float32(1))
            ph = ldpc_mod._phi(np.abs(m))
            new = (sprod * sgn * ldpc_mod._phi(ph.sum(axis=-1, keepdims=True) - ph))[:, ~p]
            tot[:, v] = m[:, ~p] + new
            c2v[:, ev] = new
        hard = (tot < 0).astype(np.uint8)
        ok = dec.syndrome(hard)
        if ok.all():
            break
    return hard[:, : dec.code.k], ok, tot[:, : dec.code.k]


def _ldpc_decode_masked(
    codes_mod, ldpc_mod, spec, soft: np.ndarray, *,
    cw_indices: np.ndarray, crc_masks: np.ndarray,
    prior_info_llr: np.ndarray | None = None,
    iters: int | None = None, prior_clamp: float = 12.0,
):
    """Exact Data2G full-column layered BP with arbitrary per-CW CRC masks & priors."""
    iters = codes_mod.LDPC_ITERS if iters is None else int(iters)
    soft = np.atleast_2d(np.asarray(soft, dtype=np.float32))
    B = soft.shape[0]
    dec = codes_mod._decoder(spec)
    deint = codes_mod._deinterleave(spec, soft, np.float32)
    ch = dec.channel_llrs(np.clip(deint, -ldpc_mod.CH_CLAMP, ldpc_mod.CH_CLAMP))
    scr_bits = np.stack([codes_mod.scrambler(spec.k, codes_mod.scramble_seed(int(i))) for i in cw_indices], axis=0)
    scr_sign = (1.0 - 2.0 * scr_bits.astype(np.float32))
    ch_info_unscr = ch[:, : spec.k] * scr_sign

    pb_bits = 8 * codes_mod.payload_bytes(spec)
    pr_safe = np.zeros((B, spec.k), dtype=np.float32)
    if prior_info_llr is not None:
        pr_safe[:, :pb_bits] = np.clip(prior_info_llr[:, :pb_bits], -prior_clamp, prior_clamp)
        ch_in = ch.copy()
        ch_in[:, : spec.k] = np.clip(ch[:, : spec.k] + pr_safe * scr_sign, -ldpc_mod.CH_CLAMP, ldpc_mod.CH_CLAMP)
    else:
        ch_in = ch

    hard_scr, conv, post_scr = _layered_bp_full(dec, ldpc_mod, ch_in, iters)
    post_unscr = post_scr * scr_sign
    ext_unscr = post_unscr - ch_info_unscr - pr_safe
    pays_ok = codes_mod.payloads(spec, hard_scr, conv, masks=crc_masks, index=cw_indices)
    payloads = [p for p, _ in pays_ok]
    crc_ok = np.array([ok for _, ok in pays_ok], dtype=bool)
    return payloads, crc_ok, post_unscr, ext_unscr, ch_info_unscr


def _build_zfree_cobs_bit_map(n_pkts: int, L: int, D: int, pb: int):
    """Exact bit positions of every (t, d, b) FSQ bit inside Data2G COBS-framed codewords.

    Because 0xA3 packets have ZERO 0x00 bytes and are padded with 0x80 to exact
    mtu = pb - 3, kisslink.pack_frames places packet p at exact codeword bytes:
      byte 0       : 0x00 (start-of-codeword sentinel)
      byte 1       : pb - 2  (COBS single-chunk length = mtu + 1)
      bytes 2..7   : 6-byte 0xA3 header
      bytes 8..pb-2: (pb - 9) payload bytes, each with bit 7 == 1 and bits 6..0 = 7 FSQ bits
      byte pb-1    : 0x00 (COBS terminator)
    """
    cw_of = np.empty((L, D, 3), dtype=np.int64)
    pos_of = np.empty((L, D, 3), dtype=np.int64)
    pkt_lens = [pb - 3] * n_pkts
    for p in range(n_pkts):
        positions = np.arange(p, L, n_pkts)
        k = 0
        for t in positions:
            for d in range(D):
                for b in range(3):
                    byte_idx = 8 + (k // 7)
                    bit_in_byte = 1 + (k % 7)  # skip MSB bit 0 (pinned to 1)
                    cw_of[t, d, b] = p
                    pos_of[t, d, b] = byte_idx * 8 + bit_in_byte
                    k += 1
    return cw_of, pos_of, pkt_lens


@dataclass
class SoftRescueResult:
    burst: AcousticBurst
    std_ok: int
    rescued_ok: int
    n_data_cw: int
    from_call: str | None
    snr_db: float
    submode: str
    soft_bit_llrs: np.ndarray | None = None  # (L, D, 3) full-column soft LLRs after Turbo-JSCD


def rescue_phonlink_burst_audio(
    audio_12k: np.ndarray,
    *,
    group: str = "PHONELINK",
    prior_net: MultiDimTokenPriorNet | None = None,
    prior_dims: int = 6,
    priors_by_dims: dict[int, MultiDimTokenPriorNet] | None = None,
    chase_acc: "SoftChaseAccumulator | None" = None,
    device: torch.device | str = "cpu",
    rounds: int = 4,
) -> SoftRescueResult | None:
    """Demodulate one Data2G `PHONELINK` broadcast from 12 kHz float audio and
    rescue any failed `0xA3` data codewords via Turbo-JSCD + exact PHONELINK CRC!

    Returns None if no Data2G PHONELINK 0xA3 burst was found in `audio_12k`.
    """
    codes, config, kisslink, ldpc, modem, d2g_phy, ctl_mask, SyncError = _import_data2g()
    try:
        r = modem.receive(np.asarray(audio_12k, dtype=np.float32))
    except SyncError:
        return None
    spec = r["spec"]
    n_cw = int(r["n_cw"])
    if spec.code != "ldpc" or n_cw < 2:
        return None
    soft_all = modem.burst_soft(r)
    snr_val = float(modem.snr_db(r["est"], spec.band))
    gkey = kisslink.group_key(group)

    # 1. Try control codeword 0 to find data start & FROM callsign
    from_call = None
    data_start = None
    c_mask0 = d2g_phy.mask_value(ctl_mask(0, 0, gkey))
    c_pays, c_ok, *_ = _ldpc_decode_masked(
        codes, ldpc, spec, soft_all[:1], cw_indices=np.array([0]), crc_masks=np.array([c_mask0]),
    )
    if c_ok[0]:
        hdr = c_pays[0][0]
        if (hdr >> 4) == kisslink.VERSION:
            dup = bool(hdr & kisslink.DUP)
            n_ctl = (hdr & 0x03) + 1
            try:
                tlvs = kisslink.parse_tlvs(c_pays[0][1:], partial=True)
                grp, call, _ = kisslink.read_control(tlvs)
                if grp == kisslink.group_name(group):
                    from_call = call
                    data_start = n_ctl * (2 if dup else 1)
            except ValueError:
                pass

    pb = codes.payload_bytes(spec)
    pb_bits = 8 * pb
    candidates = [data_start] if data_start is not None else [1, 2]
    chosen_start = None
    std_pays, std_ok, std_post, std_ext, std_ch = None, None, None, None, None
    data_masks = None
    cw_indices = None

    # Universal 0xA3 bootstrap prior (only bits that are 100% invariant across ALL exact-MTU 0xA3 packets)
    boot_prior_row = np.zeros(spec.k, dtype=np.float32)
    boot_prior_row[0:8] = 10.0  # byte 0 == 0x00
    len_bits = np.unpackbits(np.array([pb - 2], dtype=np.uint8))
    boot_prior_row[8:16] = np.where(len_bits == 0, 10.0, -10.0)  # byte 1 == mtu + 1
    a3_bits = np.unpackbits(np.array([MAGIC_ACOUSTIC_ZFREE], dtype=np.uint8))
    boot_prior_row[16:24] = np.where(a3_bits == 0, 10.0, -10.0)  # byte 2 == 0xA3
    for bi in range(3, pb - 1):
        boot_prior_row[bi * 8] = -10.0  # bit 7 == 1 on all header & payload bytes
    boot_prior_row[(pb - 1) * 8: pb * 8] = 10.0  # trailing COBS 0x00

    std_ok_count = 0
    for ds in candidates:
        if ds is None or ds >= n_cw:
            continue
        n_data = n_cw - ds
        idx_arr = np.arange(ds, n_cw, dtype=np.int64)
        m_arr = np.array(
            [d2g_phy.mask_value(kisslink.data_start_mask(s, ds, gkey)) for s in range(ds, n_cw)],
            dtype=np.int64,
        )
        pays, ok, post, ext, ch_i = _ldpc_decode_masked(
            codes, ldpc, spec, soft_all[ds:], cw_indices=idx_arr, crc_masks=m_arr,
        )
        std_c = int(ok.sum())
        if not ok.all() and chase_acc is not None:
            cnt, soft_sum = chase_acc.push_and_sum(spec.name, n_data, soft_all[ds:])
            if cnt >= 2:
                cpays, cok, cpost, cext, cch = _ldpc_decode_masked(
                    codes, ldpc, spec, soft_sum, cw_indices=idx_arr, crc_masks=m_arr,
                )
                if int(cok.sum()) > std_c:
                    pays, ok, post, ext, ch_i = cpays, cok, cpost, cext, cch
        if not ok.any():
            bp = np.broadcast_to(boot_prior_row, (n_data, spec.k)).copy()
            if n_data <= 127:
                np_bits = np.unpackbits(np.array([0x80 | n_data], dtype=np.uint8))
                bp[:, 40:48] = np.where(np_bits == 0, 10.0, -10.0)
            pays, ok, post, ext, ch_i = _ldpc_decode_masked(
                codes, ldpc, spec, soft_all[ds:], cw_indices=idx_arr, crc_masks=m_arr, prior_info_llr=bp,
            )
        if ok.any():
            chosen_start = ds
            std_ok_count = std_c
            std_pays, std_ok, std_post, std_ext, std_ch = pays, ok, post, ext, ch_i
            data_masks, cw_indices = m_arr, idx_arr
            break

    if chosen_start is None or std_pays is None:
        return None

    frames_std, _ = kisslink.unpack_frames(std_pays, list(std_ok))
    a3_pkts = [f for f, _cmd in frames_std if len(f) >= 7 and f[0] == MAGIC_ACOUSTIC_ZFREE]
    if not a3_pkts:
        return None
    burst_id, _, n_pkts, L, D, stride, _ = _parse_acoustic_header(a3_pkts[0])
    n_data = len(std_pays)

    if std_ok.all() or n_pkts != n_data:
        burst = unpack_acoustic_packets(a3_pkts, from_call=from_call, snr_db=snr_val)
        return SoftRescueResult(burst, std_ok_count, int(std_ok.sum()), n_data, from_call, snr_val, spec.name)

    # 2. Build deterministic COBS-free 0xA3 bit map + exact known structural priors
    cw_of, pos_of, pkt_lens = _build_zfree_cobs_bit_map(n_pkts, L, D, pb)
    struct_prior = np.zeros((n_data, spec.k), dtype=np.float32)
    ds_byte = 0x80 | ((D & 0x07) << 4) | (stride & 0x0F)
    for p in range(n_data):
        plen = pkt_lens[p]
        known_hdr = bytes([
            0x00, plen + 1, MAGIC_ACOUSTIC_ZFREE,
            0x80 | (burst_id & 0x7F), 0x80 | (p & 0x7F),
            0x80 | (n_pkts & 0x7F), 0x80 | (L & 0x7F), ds_byte,
        ])
        hbits = np.unpackbits(np.frombuffer(known_hdr, dtype=np.uint8))
        struct_prior[p, : len(hbits)] = np.where(hbits == 0, 10.0, -10.0)
        for bi in range(8, 2 + plen):
            if bi < pb:
                struct_prior[p, bi * 8] = -10.0
        for bi in range(2 + plen, pb):
            struct_prior[p, bi * 8:(bi + 1) * 8] = 10.0

    # Select matching neural prior for dimension count D
    active_prior = None
    if priors_by_dims and D in priors_by_dims:
        active_prior = priors_by_dims[D]
    elif prior_net is not None and D == prior_dims:
        active_prior = prior_net

    locked_ok = std_ok.copy()
    locked_pay = list(std_pays)
    best_post = std_post.copy()
    best_ext = std_ext.copy()
    dev = torch.device(device)

    def locked_llrs(post_arr: np.ndarray) -> np.ndarray:
        out = post_arr.copy()
        for c in range(n_data):
            if locked_ok[c]:
                bits = np.unpackbits(np.frombuffer(locked_pay[c], dtype=np.uint8))[:pb_bits]
                out[c, :pb_bits] = np.where(bits == 0, 12.0, -12.0)
        return out

    prev_speech_prior = np.zeros((n_data, spec.k), dtype=np.float32)
    for rnd in range(rounds):
        if locked_ok.all():
            break
        speech_prior = np.zeros((n_data, spec.k), dtype=np.float32)
        if active_prior is not None:
            cw_belief = locked_llrs(best_post)
            sp_post = cw_belief[cw_of, pos_of]
            cw_np = locked_llrs(std_ch + best_ext)
            sp_np = cw_np[cw_of, pos_of]
            probs = bit_llrs_to_dim_probs_nd(sp_post)
            with torch.inference_mode():
                logits = active_prior(torch.from_numpy(probs).unsqueeze(0).to(dev)).squeeze(0).cpu().numpy()
            mx = logits.max(axis=-1, keepdims=True)
            log_p = logits - mx - np.log(np.exp(logits - mx).sum(axis=-1, keepdims=True))
            bit_ext = exact_map_bit_extrinsics_nd(log_p, sp_np)
            speech_prior[cw_of, pos_of] = bit_ext * 0.85
            if rnd > 0:
                speech_prior = 0.75 * speech_prior + 0.25 * prev_speech_prior
            prev_speech_prior = speech_prior

        tot_prior = struct_prior + speech_prior
        fail_idx = np.flatnonzero(~locked_ok)
        sub_pays, sub_ok, sub_post, sub_ext, _ = _ldpc_decode_masked(
            codes, ldpc, spec, soft_all[chosen_start + fail_idx],
            cw_indices=cw_indices[fail_idx], crc_masks=data_masks[fail_idx],
            prior_info_llr=tot_prior[fail_idx],
        )
        for li, c in enumerate(fail_idx):
            best_post[c] = sub_post[li]
            best_ext[c] = sub_ext[li]
            if sub_ok[li]:
                locked_ok[c] = True
                locked_pay[c] = sub_pays[li]

    frames_final, _ = kisslink.unpack_frames(locked_pay, list(locked_ok))
    a3_final = [f for f, _cmd in frames_final if len(f) >= 7 and f[0] == MAGIC_ACOUSTIC_ZFREE]
    burst = unpack_acoustic_packets(a3_final, from_call=from_call, snr_db=snr_val)
    final_llrs = locked_llrs(best_post)[cw_of, pos_of] if not locked_ok.all() else None
    return SoftRescueResult(
        burst, std_ok_count, int(locked_ok.sum()), n_data, from_call, snr_val, spec.name,
        soft_bit_llrs=final_llrs,
    )


class SoftChaseAccumulator:
    """Combines soft LLRs across repeated weak-signal bursts (e.g. 2x Voice-Actor 0x63).

    Accumulates exact coded-bit soft LLR matrices per `(spec_name, n_data)` over a
    bounded TTL window without modifying Data2G. Only payloads passing Data2G's
    exact `PHONELINK` group CRC-16/32 masks are emitted (zero false accepts).
    """

    def __init__(self, ttl_s: float = 30.0):
        self.ttl_s = float(ttl_s)
        self._entries: dict[tuple[str, int], tuple[float, int, np.ndarray]] = {}

    def push_and_sum(self, spec_name: str, n_data: int, soft_data: np.ndarray, *, now: float | None = None) -> tuple[int, np.ndarray]:
        t = time.time() if now is None else float(now)
        arr = np.asarray(soft_data, dtype=np.float32)
        stale = [k for k, (ts, _, _) in self._entries.items() if (t - ts) > self.ttl_s]
        for k in stale:
            self._entries.pop(k, None)
        key = (spec_name, int(n_data))
        prev = self._entries.get(key)
        if prev is not None and prev[2].shape == arr.shape:
            cnt = prev[1] + 1
            acc = prev[2] + arr
        else:
            cnt = 1
            acc = arr.copy()
        self._entries[key] = (t, cnt, acc)
        return cnt, acc

    def clear_key(self, spec_name: str, n_data: int) -> None:
        self._entries.pop((spec_name, int(n_data)), None)


class SoftRxAudioTap:
    """Generic background RX audio listener (PipeWire or sounddevice @ 12 kHz)
    that rescues failed Data2G `PHONELINK` bursts without modifying Data2G."""

    def __init__(
        self,
        device_id: str | None,
        *,
        prior_ckpt: Path | None = None,
        group: str = "PHONELINK",
        on_rescue: Callable[[SoftRescueResult], None] | None = None,
        on_log: Callable[[str], None] | None = None,
    ):
        self.device_id = device_id
        self.group = group
        self.on_rescue = on_rescue
        self.on_log = on_log
        self.priors_by_dims: dict[int, MultiDimTokenPriorNet] = {}
        if prior_ckpt and prior_ckpt.is_file():
            net, d = load_multidim_prior(prior_ckpt, torch.device("cpu"))
            self.priors_by_dims[d] = net
        else:
            for d, ck in find_prior_checkpoints().items():
                try:
                    net, ld = load_multidim_prior(ck, torch.device("cpu"))
                    self.priors_by_dims[ld] = net
                except Exception as e:
                    if self.on_log:
                        self.on_log(f"Soft-RX prior D={d} load skipped: {e}")
        self._stop = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._sd_stream = None
        self._ring = np.zeros(0, dtype=np.float32)
        self._lock = threading.Lock()
        self._seen_keys: set[tuple[int, int]] = set()
        self.chase_acc = SoftChaseAccumulator(ttl_s=30.0)

    def start(self) -> None:
        if not data2g_available():
            raise RuntimeError("Data2G Python package not found (set DATA2G_ROOT or install data2g)")
        self._stop.clear()
        try:
            import sounddevice as sd  # type: ignore
            dev_idx = int(self.device_id) if self.device_id and self.device_id.isdigit() else None

            def cb(indata, frames, ti, st):
                self._push_samples(indata[:, 0].astype(np.float32))

            self._sd_stream = sd.InputStream(
                samplerate=12000, channels=1, dtype="float32",
                blocksize=2400, device=dev_idx, callback=cb,
            )
            self._sd_stream.start()
        except ImportError:
            if not shutil.which("parecord"):
                raise RuntimeError("Need sounddevice or parecord for Soft-RX audio tap")
            cmd = ["parecord", "--raw", "--format=s16le", "--rate=12000", "--channels=1", "--latency-msec=100"]
            if self.device_id:
                cmd.append(f"--device={self.device_id}")
            self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            threading.Thread(target=self._pa_reader, daemon=True).start()
        threading.Thread(target=self._scan_loop, daemon=True).start()
        if self.on_log:
            dims_s = sorted(self.priors_by_dims.keys())
            self.on_log(
                f"Soft-RX Turbo Tap active on {self.device_id or 'default'} "
                f"(12 kHz, group={self.group}, priors D={dims_s or 'struct-only'})"
            )

    def _push_samples(self, x: np.ndarray) -> None:
        with self._lock:
            self._ring = np.concatenate([self._ring, x])
            if len(self._ring) > 12000 * 28:
                self._ring = self._ring[-12000 * 28:]

    def _pa_reader(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        while not self._stop.is_set():
            raw = self._proc.stdout.read(4800)  # 200 ms @ 12 kHz s16le
            if not raw:
                break
            n = len(raw) - (len(raw) % 2)
            if n > 0:
                self._push_samples(np.frombuffer(raw[:n], dtype=np.int16).astype(np.float32) / 32768.0)

    def _scan_loop(self) -> None:
        while not self._stop.is_set():
            time.sleep(2.0)
            with self._lock:
                if len(self._ring) < 12000 * 4:
                    continue
                buf = self._ring.copy()
            if float(np.sqrt(np.mean(buf * buf))) < 1e-4:
                continue
            try:
                res = rescue_phonlink_burst_audio(
                    buf, group=self.group, priors_by_dims=self.priors_by_dims,
                    chase_acc=self.chase_acc,
                )
            except Exception as e:
                if self.on_log:
                    self.on_log(f"Soft-RX scan error: {e}")
                continue
            if res is not None and res.rescued_ok > res.std_ok:
                key = (res.burst.burst_id, res.rescued_ok)
                if key not in self._seen_keys:
                    self._seen_keys.add(key)
                    if len(self._seen_keys) > 64:
                        self._seen_keys.clear()
                    if self.on_log:
                        self.on_log(
                            f"Soft-RX Turbo RESCUED burst #{res.burst.burst_id} ({res.submode}, {res.snr_db:+.1f} dB): "
                            f"{res.std_ok}/{res.n_data_cw} -> {res.rescued_ok}/{res.n_data_cw} CRC-verified CWs!"
                        )
                    if self.on_rescue:
                        self.on_rescue(res)

    def stop(self) -> None:
        self._stop.set()
        if self._sd_stream is not None:
            try:
                self._sd_stream.stop()
                self._sd_stream.close()
            except Exception:
                pass
            self._sd_stream = None
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2)
            except Exception:
                pass
            self._proc = None
