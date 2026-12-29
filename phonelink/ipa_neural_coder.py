"""0x65 Neural Arithmetic Coder using TinyIPALM (~1.92 b/sym, ~29 bps Voice-Actor IPA).

Pure-PyTorch 32-bit range/arithmetic coder driven step-by-step by the deterministic
105K-param causal GRU `TinyIPALM` (`demo/ccodec/runs/ipa-lm-tiny/best.pt`).
Encoder and decoder run the exact same quantized integer CDF at each step, so
round-trip decoding is bit-exact and deterministic across CPUs.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from .air_proto import _crc8

MAGIC_IPA_INNER_V3 = 0x65  # Neural TinyIPALM arithmetic-coded IPA (~29 bps!)

_AC_BITS = 32
_AC_TOP = 1 << _AC_BITS
_AC_HALF = 1 << (_AC_BITS - 1)
_AC_QUARTER = 1 << (_AC_BITS - 2)
_AC_THREE_Q = 3 * _AC_QUARTER

_QUANT_TOTAL = 1 << 14  # 16384 quantized mass per step


def _quant_cdf(probs_np: np.ndarray) -> tuple[np.ndarray, int]:
    """Convert 1-D float probability vector (len V+1 incl ESC) to exact integer CDF."""
    p = np.asarray(probs_np, dtype=np.float64)
    p = np.maximum(p, 1e-7)
    p /= p.sum()
    q = np.maximum(1, np.floor(p * _QUANT_TOTAL).astype(np.int64))
    cum = np.zeros(len(q) + 1, dtype=np.int64)
    cum[1:] = np.cumsum(q)
    return cum, int(cum[-1])


class NeuralIPACoder:
    """Deterministic encoder/decoder wrapping a trained TinyIPALM checkpoint."""

    def __init__(self, ckpt_path: Path):
        from scripts.train_ipa_lm import TinyIPALM

        d = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.model = TinyIPALM(**d["cfg"])
        self.model.load_state_dict(d["state"])
        self.model.eval()
        self.vocab: list[int] = [int(x) for x in d["vocab"]]
        self.sym_to_idx: dict[int, int] = {s: i for i, s in enumerate(self.vocab)}
        self.V = len(self.vocab)
        self.esc_idx = self.V
        self.bos_idx = self.V

    def _step_cdf(self, ctx_tok: int, h: torch.Tensor | None):
        x = torch.tensor([[ctx_tok]], dtype=torch.long)
        with torch.inference_mode():
            logits, h_new = self.model(x, h)
            probs = F.softmax(logits[0, 0], dim=-1).cpu().numpy()
        # Append tiny ESC probability mass (weight ~1e-4)
        p_ext = np.concatenate([probs * (1.0 - 1e-4), np.array([1e-4], dtype=np.float32)])
        cum, tot = _quant_cdf(p_ext)
        return cum, tot, h_new

    def encode(self, ids: list[int], tempo_code: int = 1) -> bytes:
        lo, hi = 0, _AC_TOP - 1
        pending = 0
        out_bits: list[int] = []

        def _emit(bit: int) -> None:
            nonlocal pending
            out_bits.append(bit)
            inv = bit ^ 1
            while pending > 0:
                out_bits.append(inv)
                pending -= 1

        ctx = self.bos_idx
        h = None
        raw_esc: list[int] = []
        for tok in ids:
            cum, tot, h = self._step_cdf(ctx, h)
            s_idx = self.sym_to_idx.get(int(tok))
            if s_idx is None:
                s_idx = self.esc_idx
                raw_esc.append(int(tok) & 0xFF)
                next_ctx = self.bos_idx
            else:
                next_ctx = s_idx
            rng = hi - lo + 1
            c_lo = int(cum[s_idx])
            c_hi = int(cum[s_idx + 1])
            hi = lo + (rng * c_hi) // tot - 1
            lo = lo + (rng * c_lo) // tot
            while True:
                if hi < _AC_HALF:
                    _emit(0)
                    lo <<= 1
                    hi = (hi << 1) | 1
                elif lo >= _AC_HALF:
                    _emit(1)
                    lo = (lo - _AC_HALF) << 1
                    hi = ((hi - _AC_HALF) << 1) | 1
                elif lo >= _AC_QUARTER and hi < _AC_THREE_Q:
                    pending += 1
                    lo = (lo - _AC_QUARTER) << 1
                    hi = ((hi - _AC_QUARTER) << 1) | 1
                else:
                    break
            ctx = next_ctx

        pending += 1
        _emit(0 if lo < _AC_QUARTER else 1)

        pad = (-len(out_bits)) % 8
        if pad:
            out_bits.extend([0] * pad)
        bit_bytes = bytearray()
        for i in range(0, len(out_bits), 8):
            b = 0
            for j in range(8):
                b = (b << 1) | out_bits[i + j]
            bit_bytes.append(b)
        n = len(ids)
        hdr = bytes([
            MAGIC_IPA_INNER_V3,
            ((tempo_code & 3) << 6) | ((n >> 8) & 0x3F),
            n & 0xFF,
            len(raw_esc) & 0xFF,
        ])
        body = hdr + bytes(raw_esc) + bytes(bit_bytes)
        return body + bytes([_crc8(body)])

    def decode(self, frame: bytes) -> tuple[list[int], int]:
        body, crc = frame[:-1], frame[-1]
        if len(frame) < 5 or body[0] != MAGIC_IPA_INNER_V3 or _crc8(body) != crc:
            raise ValueError("corrupt 0x65 neural IPA frame or CRC mismatch")
        tempo_code = (body[1] >> 6) & 3
        n = ((body[1] & 0x3F) << 8) | body[2]
        n_esc = body[3]
        raw_esc = list(body[4:4 + n_esc])
        data = body[4 + n_esc:]

        bits: list[int] = []
        for b in data:
            for sh in range(7, -1, -1):
                bits.append((b >> sh) & 1)
        pos = 0

        def _read_bit() -> int:
            nonlocal pos
            if pos < len(bits):
                v = bits[pos]
                pos += 1
                return v
            return 0

        lo, hi = 0, _AC_TOP - 1
        code = 0
        for _ in range(_AC_BITS):
            code = (code << 1) | _read_bit()

        ctx = self.bos_idx
        h = None
        out: list[int] = []
        esc_pos = 0
        for _ in range(n):
            cum, tot, h = self._step_cdf(ctx, h)
            rng = hi - lo + 1
            val = ((code - lo + 1) * tot - 1) // rng
            s_idx = int(np.searchsorted(cum, val, side="right")) - 1
            s_idx = max(0, min(self.esc_idx, s_idx))
            c_lo = int(cum[s_idx])
            c_hi = int(cum[s_idx + 1])
            hi = lo + (rng * c_hi) // tot - 1
            lo = lo + (rng * c_lo) // tot
            while True:
                if hi < _AC_HALF:
                    lo <<= 1
                    hi = (hi << 1) | 1
                    code = (code << 1) | _read_bit()
                elif lo >= _AC_HALF:
                    lo = (lo - _AC_HALF) << 1
                    hi = ((hi - _AC_HALF) << 1) | 1
                    code = ((code - _AC_HALF) << 1) | _read_bit()
                elif lo >= _AC_QUARTER and hi < _AC_THREE_Q:
                    lo = (lo - _AC_QUARTER) << 1
                    hi = ((hi - _AC_QUARTER) << 1) | 1
                    code = ((code - _AC_QUARTER) << 1) | _read_bit()
                else:
                    break
            if s_idx == self.esc_idx:
                out.append(raw_esc[esc_pos])
                esc_pos += 1
                ctx = self.bos_idx
            else:
                out.append(self.vocab[s_idx])
                ctx = s_idx
        return out, tempo_code
