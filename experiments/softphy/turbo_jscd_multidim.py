"""Generalized Multi-Dimension Turbo-JSCD for 12.5 Hz / D-dim FSQ codecs (r7, r8, r9).

Supports any D dimensions x 3 Gray bits/dim (e.g., D=6 -> 18 bits @ 12.5 Hz = 225 bps,
or D=4 -> 12 bits @ 12.5 Hz = 150 bps) without 8^D state explosion!

Key architecture (`MultiDimTokenPriorNet`):
- Strictly leave-one-out temporal context: forward GRU(0..t-1) + backward GRU(t+1..L-1)
  over (B, L, D*8) soft level probabilities.
- Cross-dimension leave-one-dim-out head: for each dim d in 0..D-1, concatenates
  [temporal_ctx_t, frame_t_probs with dim d strictly zeroed] -> 8 logits for
  P_ext(level_{t,d} in 0..7 | all frames != t, all dims != d).
- Mathematically 100% extrinsic to (t, d) while exploiting BOTH temporal context
  AND cross-dimension correlation within frame t (super synergistic with MDC!).
- Exact 8-level MAP bit-level extrinsic marginalization over the 3 Gray bits of each dim.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "experiments/softphy", "/storage5/dev/Data2G"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from data2g import codes, config  # noqa: E402
from turbo_jscd import (  # noqa: E402
    GRAY_BITS,
    INV_GRAY,
    LDPCResult,
    ldpc_decode_with_prior,
    payload_bit_slots,
)

# 8-level Gray sign matrix: (8, 3), +1 for bit 0, -1 for bit 1
LVL_BITS = GRAY_BITS.astype(np.uint8)                  # (8, 3)
LVL_SIGN = (1.0 - 2.0 * LVL_BITS.astype(np.float32))   # (8, 3)


class MultiDimPacketMapper:
    """Bijective mapper between (L, D, 3) Gray FSQ bits and (n_cw, pb_bits) LDPC payloads."""

    def __init__(self, spec: config.SubmodeSpec, n_frames: int, dims: int,
                 mode: str = "interleave", n_cw: int | None = None):
        self.spec = spec
        self.n_frames = int(n_frames)
        self.dims = int(dims)
        self.bits_per_frame = self.dims * 3
        self.mode = mode
        self.pb = codes.payload_bytes(spec)
        self.pb_bits = 8 * self.pb
        self.total_bits = self.n_frames * self.bits_per_frame

        if n_cw is None:
            frames_per_cw = self.pb_bits // self.bits_per_frame
            self.n_cw = max(1, int(math.ceil(self.n_frames / frames_per_cw)))
        else:
            self.n_cw = int(n_cw)
        if self.n_cw * self.pb_bits < self.total_bits:
            raise ValueError(f"n_cw={self.n_cw} cannot hold {self.total_bits} bits")

        cw_of = np.empty((self.n_frames, self.dims, 3), dtype=np.int64)
        pos_of = np.empty((self.n_frames, self.dims, 3), dtype=np.int64)
        sent_slots, punct_slots = payload_bit_slots(spec)
        hub_slots = np.concatenate([punct_slots, sent_slots])
        cursor = np.zeros(self.n_cw, dtype=np.int64)

        if mode == "interleave":
            for t in range(self.n_frames):
                c = t % self.n_cw
                for d in range(self.dims):
                    for b in range(3):
                        cw_of[t, d, b] = c
                        pos_of[t, d, b] = cursor[c]
                        cursor[c] += 1
        elif mode == "mdc_hub":
            # Spread D dims of frame t across distinct codewords + MSBs on punctured hubs!
            for b in (0, 1, 2):
                for t in range(self.n_frames):
                    for d in range(self.dims):
                        c = (t + d) % self.n_cw
                        cw_of[t, d, b] = c
                        pos_of[t, d, b] = hub_slots[cursor[c]]
                        cursor[c] += 1
        else:
            raise ValueError(f"unknown mode: {mode!r}")

        self.cw_of = cw_of
        self.pos_of = pos_of

    def pack(self, idx: np.ndarray) -> list[bytes]:
        bits = GRAY_BITS[np.asarray(idx, dtype=np.int64)]  # (L, D, 3)
        grid = np.zeros((self.n_cw, self.pb_bits), dtype=np.uint8)
        grid[self.cw_of, self.pos_of] = bits
        return [np.packbits(grid[c]).tobytes() for c in range(self.n_cw)]

    def unpack_llrs(self, cw_info_llrs: np.ndarray) -> np.ndarray:
        return np.asarray(cw_info_llrs, dtype=np.float32)[self.cw_of, self.pos_of]

    def pack_prior_llrs(self, bit_prior_llrs: np.ndarray, *, pad_prior: float = 0.0) -> np.ndarray:
        out = np.zeros((self.n_cw, self.spec.k), dtype=np.float32)
        filled = np.zeros((self.n_cw, self.pb_bits), dtype=bool)
        out[self.cw_of, self.pos_of] = np.asarray(bit_prior_llrs, dtype=np.float32)
        filled[self.cw_of, self.pos_of] = True
        if pad_prior != 0.0:
            out[:, : self.pb_bits][~filled] = float(pad_prior)
        return out


class MultiDimTokenPriorNet(nn.Module):
    """Strictly leave-one-frame-out + leave-one-dim-out prior for D-dim 8-level FSQ."""

    def __init__(self, dims: int = 6, hidden: int = 256, layers: int = 2):
        super().__init__()
        self.dims = dims
        self.hidden = hidden
        self.layers = layers
        self.inp = nn.Sequential(nn.Linear(dims * 8, hidden), nn.SiLU())
        self.fwd = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True, dropout=0.0)
        self.bwd = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True, dropout=0.0)
        # Per-dim head takes [temporal_ctx (2H), masked_curr_probs (D*8), dim_onehot (D)]
        self.head = nn.Sequential(
            nn.Linear(2 * hidden + dims * 8 + dims, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 8),
        )
        # Precompute mask (D, D*8) that zeroes dim d's 8 slots + dim onehot (D, D)
        mask = torch.ones(dims, dims, 8)
        for d in range(dims):
            mask[d, d, :] = 0.0
        self.register_buffer("dim_mask", mask.reshape(dims, dims * 8), persistent=False)
        self.register_buffer("dim_eye", torch.eye(dims), persistent=False)

    def forward(self, soft_probs: torch.Tensor) -> torch.Tensor:
        """soft_probs: (B, L, D*8) -> logits: (B, L, D, 8), strictly extrinsic to (t, d)."""
        B, L, _ = soft_probs.shape
        x = self.inp(soft_probs)
        z = torch.zeros(B, 1, self.hidden, device=x.device, dtype=x.dtype)

        h_f, _ = self.fwd(x)
        ctx_f = torch.cat([z, h_f[:, :-1, :]], dim=1)
        h_b, _ = self.bwd(torch.flip(x, dims=[1]))
        h_b = torch.flip(h_b, dims=[1])
        ctx_b = torch.cat([h_b[:, 1:, :], z], dim=1)
        ctx = torch.cat([ctx_f, ctx_b], dim=-1)  # (B, L, 2H)

        # Broadcast across D dims in one vectorized pass: (B, L, D, ...)
        ctx_d = ctx.unsqueeze(2).expand(B, L, self.dims, 2 * self.hidden)
        masked_curr = soft_probs.unsqueeze(2) * self.dim_mask.view(1, 1, self.dims, self.dims * 8)
        d_eye = self.dim_eye.view(1, 1, self.dims, self.dims).expand(B, L, self.dims, self.dims)
        return self.head(torch.cat([ctx_d, masked_curr, d_eye], dim=-1))  # (B, L, D, 8)


def bit_llrs_to_dim_probs_nd(bit_llrs: np.ndarray) -> np.ndarray:
    """(L, D, 3) bit LLRs -> (L, D*8) soft level probabilities."""
    L, D, _ = bit_llrs.shape
    llr = np.clip(np.asarray(bit_llrs, dtype=np.float32), -20.0, 20.0)
    p1 = 1.0 / (1.0 + np.exp(llr))
    p0 = 1.0 - p1
    gb = GRAY_BITS[None, None, :, :]
    p_lvl = np.prod(np.where(gb == 1, p1[:, :, None, :], p0[:, :, None, :]), axis=-1)
    p_lvl = p_lvl / np.maximum(p_lvl.sum(axis=-1, keepdims=True), 1e-12)
    return p_lvl.reshape(L, D * 8).astype(np.float32)


def exact_map_bit_extrinsics_nd(
    log_prior_d8: np.ndarray,
    bit_llrs_in: np.ndarray,
    *,
    cross_bit_weight: float = 0.85,
) -> np.ndarray:
    """Exact 8-level MAP bit extrinsics for (L, D, 8) log-priors and (L, D, 3) bit LLRs."""
    L, D, _ = log_prior_d8.shape
    llr = np.clip(bit_llrs_in, -16.0, 16.0) * float(cross_bit_weight)  # (L, D, 3)
    # Total bit LL for each of 8 levels: (L, D, 3) @ (3, 8) -> (L, D, 8)
    tot_ll = 0.5 * np.einsum("ldb,kb->ldk", llr, LVL_SIGN)
    joint = log_prior_d8 + tot_ll

    out = np.empty((L, D, 3), dtype=np.float32)
    for j in range(3):
        l_excl = joint - 0.5 * llr[:, :, j:j + 1] * LVL_SIGN[None, None, :, j]
        mask0 = (LVL_BITS[:, j] == 0)
        l0 = l_excl[:, :, mask0]
        l1 = l_excl[:, :, ~mask0]
        m0 = l0.max(axis=-1, keepdims=True)
        m1 = l1.max(axis=-1, keepdims=True)
        s0 = m0[..., 0] + np.log(np.maximum(np.exp(l0 - m0).sum(axis=-1), 1e-30))
        s1 = m1[..., 0] + np.log(np.maximum(np.exp(l1 - m1).sum(axis=-1), 1e-30))
        out[:, :, j] = s0 - s1
    return out


def turbo_jscd_decode_nd(
    spec: config.SubmodeSpec,
    soft_data: np.ndarray,
    mapper: MultiDimPacketMapper,
    prior_net: MultiDimTokenPriorNet,
    device: torch.device,
    *,
    cw_indices: np.ndarray,
    rounds: int = 4,
    ldpc_iters: int = codes.LDPC_ITERS,
    damping: float = 0.75,
    prior_scale: float = 0.85,
    prior_clamp: float = 8.0,
) -> tuple[LDPCResult, np.ndarray, list[int]]:
    """Iterative Turbo-JSCD for arbitrary D-dim FSQ codecs (e.g. r7/r8 D=6, r9 D=4)."""
    B = soft_data.shape[0]
    res = ldpc_decode_with_prior(spec, soft_data, prior_info_llr=None, cw_indices=cw_indices, iters=ldpc_iters)
    locked_ok = res.crc_ok.copy()
    locked_pay = list(res.payloads)
    best_post = res.post_info_llr.copy()
    best_ext = res.ext_info_llr.copy()
    hist = [int(locked_ok.sum())]

    def locked_llrs(post_arr: np.ndarray) -> np.ndarray:
        out = post_arr.copy()
        pb_bits = 8 * codes.payload_bytes(spec)
        for c in range(B):
            if locked_ok[c]:
                bits = np.unpackbits(np.frombuffer(locked_pay[c], dtype=np.uint8))[:pb_bits]
                out[c, :pb_bits] = np.where(bits == 0, 12.0, -12.0)
        return out

    prev_prior = np.zeros((B, spec.k), dtype=np.float32)
    for r in range(rounds):
        if locked_ok.all():
            hist.append(int(locked_ok.sum()))
            continue
        cw_belief = locked_llrs(best_post)
        speech_post = mapper.unpack_llrs(cw_belief)  # (L, D, 3)
        cw_no_prior = locked_llrs(res.ch_info_llr + best_ext)
        speech_no_prior = mapper.unpack_llrs(cw_no_prior)

        probs = bit_llrs_to_dim_probs_nd(speech_post)  # (L, D*8)
        with torch.inference_mode():
            logits = prior_net(torch.from_numpy(probs).unsqueeze(0).to(device)).squeeze(0).cpu().numpy()  # (L, D, 8)
        m = logits.max(axis=-1, keepdims=True)
        log_prior = logits - m - np.log(np.exp(logits - m).sum(axis=-1, keepdims=True))

        bit_ext = exact_map_bit_extrinsics_nd(log_prior, speech_no_prior)
        cw_prior = mapper.pack_prior_llrs(bit_ext * prior_scale)
        cw_prior = damping * cw_prior + (1.0 - damping) * prev_prior if r > 0 else cw_prior
        prev_prior = cw_prior

        fail_idx = np.flatnonzero(~locked_ok)
        sub = ldpc_decode_with_prior(
            spec, soft_data[fail_idx], prior_info_llr=cw_prior[fail_idx],
            cw_indices=cw_indices[fail_idx], iters=ldpc_iters, prior_clamp=prior_clamp,
        )
        for li, c in enumerate(fail_idx):
            best_post[c] = sub.post_info_llr[li]
            best_ext[c] = sub.ext_info_llr[li]
            if sub.crc_ok[li]:
                locked_ok[c] = True
                locked_pay[c] = sub.payloads[li]
        hist.append(int(locked_ok.sum()))

    final_cw = locked_llrs(best_post)
    final_res = LDPCResult(
        payloads=locked_pay, crc_ok=locked_ok, converged=locked_ok,
        post_info_llr=final_cw, ext_info_llr=best_ext, ch_info_llr=res.ch_info_llr,
    )
    return final_res, mapper.unpack_llrs(final_cw), hist
