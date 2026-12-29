"""Multi-dimension leave-one-out speech token prior for Turbo-JSCD rescue.

Supports arbitrary D-dimension 8-level Gray FSQ codecs (e.g., D=6 @ 12.5 Hz =
225 bps `r8-stream`, D=4 @ 12.5 Hz = 150 bps `r9-stream`) with zero external
experiment-script dependencies.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from .air_proto import GRAY_BITS

LVL_BITS = GRAY_BITS.astype(np.uint8)                 # (8, 3)
LVL_SIGN = (1.0 - 2.0 * LVL_BITS.astype(np.float32))  # (8, 3)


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
        self.head = nn.Sequential(
            nn.Linear(2 * hidden + dims * 8 + dims, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 8),
        )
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
        ctx = torch.cat([ctx_f, ctx_b], dim=-1)

        ctx_d = ctx.unsqueeze(2).expand(B, L, self.dims, 2 * self.hidden)
        masked_curr = soft_probs.unsqueeze(2) * self.dim_mask.view(1, 1, self.dims, self.dims * 8)
        d_eye = self.dim_eye.view(1, 1, self.dims, self.dims).expand(B, L, self.dims, self.dims)
        return self.head(torch.cat([ctx_d, masked_curr, d_eye], dim=-1))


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
    llr = np.clip(bit_llrs_in, -16.0, 16.0) * float(cross_bit_weight)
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


def load_multidim_prior(ckpt_path: Path | str, device: torch.device | str = "cpu") -> tuple[MultiDimTokenPriorNet, int]:
    """Load a trained MultiDimTokenPriorNet checkpoint."""
    d = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    net = MultiDimTokenPriorNet(dims=int(d["dims"]), hidden=int(d["hidden"]), layers=int(d["layers"]))
    net.load_state_dict(d["state"])
    return net.to(torch.device(device)).eval(), int(d["dims"])
