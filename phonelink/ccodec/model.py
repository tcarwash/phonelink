"""C codec model: conv+GRU encoder, FSQ bottleneck, bidirectional decoder.

Bits per latent frame = sum(log2(level)); latent rate = 100 Hz / stride.
E.g. stride 4 (25 Hz) with levels (8, 8, 8, 8) = 12 bits = 300 bps,
     stride 8 (12.5 Hz) with levels (8,)*6   = 18 bits = 225 bps.

Architectures:
- "legacy": original tanh Conv+BiGRU (r1..r5 checkpoints load strictly).
- "v2":     SiLU + LayerNorm + dilated residual Conv1d + 2-layer BiGRU,
            supporting per-dimension erasures (MDC), out-of-band cross-utterance
            speaker conditioning ("spk_stats", never in FSQ tokens), and
            training-only Whisper ASR-feature distillation (zero runtime cost).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class Config:
    stride: int = 4                         # 10 ms feature frames per latent frame
    levels: tuple[int, ...] = (8, 8, 8, 8)  # FSQ levels per latent dimension
    hidden: int = 192
    features: int = 20
    speaker_cond: bool = False  # FiLM the decoder on speaker summary (never in tokens)
    speaker_cond_mode: str = "legacy"  # "legacy" (r4), "mlp", "utt_stats", "spk_stats" (40-d OOB mean+std)
    flux_w: float = 0.0         # weight of the cepstral-flux (onset) term
    arch: str = "legacy"        # "legacy" | "v2" | "conformer" | "conformer_stream"
    whisper_dim: int = 0        # >0 adds training-only 50 Hz ASR distillation heads
    stream_lookahead: int = 4   # total latent lookahead frames for conformer_stream (4 @ 12.5Hz = 320ms)
    stream_past: int = 8        # per-layer causal attention window (5*8=40 latents = 3.2s total past)

    @property
    def bits_per_frame(self) -> float:
        return sum(math.log2(l) for l in self.levels)

    @property
    def bps(self) -> float:
        return self.bits_per_frame * 100.0 / self.stride

    def to_dict(self) -> dict:
        d = asdict(self)
        d["levels"] = list(self.levels)
        return d


class FSQ(nn.Module):
    """Finite scalar quantization (Mentzer et al. 2023) with straight-through rounding."""

    def __init__(self, levels):
        super().__init__()
        self.register_buffer("levels", torch.tensor(levels, dtype=torch.float32), persistent=False)

    def bound(self, z):
        half = (self.levels - 1) / 2
        offset = torch.where(self.levels % 2 == 0, 0.5, 0.0)
        shift = torch.atanh(offset / half)
        return torch.tanh(z + shift) * half - offset

    def forward(self, z):
        b = self.bound(z)
        q = b + (torch.round(b) - b).detach()
        return q / (self.levels // 2)          # roughly [-1, 1]

    def indices(self, z):
        """Integer code per dimension, 0..level-1."""
        b = self.bound(z)
        return (torch.round(b) + self.levels // 2).long()

    def from_indices(self, idx):
        half_width = self.levels // 2
        return (idx.float() - half_width) / half_width


# --- Legacy (r1..r5) blocks --------------------------------------------------

class Encoder(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        h = cfg.hidden
        self.inp = nn.Linear(cfg.features, h)
        self.conv1 = nn.Conv1d(h, h, 3, padding=1)
        self.conv2 = nn.Conv1d(h, h, 3, padding=1)
        self.gru = nn.GRU(h, h, batch_first=True, bidirectional=True)
        self.pool = nn.Linear(2 * h * cfg.stride, h)
        self.out = nn.Linear(h, len(cfg.levels))
        self.stride = cfg.stride

    def forward(self, x):                      # (B, T, 20), T % stride == 0
        h = torch.tanh(self.inp(x))
        c = h.transpose(1, 2)
        c = c + torch.tanh(self.conv1(c))
        c = c + torch.tanh(self.conv2(c))
        g, _ = self.gru(c.transpose(1, 2))     # (B, T, 2h)
        B, T, H = g.shape
        g = g.reshape(B, T // self.stride, H * self.stride)
        return self.out(torch.tanh(self.pool(g)))   # (B, T/stride, D)


class Decoder(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        h = cfg.hidden
        self.inp = nn.Linear(len(cfg.levels) + 1, h)
        self.gru1 = nn.GRU(h, h, batch_first=True, bidirectional=True)
        self.up = nn.Linear(2 * h, h * cfg.stride)
        self.gru2 = nn.GRU(h, h, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * h, cfg.features)
        self.stride = cfg.stride
        self.h = h

    def forward(self, q, erased, cond=None):  # q (B, L, D), erased (B, L) bool
        e = erased.float().unsqueeze(-1)    # cond: (B, 4h) or ((B, 4h), (B, 4h)) FiLM scale+shift
        c1, c2 = cond if isinstance(cond, tuple) else (None, cond)
        x = torch.tanh(self.inp(torch.cat([q * (1 - e), e], dim=-1)))
        g, _ = self.gru1(x)
        if c1 is not None:
            g1, b1 = c1.chunk(2, dim=-1)
            g = g * (1 + g1.unsqueeze(1)) + b1.unsqueeze(1)
        u = torch.tanh(self.up(g))             # (B, L, h*stride)
        B, L, _ = u.shape
        g2, _ = self.gru2(u.reshape(B, L * self.stride, self.h))
        if c2 is not None:
            gamma, beta = c2.chunk(2, dim=-1)
            g2 = g2 * (1 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        return self.out(g2)                    # (B, L*stride, 20)


# --- V2 blocks (SiLU + LayerNorm + dilated ResConv + 2-layer BiGRU + MDC) ---

class ResConvBlock(nn.Module):
    def __init__(self, channels: int, kernel: int = 3, dilation: int = 1):
        super().__init__()
        pad = (kernel - 1) * dilation // 2
        self.norm = nn.LayerNorm(channels)
        self.c1 = nn.Conv1d(channels, channels, kernel, padding=pad, dilation=dilation)
        self.c2 = nn.Conv1d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, T, C)
        h = F.silu(self.norm(x)).transpose(1, 2)
        h = self.c2(F.silu(self.c1(h))).transpose(1, 2)
        return x + h


class EncoderV2(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        h = cfg.hidden
        self.stride = cfg.stride
        self.inp = nn.Sequential(nn.Linear(cfg.features, h), nn.LayerNorm(h), nn.SiLU())
        self.blocks = nn.Sequential(
            ResConvBlock(h, 3, dilation=1),
            ResConvBlock(h, 3, dilation=2),
            ResConvBlock(h, 3, dilation=4),
            ResConvBlock(h, 3, dilation=1),
        )
        self.down = nn.Conv1d(h, h, kernel_size=cfg.stride, stride=cfg.stride)
        self.down_norm = nn.LayerNorm(h)
        self.gru = nn.GRU(h, h, num_layers=2, batch_first=True, bidirectional=True)
        self.post = nn.Sequential(
            nn.LayerNorm(2 * h),
            nn.SiLU(),
            nn.Linear(2 * h, h),
            nn.SiLU(),
            nn.Linear(h, len(cfg.levels)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, T, 20)
        h = self.blocks(self.inp(x))
        d = self.down(h.transpose(1, 2)).transpose(1, 2)  # (B, T/stride, h)
        d = F.silu(self.down_norm(d))
        g, _ = self.gru(d)
        return self.post(g)


class DecoderV2(nn.Module):
    """Accepts either frame-level erased (B, L) or per-dimension erased (B, L, D)."""

    def __init__(self, cfg: Config):
        super().__init__()
        h = cfg.hidden
        d = len(cfg.levels)
        self.stride = cfg.stride
        self.h = h
        self.inp = nn.Sequential(nn.Linear(2 * d, h), nn.LayerNorm(h), nn.SiLU())
        self.pre_blocks = nn.Sequential(
            ResConvBlock(h, 3, dilation=1),
            ResConvBlock(h, 3, dilation=2),
        )
        self.gru1 = nn.GRU(h, h, num_layers=2, batch_first=True, bidirectional=True)
        self.up = nn.Linear(2 * h, h * cfg.stride)
        self.up_norm = nn.LayerNorm(h)
        self.post_blocks = nn.Sequential(
            ResConvBlock(h, 3, dilation=1),
            ResConvBlock(h, 3, dilation=2),
            ResConvBlock(h, 3, dilation=4),
        )
        self.gru2 = nn.GRU(h, h, num_layers=2, batch_first=True, bidirectional=True)
        self.out_norm = nn.LayerNorm(2 * h)
        self.out = nn.Linear(2 * h, cfg.features)

    def forward_features(self, q: torch.Tensor, erased: torch.Tensor, cond=None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (y_pred (B, T, 20), g2_hidden (B, T, 2h)) for optional training distillation."""
        if erased.ndim == 2:
            e = erased.float().unsqueeze(-1).expand_as(q)  # (B, L, D)
        else:
            e = erased.float()
        c1, c2 = cond if isinstance(cond, tuple) else (None, cond)
        x = self.pre_blocks(self.inp(torch.cat([q * (1.0 - e), e], dim=-1)))
        g, _ = self.gru1(x)
        if c1 is not None:
            g1, b1 = c1.chunk(2, dim=-1)
            g = g * (1.0 + g1.unsqueeze(1)) + b1.unsqueeze(1)
        B, L, _ = g.shape
        u = F.silu(self.up_norm(self.up(g).reshape(B, L * self.stride, self.h)))
        u = self.post_blocks(u)
        g2, _ = self.gru2(u)
        if c2 is not None:
            gamma, beta = c2.chunk(2, dim=-1)
            g2 = g2 * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        g2n = self.out_norm(g2)
        return self.out(g2n), g2n

    def forward(self, q: torch.Tensor, erased: torch.Tensor, cond=None) -> torch.Tensor:
        y, _ = self.forward_features(q, erased, cond=cond)
        return y


# --- Conformer/RoPE-Transformer blocks (22x faster on ROCm, superior infilling) ---

def _rope_cos_sin(seq_len: int, head_dim: int, device, dtype):
    half = head_dim // 2
    inv = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    ang = torch.outer(pos, inv)
    return torch.cos(ang).to(dtype)[None, None, :, :], torch.sin(ang).to(dtype)[None, None, :, :]


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class ConformerBlock(nn.Module):
    """Pre-norm RoPE Multi-Head Self-Attention + Depthwise-Conv + FFN.

    When causal=True:
      - Depthwise conv uses strictly causal left-padding (0 future frames).
      - Attention uses a bounded sliding window [t - past_window, t + lookahead].
    """

    def __init__(self, d: int, n_heads: int = 4, conv_k: int = 7, *,
                 causal: bool = False, past_window: int = 8, lookahead: int = 0):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.causal = causal
        self.conv_k = conv_k
        self.past_window = past_window
        self.lookahead = lookahead
        self.n1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.n2 = nn.LayerNorm(d)
        self.dw = nn.Conv1d(d, d, conv_k, padding=0 if causal else conv_k // 2, groups=d)
        self.pw1 = nn.Linear(d, 2 * d)
        self.pw2 = nn.Linear(d, d)
        self.n3 = nn.LayerNorm(d)
        self.ff1 = nn.Linear(d, 3 * d)
        self.ff2 = nn.Linear(3 * d, d)

    def _attn_mask(self, L: int, device) -> torch.Tensor | None:
        if not self.causal:
            return None
        q_pos = torch.arange(L, device=device)[:, None]
        k_pos = torch.arange(L, device=device)[None, :]
        # True = allowed to attend
        allowed = (k_pos <= q_pos + self.lookahead) & (k_pos >= q_pos - self.past_window)
        return allowed

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, L, d)
        B, L, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.hd).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.hd).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.hd).transpose(1, 2)
        cos, sin = _rope_cos_sin(L, self.hd, x.device, x.dtype)
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        mask = self._attn_mask(L, x.device)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.proj(attn.transpose(1, 2).reshape(B, L, D))

        # Local depthwise conv + GLU gate (sharpens plosive onsets!)
        c = self.n2(x)
        u, g = self.pw1(c).chunk(2, dim=-1)
        c = (u * torch.sigmoid(g)).transpose(1, 2)
        if self.causal:
            c = F.pad(c, (self.conv_k - 1, 0))
        c = self.dw(c).transpose(1, 2)
        x = x + self.pw2(F.silu(c))

        # FFN
        x = x + self.ff2(F.gelu(self.ff1(self.n3(x))))
        return x


class ConvNeXt1d(nn.Module):
    def __init__(self, d: int, kernel: int = 7, *, causal: bool = False):
        super().__init__()
        self.causal = causal
        self.kernel = kernel
        self.dw = nn.Conv1d(d, d, kernel, padding=0 if causal else kernel // 2, groups=d)
        self.norm = nn.LayerNorm(d)
        self.pw1 = nn.Linear(d, 2 * d)
        self.pw2 = nn.Linear(2 * d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, T, d)
        h = x.transpose(1, 2)
        if self.causal:
            h = F.pad(h, (self.kernel - 1, 0))
        h = self.dw(h).transpose(1, 2)
        h = self.pw2(F.gelu(self.pw1(self.norm(h))))
        return x + h


def _layer_lookaheads(n_layers: int, total_lookahead: int) -> list[int]:
    """Distribute exact total_lookahead across the first layers so total
    receptive-field lookahead equals total_lookahead exactly (e.g. 4 -> [1,1,1,1,0])."""
    la = [0] * n_layers
    rem = max(0, int(total_lookahead))
    i = 0
    while rem > 0:
        la[i % n_layers] += 1
        rem -= 1
        i += 1
    return la


class EncoderConformer(nn.Module):
    def __init__(self, cfg: Config, n_layers: int = 5, *, causal: bool = False):
        super().__init__()
        d = cfg.hidden
        self.stride = cfg.stride
        self.causal = causal
        self.inp = nn.Sequential(nn.Linear(cfg.features, d), nn.LayerNorm(d), nn.GELU())
        self.front = nn.Sequential(ConvNeXt1d(d, 5, causal=causal), ConvNeXt1d(d, 7, causal=causal))
        self.down = nn.Conv1d(d, d, kernel_size=cfg.stride, stride=cfg.stride)
        self.down_norm = nn.LayerNorm(d)
        las = _layer_lookaheads(n_layers, cfg.stream_lookahead) if causal else [0] * n_layers
        ck = 5 if causal else 7
        self.blocks = nn.ModuleList([
            ConformerBlock(d, n_heads=max(4, d // 64), conv_k=ck,
                           causal=causal, past_window=cfg.stream_past, lookahead=las[i])
            for i in range(n_layers)
        ])
        self.out_norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, len(cfg.levels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.front(self.inp(x))
        h = F.gelu(self.down_norm(self.down(h.transpose(1, 2)).transpose(1, 2)))
        for blk in self.blocks:
            h = blk(h)
        return self.out(self.out_norm(h))


class DecoderConformer(nn.Module):
    """RoPE Conformer latent infiller + 100 Hz ConvNeXt synthesizer with FiLM OOB speaker cond."""

    def __init__(self, cfg: Config, n_layers: int = 5, *, causal: bool = False):
        super().__init__()
        d = cfg.hidden
        ldim = len(cfg.levels)
        self.stride = cfg.stride
        self.d = d
        self.causal = causal
        self.inp = nn.Sequential(nn.Linear(2 * ldim, d), nn.LayerNorm(d), nn.GELU())
        las = _layer_lookaheads(n_layers, cfg.stream_lookahead) if causal else [0] * n_layers
        ck = 5 if causal else 7
        self.blocks = nn.ModuleList([
            ConformerBlock(d, n_heads=max(4, d // 64), conv_k=ck,
                           causal=causal, past_window=cfg.stream_past, lookahead=las[i])
            for i in range(n_layers)
        ])
        self.mid_norm = nn.LayerNorm(d)
        self.up = nn.ConvTranspose1d(d, d, kernel_size=cfg.stride, stride=cfg.stride)
        self.up_norm = nn.LayerNorm(d)
        self.post = nn.Sequential(
            ConvNeXt1d(d, 7, causal=causal),
            ConvNeXt1d(d, 5, causal=causal),
            ConvNeXt1d(d, 5, causal=causal),
        )
        self.out_norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, cfg.features)

    def forward_features(self, q: torch.Tensor, erased: torch.Tensor, cond=None) -> tuple[torch.Tensor, torch.Tensor]:
        if erased.ndim == 2:
            e = erased.float().unsqueeze(-1).expand_as(q)
        else:
            e = erased.float()
        c1, c2 = cond if isinstance(cond, tuple) else (None, cond)
        h = self.inp(torch.cat([q * (1.0 - e), e], dim=-1))
        for blk in self.blocks:
            h = blk(h)
        h = self.mid_norm(h)
        if c1 is not None:
            # c1 has shape (B, 4*d) from spk_net; slice to (B, 2*d) for d-dim FiLM
            g1, b1 = c1[:, : 2 * self.d].chunk(2, dim=-1)
            h = h * (1.0 + g1.unsqueeze(1)) + b1.unsqueeze(1)
        u = F.gelu(self.up_norm(self.up(h.transpose(1, 2)).transpose(1, 2)))
        u = self.post(u)
        if c2 is not None:
            g2, b2 = c2[:, : 2 * self.d].chunk(2, dim=-1)
            u = u * (1.0 + g2.unsqueeze(1)) + b2.unsqueeze(1)
        un = self.out_norm(u)
        return self.out(un), un

    def forward(self, q: torch.Tensor, erased: torch.Tensor, cond=None) -> torch.Tensor:
        y, _ = self.forward_features(q, erased, cond=cond)
        return y


class CCodec(nn.Module):
    """With speaker_cond, the decoder is FiLM-conditioned (never in FSQ tokens):
    - "legacy" (r4): linear on mean-pooled latents -> gru2.
    - "mlp": 2-layer MLP on erasure-masked mean+std latents -> gru1 and gru2.
    - "utt_stats": 2-layer MLP on out-of-band 20-d mean features -> gru1 and gru2.
    - "spk_stats": 2-layer MLP on out-of-band 40-d speaker (mean, std) -> gru1 and gru2.
                   Uses a learned neutral speaker vector when spk_vec is omitted."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        if cfg.arch == "legacy":
            self.enc = Encoder(cfg)
            self.dec = Decoder(cfg)
        elif cfg.arch == "v2":
            self.enc = EncoderV2(cfg)
            self.dec = DecoderV2(cfg)
        elif cfg.arch == "conformer":
            self.enc = EncoderConformer(cfg, causal=False)
            self.dec = DecoderConformer(cfg, causal=False)
        elif cfg.arch == "conformer_stream":
            self.enc = EncoderConformer(cfg, causal=True)
            self.dec = DecoderConformer(cfg, causal=True)
        else:
            raise ValueError(f"unknown arch: {cfg.arch!r}")
        self.fsq = FSQ(cfg.levels)

        if cfg.speaker_cond:
            mode = cfg.speaker_cond_mode
            if mode == "legacy":
                self.spk = nn.Linear(len(cfg.levels), 4 * cfg.hidden)
            elif mode in ("mlp", "utt_stats", "spk_stats"):
                if mode == "mlp":
                    in_dim = 2 * len(cfg.levels)
                elif mode == "utt_stats":
                    in_dim = cfg.features
                else:
                    in_dim = 2 * cfg.features
                self.spk_net = nn.Sequential(
                    nn.Linear(in_dim, cfg.hidden),
                    nn.SiLU(),
                    nn.Linear(cfg.hidden, cfg.hidden),
                    nn.SiLU(),
                    nn.Linear(cfg.hidden, 8 * cfg.hidden),
                ) if cfg.arch in ("v2", "conformer", "conformer_stream") else nn.Sequential(
                    nn.Linear(in_dim, cfg.hidden),
                    nn.SiLU(),
                    nn.Linear(cfg.hidden, 8 * cfg.hidden),
                )
                if mode == "spk_stats":
                    # Default neutral speaker stats (updated from dataset mean/std during training)
                    self.register_buffer("neutral_spk", torch.zeros(in_dim, dtype=torch.float32))
            else:
                raise ValueError(f"unknown speaker_cond_mode: {mode}")

        if cfg.whisper_dim > 0:
            # Training-only ASR distillation heads (50 Hz targets; unused at inference)
            dec_feat_dim = cfg.hidden if cfg.arch in ("conformer", "conformer_stream") else 2 * cfg.hidden
            self.w_dec_head = nn.Sequential(
                nn.Conv1d(dec_feat_dim, cfg.hidden, kernel_size=2, stride=2),
                nn.SiLU(),
                nn.Conv1d(cfg.hidden, cfg.whisper_dim, kernel_size=1),
            )
            # Direct latent -> 50 Hz Whisper head (pushes phonetic gradients straight into FSQ!)
            up_factor = cfg.stride // 2
            self.w_lat_head = nn.Sequential(
                nn.Linear(len(cfg.levels), cfg.hidden),
                nn.SiLU(),
                nn.Linear(cfg.hidden, cfg.whisper_dim * up_factor),
            )

    @staticmethod
    def _masked_mean_std(q, erased):
        if erased.ndim == 2:
            mask = (~erased).float().unsqueeze(-1)
        else:
            mask = (~erased).float()
        denom = mask.sum(dim=1).clamp_min(1.0)
        mean = (q * mask).sum(dim=1) / denom
        var = (((q - mean.unsqueeze(1)) ** 2) * mask).sum(dim=1) / denom
        return torch.cat([mean, torch.sqrt(var + 1e-6)], dim=-1)

    @staticmethod
    def compute_spk_stats(x: torch.Tensor) -> torch.Tensor:
        """(B, T, 20) -> (B, 40) concatenation of per-utterance mean and std."""
        return torch.cat([x.mean(dim=1), x.std(dim=1).clamp_min(1e-4)], dim=-1)

    def _film(self, q, erased=None, spk_vec=None):
        if not self.cfg.speaker_cond:
            return None
        mode = self.cfg.speaker_cond_mode
        if mode == "legacy":
            return torch.tanh(self.spk(q.mean(dim=1)))
        if mode == "mlp":
            if erased is None:
                erased = torch.zeros(q.shape[:2], dtype=torch.bool, device=q.device)
            stats = self._masked_mean_std(q, erased)
            out = torch.tanh(self.spk_net(stats))
            return out.chunk(2, dim=-1)
        if mode == "spk_stats":
            if spk_vec is None:
                spk_vec = self.neutral_spk.unsqueeze(0).expand(q.shape[0], -1)
            out = torch.tanh(self.spk_net(spk_vec))
            return out.chunk(2, dim=-1)
        # utt_stats
        if spk_vec is None:
            spk_vec = torch.zeros(q.shape[0], self.cfg.features, device=q.device, dtype=q.dtype)
        out = torch.tanh(self.spk_net(spk_vec))
        return out.chunk(2, dim=-1)

    def forward_with_aux(self, x: torch.Tensor, erased=None, spk_vec=None):
        """Training forward returning (y_pred, w_dec_pred, w_lat_pred)."""
        q = self.fsq(self.enc(x))
        if erased is None:
            erased = torch.zeros(q.shape[:2], dtype=torch.bool, device=q.device)
        if self.cfg.speaker_cond and spk_vec is None:
            if self.cfg.speaker_cond_mode == "utt_stats":
                spk_vec = x.mean(dim=1)
            elif self.cfg.speaker_cond_mode == "spk_stats":
                spk_vec = self.compute_spk_stats(x)
        cond = self._film(q, erased, spk_vec)
        if self.cfg.arch in ("v2", "conformer", "conformer_stream"):
            y, g2 = self.dec.forward_features(q, erased, cond)
        else:
            y, g2 = self.dec(q, erased, cond), None
        w_dec, w_lat = None, None
        if self.cfg.whisper_dim > 0 and g2 is not None:
            w_dec = self.w_dec_head(g2.transpose(1, 2)).transpose(1, 2)  # (B, T//2, W)
            up_factor = self.cfg.stride // 2
            B, L, _ = q.shape
            w_lat = self.w_lat_head(q).reshape(B, L * up_factor, self.cfg.whisper_dim)
        return y, w_dec, w_lat

    def forward(self, x, erased=None, spk_vec=None):
        y, _, _ = self.forward_with_aux(x, erased=erased, spk_vec=spk_vec)
        return y

    @torch.no_grad()
    def encode_indices(self, x):
        return self.fsq.indices(self.enc(x))

    @torch.no_grad()
    def decode_indices(self, idx, erased=None, spk_vec=None):
        q = self.fsq.from_indices(idx)
        if erased is None:
            erased = torch.zeros(q.shape[:2], dtype=torch.bool, device=q.device)
        return self.dec(q, erased, self._film(q, erased, spk_vec))

    @torch.no_grad()
    def decode_soft(self, q_soft, uncertainty=None, spk_vec=None):
        """Decode continuous soft FSQ expectations `q_soft` (B, L, D) with per-frame
        or per-dim `uncertainty` in [0, 1] (0 = exact CRC-verified, 1 = completely erased)."""
        if uncertainty is None:
            uncertainty = torch.zeros(q_soft.shape[:2], dtype=q_soft.dtype, device=q_soft.device)
        return self.dec(q_soft, uncertainty, self._film(q_soft, uncertainty, spk_vec))


def distortion_loss(y_true, y_pred, flux_w: float = 0.0):
    """RADE's feature loss (radae_base.distortion_loss, 20-feature case),
    plus an optional cepstral-flux term that penalizes smeared onsets."""
    ceps = y_pred[..., :18] - y_true[..., :18]
    pitch = 2 * (y_pred[..., 18:19] - y_true[..., 18:19])
    corr = y_pred[..., 19:20] - y_true[..., 19:20]
    pitch_weight = F.relu(y_true[..., 19:20] + 0.5) ** 2
    base = torch.mean(ceps ** 2 + 3.0 * (10 / 18) * torch.abs(pitch) * pitch_weight
                      + (1 / 18) * corr ** 2)
    if flux_w:
        d_true = y_true[:, 1:, :18] - y_true[:, :-1, :18]
        d_pred = y_pred[:, 1:, :18] - y_pred[:, :-1, :18]
        return base + flux_w * torch.mean((d_true - d_pred) ** 2)
    return base


def whisper_distill_loss(w_pred: torch.Tensor, w_true: torch.Tensor) -> torch.Tensor:
    """Combined Smooth-L1 + cosine distance against 50 Hz PCA-whitened Whisper targets."""
    l1 = F.smooth_l1_loss(w_pred, w_true)
    cos = 1.0 - F.cosine_similarity(w_pred, w_true, dim=-1).mean()
    return l1 + cos


def random_erasures(batch: int, frames: int, *, max_rate: float = 0.5, span=(1, 8),
                    clean_prob: float = 0.3, generator=None, device=None) -> torch.Tensor:
    """Per sequence: with clean_prob no erasures, else random spans covering up to
    max_rate of the latent frames (span lengths in latent frames)."""
    erased = torch.zeros(batch, frames, dtype=torch.bool)
    for b in range(batch):
        if torch.rand((), generator=generator) < clean_prob:
            continue
        target = int(frames * float(torch.rand((), generator=generator)) * max_rate)
        while int(erased[b].sum()) < target:
            n = int(torch.randint(span[0], span[1] + 1, (), generator=generator))
            s = int(torch.randint(0, max(1, frames - n + 1), (), generator=generator))
            erased[b, s:s + n] = True
    return erased.to(device) if device is not None else erased


def random_mixed_erasures(
    batch: int, frames: int, dims: int, *,
    clean_prob: float = 0.35, generator=None, device=None,
) -> torch.Tensor:
    """Mixed (B, L, D) erasure geometry for v2 training:
    - clean_prob: 0% erasures
    - 1/3 of lossy: stride-interleaved single-frame erasures (packet loss 10..65%)
    - 1/3 of lossy: MDC per-dimension independent erasures (dim loss 15..67%)
    - 1/3 of lossy: contiguous multi-frame spans (1..10 frames, up to 45%)
    """
    erased = torch.zeros(batch, frames, dims, dtype=torch.bool)
    for b in range(batch):
        if torch.rand((), generator=generator) < clean_prob:
            continue
        mode = int(torch.randint(0, 3, (), generator=generator))
        if mode == 0:
            # Interleaved packet drops (stride k in 3..10)
            k = int(torch.randint(3, 11, (), generator=generator))
            p_drop = float(torch.empty(()).uniform_(0.1, 0.65, generator=generator))
            lost_pk = torch.rand(k, generator=generator) < p_drop
            erased[b] = lost_pk[torch.arange(frames) % k].unsqueeze(-1).expand(frames, dims)
        elif mode == 1:
            # MDC per-dimension packet drops
            k = int(torch.randint(3, 11, (), generator=generator))
            p_drop = float(torch.empty(()).uniform_(0.15, 0.67, generator=generator))
            lost_pk = torch.rand(k, generator=generator) < p_drop
            step = max(1, k // max(1, dims))
            t = torch.arange(frames)
            for d in range(dims):
                erased[b, :, d] = lost_pk[(t + d * step) % k]
        else:
            target = int(frames * float(torch.rand((), generator=generator)) * 0.45)
            while int(erased[b, :, 0].sum()) < target:
                n = int(torch.randint(1, 11, (), generator=generator))
                s = int(torch.randint(0, max(1, frames - n + 1), (), generator=generator))
                erased[b, s:s + n, :] = True
    return erased.to(device) if device is not None else erased
