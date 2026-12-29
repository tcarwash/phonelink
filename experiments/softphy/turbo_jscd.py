"""Iterative Joint Source-Channel Decoding (Turbo-JSCD) for Phonelink + Data2G LDPC.

Leaves upstream Data2G (/storage5/dev/Data2G) completely read-only and untouched.

Key upgrades over experiments/softphy/data2g_soft_ldpc_demo.py:
1. True full-column LDPC BP posteriors: extracts exact variable-node a-posteriori
   LLRs for ALL k info columns, including the 2*Z punctured systematic hub columns
   (88/320 bits = 27.5% on n10-qpsk-r1/3), eliminating the +/-8.0 hard-clamp bug.
2. Full-column prior injection: adds extrinsic speech-prior LLRs directly onto
   ALL k info columns in the LDPC variable-node domain (including punctured hubs)
   with exact extrinsic subtraction to prevent positive-feedback loops.
3. Supports three bit-to-codeword mappings on the exact same Data2G submode:
   - "interleave" : stride-interleaved frames across codewords (t -> cw t % n_cw)
   - "punct_uep"  : stride-interleaved + puncturing-aware bit allocation (LSBs
                    placed on punctured columns, MSBs on sent systematic columns)
   - "mdc"        : Multiple-Description FSQ (each frame's 3 dims placed in 3
                    different codewords) + puncturing-aware MSB/LSB placement
4. Strictly leave-one-out bidirectional neural token prior (TokenPriorNet):
   forward GRU(0..t-1) + backward GRU(t+1..L-1) -> P_ext(token_t in 0..511),
   mathematically guaranteed never to see frame t's own bits, plus exact MAP
   bit-level extrinsic marginalization over all 512 states (exploiting both
   cross-frame temporal structure and within-frame cross-dimension structure).
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, "/storage5/dev/Data2G"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from data2g import codes, config, ldpc  # noqa: E402

# 3-bit Gray code for 8-level FSQ (0..7)
GRAY = np.array([k ^ (k >> 1) for k in range(8)], dtype=np.int64)
INV_GRAY = np.argsort(GRAY)
# GRAY_BITS[level, bit_idx] where bit_idx 0=MSB, 1=mid, 2=LSB
GRAY_BITS = np.stack([(GRAY >> b) & 1 for b in (2, 1, 0)], axis=-1).astype(np.uint8)  # (8, 3)

# All 512 3-dim FSQ token combinations -> (512, 9) bit matrix (dim0[0..2], dim1[0..2], dim2[0..2])
_TOK_IDX = np.arange(512, dtype=np.int64)
TOK_DIMS = np.stack([(_TOK_IDX >> 6) & 7, (_TOK_IDX >> 3) & 7, _TOK_IDX & 7], axis=-1)  # (512, 3)
TOK_BITS = GRAY_BITS[TOK_DIMS].reshape(512, 9)  # (512, 9) uint8 in {0, 1}
TOK_SIGN = (1.0 - 2.0 * TOK_BITS.astype(np.float32))  # +1 for bit 0, -1 for bit 1


# ---------------------------------------------------------------------------
# 1. Exact full-column Data2G LDPC BP wrapper (read-only Data2G)
# ---------------------------------------------------------------------------

def _layered_bp_full(dec: ldpc.Decoder, ch: np.ndarray, iters: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run Data2G's exact layered sum-product BP, returning full info posteriors tot[:, :k].

    Matches data2g.ldpc.Decoder._layered bit-for-bit on hard decisions and
    convergence while exposing all k info-column posteriors (including the
    first 2*Z punctured columns that Data2G's decode_posterior omits).
    """
    b = ch.shape[0]
    tot = ch.copy()
    c2v = np.zeros((b, dec.n_edges + 1), np.float32)
    for _ in range(iters):
        for e, p, ev, v in dec.layers:
            m = np.where(p, np.float32(dec.BIG), tot[:, dec.var[np.where(p, 0, e)]] - c2v[:, e])
            neg = m < 0
            sgn = np.where(neg, np.float32(-1), np.float32(1))
            sprod = np.where(np.logical_xor.reduce(neg, axis=-1, keepdims=True), np.float32(-1), np.float32(1))
            ph = ldpc._phi(np.abs(m))
            new = (sprod * sgn * ldpc._phi(ph.sum(axis=-1, keepdims=True) - ph))[:, ~p]
            tot[:, v] = m[:, ~p] + new
            c2v[:, ev] = new
        hard = (tot < 0).astype(np.uint8)
        ok = dec.syndrome(hard)
        if ok.all():
            break
    return hard[:, : dec.code.k], ok, tot[:, : dec.code.k]


@dataclass
class LDPCResult:
    payloads: list[bytes]
    crc_ok: np.ndarray          # (B,) bool: converged AND CRC matches
    converged: np.ndarray       # (B,) bool: H*c == 0
    post_info_llr: np.ndarray   # (B, k) float32 unscrambled a-posteriori info LLRs
    ext_info_llr: np.ndarray    # (B, k) float32 unscrambled LDPC extrinsic info LLRs
    ch_info_llr: np.ndarray     # (B, k) float32 unscrambled channel info LLRs (0 on punctured)


def ldpc_decode_with_prior(
    spec: config.SubmodeSpec,
    soft: np.ndarray,
    *,
    prior_info_llr: np.ndarray | None = None,
    cw_indices: np.ndarray | None = None,
    iters: int = codes.LDPC_ITERS,
    prior_clamp: float = 12.0,
) -> LDPCResult:
    """Decode (B, coded_bits) soft LLRs with optional (B, k) unscrambled info priors.

    Adds priors directly in the LDPC variable-node domain (ALL k info columns,
    including punctured columns 0..2Z-1) after scrambling with each codeword's
    burst-position scrambler. CRC + syndrome check is always enforced.
    """
    soft = np.atleast_2d(np.asarray(soft, dtype=np.float32))
    B = soft.shape[0]
    idx = np.arange(B, dtype=np.int64) if cw_indices is None else np.asarray(cw_indices, dtype=np.int64)
    dec = codes._decoder(spec)
    deint = codes._deinterleave(spec, soft, np.float32)
    ch = dec.channel_llrs(np.clip(deint, -ldpc.CH_CLAMP, ldpc.CH_CLAMP))

    # Build scrambler sign matrix (B, k): +1 where scr==0, -1 where scr==1
    scr_bits = np.stack([codes.scrambler(spec.k, codes.scramble_seed(int(i))) for i in idx], axis=0)
    scr_sign = (1.0 - 2.0 * scr_bits.astype(np.float32))  # (B, k)
    ch_info_unscr = ch[:, : spec.k] * scr_sign

    if prior_info_llr is not None:
        pr = np.clip(np.asarray(prior_info_llr, dtype=np.float32), -prior_clamp, prior_clamp)
        # Never inject prior onto CRC or zero-fill bits; zero-fill is always 0 (known).
        pb_bits = 8 * codes.payload_bytes(spec)
        pr_safe = np.zeros((B, spec.k), dtype=np.float32)
        pr_safe[:, :pb_bits] = pr[:, :pb_bits]
        ch_in = ch.copy()
        ch_in[:, : spec.k] = np.clip(ch[:, : spec.k] + pr_safe * scr_sign, -ldpc.CH_CLAMP, ldpc.CH_CLAMP)
    else:
        pr_safe = np.zeros((B, spec.k), dtype=np.float32)
        ch_in = ch

    hard_scr, conv, post_scr = _layered_bp_full(dec, ch_in, iters=iters)
    post_unscr = post_scr * scr_sign
    # Extrinsic information generated solely by the LDPC parity checks:
    ext_unscr = post_unscr - ch_info_unscr - pr_safe

    # Exact Data2G payload + CRC validation (syndrome AND CRC-16/32)
    pays_ok = codes.payloads(spec, hard_scr, conv, index=idx)
    payloads = [p for p, _ in pays_ok]
    crc_ok = np.array([ok for _, ok in pays_ok], dtype=bool)
    return LDPCResult(
        payloads=payloads,
        crc_ok=crc_ok,
        converged=np.asarray(conv, dtype=bool),
        post_info_llr=post_unscr.astype(np.float32),
        ext_info_llr=ext_unscr.astype(np.float32),
        ch_info_llr=ch_info_unscr.astype(np.float32),
    )


# ---------------------------------------------------------------------------
# 2. Bit-to-codeword mappers (interleave, punct_uep, mdc)
# ---------------------------------------------------------------------------

def payload_bit_slots(spec: config.SubmodeSpec) -> tuple[np.ndarray, np.ndarray]:
    """Return (sent_slots, punct_slots) indices within payload bits 0..8*pb-1."""
    pb_bits = 8 * codes.payload_bytes(spec)
    pos = codes.systematic_positions(spec)[:pb_bits]
    sent = np.flatnonzero(pos >= 0)
    punct = np.flatnonzero(pos < 0)
    return sent, punct


class SpeechPacketMapper:
    """Bijective mapping between (L, 3, 3) Gray FSQ bits and (n_cw, pb_bits) LDPC payloads.

    Modes:
    - "contig"     : contiguous frames packed into codewords
    - "interleave" : stride-interleaved frames (frame t -> cw t % n_cw)
    - "punct_uep"  : stride-interleaved frames, with MSBs & mid-bits mapped to
                     directly transmitted systematic columns and LSBs mapped to
                     punctured columns (free UEP inside standard Data2G LDPC!)
    - "mdc"        : Multiple-Description FSQ: dim d of frame t goes to codeword
                     (t + d * step) % n_cw, PLUS puncturing-aware MSB/LSB placement!
    """

    def __init__(self, spec: config.SubmodeSpec, n_frames: int, mode: str = "interleave", n_cw: int | None = None):
        self.spec = spec
        self.n_frames = int(n_frames)
        self.mode = mode
        self.pb = codes.payload_bytes(spec)
        self.pb_bits = 8 * self.pb
        self.total_bits = self.n_frames * 9
        if n_cw is None:
            if mode == "contig":
                self.n_cw = int(math.ceil(self.total_bits / self.pb_bits))
            else:
                # Whole 9-bit frames per CW guarantees ceil(L / n_cw) * 9 <= pb_bits
                # and keeps identical n_cw across interleave, punct_uep, and mdc!
                frames_per_cw = self.pb_bits // 9
                self.n_cw = max(1, int(math.ceil(self.n_frames / frames_per_cw)))
        else:
            self.n_cw = int(n_cw)
        if self.n_cw * self.pb_bits < self.total_bits:
            raise ValueError(f"n_cw={self.n_cw} cannot hold {self.total_bits} bits")

        # Build exact coordinate tables: for every speech bit (t, d, b) -> (cw, bit_pos)
        cw_of = np.empty((self.n_frames, 3, 3), dtype=np.int64)
        pos_of = np.empty((self.n_frames, 3, 3), dtype=np.int64)

        sent_slots, punct_slots = payload_bit_slots(spec)
        # Priority-ordered slot list per CW: sent systematic columns first, then punctured
        uep_slots = np.concatenate([sent_slots, punct_slots])
        # Track next free slot in each CW
        cursor = np.zeros(self.n_cw, dtype=np.int64)

        if mode == "contig":
            flat = np.arange(self.total_bits, dtype=np.int64)
            cw_of = (flat // self.pb_bits).reshape(self.n_frames, 3, 3)
            pos_of = (flat % self.pb_bits).reshape(self.n_frames, 3, 3)
        elif mode == "interleave":
            for t in range(self.n_frames):
                c = t % self.n_cw
                for d in range(3):
                    for b in range(3):
                        cw_of[t, d, b] = c
                        pos_of[t, d, b] = cursor[c]
                        cursor[c] += 1
        elif mode == "punct_uep":
            # Assign MSBs (b=0), then mid (b=1), then LSBs (b=2) into sent-first slots
            for b in (0, 1, 2):
                for t in range(self.n_frames):
                    c = t % self.n_cw
                    for d in range(3):
                        cw_of[t, d, b] = c
                        pos_of[t, d, b] = uep_slots[cursor[c]]
                        cursor[c] += 1
        elif mode == "punct_msb_hub":
            # Inverse of punct_uep (Turbo-optimal!): place MOST predictable MSBs (b=0)
            # onto the 88 punctured high-degree LDPC hub columns so the speech prior
            # anchors the hubs, while directly transmitting least-predictable LSBs (b=2)!
            hub_slots = np.concatenate([punct_slots, sent_slots])
            for b in (0, 1, 2):
                for t in range(self.n_frames):
                    c = t % self.n_cw
                    for d in range(3):
                        cw_of[t, d, b] = c
                        pos_of[t, d, b] = hub_slots[cursor[c]]
                        cursor[c] += 1
        elif mode == "mdc_hub":
            # MDC per-dimension spreading + MSBs on punctured high-degree hubs
            hub_slots = np.concatenate([punct_slots, sent_slots])
            step = max(1, self.n_cw // 3)
            for b in (0, 1, 2):
                for t in range(self.n_frames):
                    for d in range(3):
                        c = (t + d * step) % self.n_cw
                        cw_of[t, d, b] = c
                        pos_of[t, d, b] = hub_slots[cursor[c]]
                        cursor[c] += 1
        elif mode == "mdc":
            # Spread dims 0, 1, 2 of frame t across 3 distinct codewords, MSB-first into sent slots
            step = max(1, self.n_cw // 3)
            for b in (0, 1, 2):
                for t in range(self.n_frames):
                    for d in range(3):
                        c = (t + d * step) % self.n_cw
                        cw_of[t, d, b] = c
                        pos_of[t, d, b] = uep_slots[cursor[c]]
                        cursor[c] += 1
        else:
            raise ValueError(f"unknown mapping mode: {mode!r}")

        self.cw_of = cw_of
        self.pos_of = pos_of

    def pack(self, idx: np.ndarray) -> list[bytes]:
        """(L, 3) FSQ indices -> list of n_cw payload byte strings (zero-padded)."""
        bits = GRAY_BITS[np.asarray(idx, dtype=np.int64)]  # (L, 3, 3)
        grid = np.zeros((self.n_cw, self.pb_bits), dtype=np.uint8)
        grid[self.cw_of, self.pos_of] = bits
        return [np.packbits(grid[c]).tobytes() for c in range(self.n_cw)]

    def unpack_llrs(self, cw_info_llrs: np.ndarray) -> np.ndarray:
        """(n_cw, >=pb_bits) info LLRs -> (L, 3, 3) speech-bit LLRs."""
        return np.asarray(cw_info_llrs, dtype=np.float32)[self.cw_of, self.pos_of]

    def pack_prior_llrs(self, bit_prior_llrs: np.ndarray, *, pad_prior: float = 0.0) -> np.ndarray:
        """(L, 3, 3) speech-bit prior LLRs -> (n_cw, k) info prior LLRs.

        pad_prior defaults to 0.0 so benchmarks attribute 100% of gains strictly
        to the speech prior rather than known zero-padding bits.
        """
        out = np.zeros((self.n_cw, self.spec.k), dtype=np.float32)
        filled = np.zeros((self.n_cw, self.pb_bits), dtype=bool)
        out[self.cw_of, self.pos_of] = np.asarray(bit_prior_llrs, dtype=np.float32)
        filled[self.cw_of, self.pos_of] = True
        if pad_prior != 0.0:
            out[:, : self.pb_bits][~filled] = float(pad_prior)
        return out


# ---------------------------------------------------------------------------
# 3. Strictly leave-one-out bidirectional Neural Token Prior (512-way joint)
# ---------------------------------------------------------------------------

class TokenPriorNet(nn.Module):
    """Strictly extrinsic bidirectional sequence prior over r3-225 FSQ tokens.

    Input: per-frame soft level probabilities P(dim=d, level=k) of shape (B, L, 24)
           (concatenation of 3 dims x 8 levels; uniform 1/8 when erased).
    Architecture:
      - Causal forward GRU -> h_fwd[t-1] (sees ONLY frames 0..t-1)
      - Anti-causal backward GRU -> h_bwd[t+1] (sees ONLY frames t+1..L-1)
      - MLP([h_fwd[t-1], h_bwd[t+1]]) -> 512 logits for P_ext(token_t | frames != t)

    Because frame t is mathematically excluded from both recurrent states at step t,
    the output distribution is 100% extrinsic to frame t!
    """

    def __init__(self, hidden: int = 256, layers: int = 2, dropout: float = 0.05):
        super().__init__()
        self.hidden = hidden
        self.layers = layers
        self.inp = nn.Sequential(
            nn.Linear(24, hidden),
            nn.SiLU(),
        )
        self.fwd = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True, dropout=0.0)
        self.bwd = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True, dropout=0.0)
        self.head = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 512),
        )

    def forward(self, soft_probs: torch.Tensor) -> torch.Tensor:
        """soft_probs: (B, L, 24) -> logits: (B, L, 512), strictly excluding frame t."""
        B, L, _ = soft_probs.shape
        x = self.inp(soft_probs)  # (B, L, H)
        z = torch.zeros(B, 1, self.hidden, device=x.device, dtype=x.dtype)

        # Forward: shift right by 1 so step t sees 0..t-1
        h_f, _ = self.fwd(x)
        ctx_f = torch.cat([z, h_f[:, :-1, :]], dim=1)

        # Backward: reverse, run GRU, reverse back, shift left by 1 so step t sees t+1..L-1
        h_b, _ = self.bwd(torch.flip(x, dims=[1]))
        h_b = torch.flip(h_b, dims=[1])
        ctx_b = torch.cat([h_b[:, 1:, :], z], dim=1)

        return self.head(torch.cat([ctx_f, ctx_b], dim=-1))


def bit_llrs_to_dim_probs(bit_llrs: np.ndarray) -> np.ndarray:
    """(L, 3, 3) bit LLRs -> (L, 24) soft 8-level marginal probabilities per dim."""
    llr = np.clip(np.asarray(bit_llrs, dtype=np.float32), -20.0, 20.0)
    p1 = 1.0 / (1.0 + np.exp(llr))
    p0 = 1.0 - p1
    gb = GRAY_BITS[None, None, :, :]  # (1, 1, 8, 3)
    p_lvl = np.prod(np.where(gb == 1, p1[:, :, None, :], p0[:, :, None, :]), axis=-1)  # (L, 3, 8)
    p_lvl = p_lvl / np.maximum(p_lvl.sum(axis=-1, keepdims=True), 1e-12)
    return p_lvl.reshape(llr.shape[0], 24).astype(np.float32)


def exact_map_bit_extrinsics(
    log_prior_512: np.ndarray,
    bit_llrs_in: np.ndarray,
    *,
    cross_bit_weight: float = 1.0,
) -> np.ndarray:
    """Exact MAP bit-level extrinsic LLRs from 512-way frame prior + within-frame bit LLRs.

    For each frame t and each bit j in 0..8:
      L_ext(b_{t,j}) = log( sum_{s: bit_j(s)=0} P_ext(s) * prod_{m != j} P_in(b_m(s)) )
                     - log( sum_{s: bit_j(s)=1} P_ext(s) * prod_{m != j} P_in(b_m(s)) )

    Crucially, bit j's own input LLR is excluded from the sum, so the output is
    100% extrinsic to bit j while exploiting BOTH temporal context (via log_prior_512)
    AND within-frame correlation with the other 8 bits of frame t!
    """
    L = log_prior_512.shape[0]
    flat_llr = np.clip(bit_llrs_in.reshape(L, 9), -16.0, 16.0) * float(cross_bit_weight)  # (L, 9)
    # Log-likelihood contribution of each bit to each of 512 states:
    # log P(b_m = s_m) = +0.5 * sgn(s_m) * L_m (up to constant independent of s)
    # Sum over all 9 bits: (L, 9) @ (9, 512) -> (L, 512)
    total_bit_ll = 0.5 * (flat_llr @ TOK_SIGN.T)  # (L, 512)
    joint_log = log_prior_512 + total_bit_ll  # (L, 512)

    out = np.empty((L, 9), dtype=np.float32)
    for j in range(9):
        # Remove bit j's own intrinsic contribution
        l_excl = joint_log - 0.5 * flat_llr[:, j:j + 1] * TOK_SIGN[:, j][None, :]
        mask0 = (TOK_BITS[:, j] == 0)
        l0 = l_excl[:, mask0]
        l1 = l_excl[:, ~mask0]
        m0 = l0.max(axis=-1, keepdims=True)
        m1 = l1.max(axis=-1, keepdims=True)
        s0 = m0[:, 0] + np.log(np.maximum(np.exp(l0 - m0).sum(axis=-1), 1e-30))
        s1 = m1[:, 0] + np.log(np.maximum(np.exp(l1 - m1).sum(axis=-1), 1e-30))
        out[:, j] = s0 - s1
    return out.reshape(L, 3, 3)


# ---------------------------------------------------------------------------
# 4. Iterative Turbo-JSCD Loop (Data2G LDPC <-> TokenPriorNet)
# ---------------------------------------------------------------------------

def turbo_jscd_decode(
    spec: config.SubmodeSpec,
    soft_data: np.ndarray,
    mapper: SpeechPacketMapper,
    prior_net: TokenPriorNet,
    device: torch.device,
    *,
    cw_indices: np.ndarray,
    rounds: int = 4,
    ldpc_iters: int = codes.LDPC_ITERS,
    damping: float = 0.75,
    prior_scale: float = 0.85,
    prior_clamp: float = 8.0,
) -> tuple[LDPCResult, np.ndarray, list[int]]:
    """Run iterative Turbo-JSCD between Data2G LDPC and TokenPriorNet.

    - Codewords that already pass CRC + syndrome are locked immediately (their
      exact verified bits are clamped to +/-12.0 when feeding the speech prior,
      and their decoded payloads are never overwritten).
    - Failed codewords receive damped extrinsic speech-prior LLRs across ALL k
      info columns (including punctured hubs) and re-run LDPC BP.
    - Returns (final_res, final_speech_bit_post_llrs (L,3,3), crc_pass_history).
    """
    B = soft_data.shape[0]
    assert B == mapper.n_cw

    # Round 0: standard Data2G LDPC (zero prior, except known zero-padding slots!)
    # First run truly unmodified zero-prior to measure exact baseline + lock passes.
    res = ldpc_decode_with_prior(spec, soft_data, prior_info_llr=None, cw_indices=cw_indices, iters=ldpc_iters)
    locked_ok = res.crc_ok.copy()
    locked_pay = list(res.payloads)
    best_post = res.post_info_llr.copy()
    best_ext = res.ext_info_llr.copy()
    hist = [int(locked_ok.sum())]

    # Clamp locked CRC-verified codewords' info LLRs for feeding the speech prior
    def locked_llrs(post_arr: np.ndarray) -> np.ndarray:
        out = post_arr.copy()
        pb_bits = 8 * codes.payload_bytes(spec)
        for c in range(B):
            if locked_ok[c]:
                bits = np.unpackbits(np.frombuffer(locked_pay[c], dtype=np.uint8))[:pb_bits]
                out[c, :pb_bits] = np.where(bits == 0, 12.0, -12.0)
        return out

    prev_prior = np.zeros((B, spec.k), dtype=np.float32)

    for _r in range(rounds):
        if locked_ok.all():
            hist.append(int(locked_ok.sum()))
            continue

        # 1. Build speech-bit belief LLRs from LDPC posteriors (locked CWs exact!)
        cw_belief = locked_llrs(best_post)
        speech_post = mapper.unpack_llrs(cw_belief)  # (L, 3, 3)

        # For cross-bit MAP within each frame, use LDPC's channel+extrinsic (no prior echo)
        cw_no_prior = locked_llrs(res.ch_info_llr + best_ext)
        speech_no_prior = mapper.unpack_llrs(cw_no_prior)

        # 2. Run strictly leave-one-out TokenPriorNet
        probs_24 = bit_llrs_to_dim_probs(speech_post)  # (L, 24)
        with torch.inference_mode():
            t_in = torch.from_numpy(probs_24).unsqueeze(0).to(device)
            logits = prior_net(t_in).squeeze(0).cpu().numpy()  # (L, 512)
        log_prior = logits - np.log(np.exp(logits - logits.max(axis=-1, keepdims=True)).sum(axis=-1, keepdims=True)) - logits.max(axis=-1, keepdims=True)

        # 3. Convert 512-way frame prior -> exact MAP bit-level extrinsic LLRs
        bit_ext = exact_map_bit_extrinsics(log_prior, speech_no_prior, cross_bit_weight=0.85)
        cw_prior = mapper.pack_prior_llrs(bit_ext * prior_scale)

        # Damping across Turbo rounds prevents oscillation
        cw_prior = damping * cw_prior + (1.0 - damping) * prev_prior if _r > 0 else cw_prior
        prev_prior = cw_prior

        # 4. Re-run Data2G LDPC ONLY on still-failed codewords
        fail_idx = np.flatnonzero(~locked_ok)
        sub = ldpc_decode_with_prior(
            spec,
            soft_data[fail_idx],
            prior_info_llr=cw_prior[fail_idx],
            cw_indices=cw_indices[fail_idx],
            iters=ldpc_iters,
            prior_clamp=prior_clamp,
        )
        for local_i, c in enumerate(fail_idx):
            best_post[c] = sub.post_info_llr[local_i]
            best_ext[c] = sub.ext_info_llr[local_i]
            if sub.crc_ok[local_i]:
                locked_ok[c] = True
                locked_pay[c] = sub.payloads[local_i]
        hist.append(int(locked_ok.sum()))

    final_cw_llrs = locked_llrs(best_post)
    final_res = LDPCResult(
        payloads=locked_pay,
        crc_ok=locked_ok,
        converged=locked_ok,
        post_info_llr=final_cw_llrs,
        ext_info_llr=best_ext,
        ch_info_llr=res.ch_info_llr,
    )
    return final_res, mapper.unpack_llrs(final_cw_llrs), hist
