"""CTC Prefix Beam Search scored by TinyIPALM (~105K params).

Improves Direct-IPA CTC (`ipa-ctc-stream-v2-whisper`) phoneme error rate on TX
with zero encoder retraining by fusing acoustic CTC log-probabilities with
`TinyIPALM` causal phoneme transition probabilities.
"""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F


def _log_add(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


class IPABeamDecoder:
    """Fast CPU CTC prefix beam search with cached TinyIPALM next-token log-probs."""

    def __init__(self, lm_ckpt: Path, ctc_vocab: list[int]):
        from scripts.train_ipa_lm import TinyIPALM

        d = torch.load(lm_ckpt, map_location="cpu", weights_only=False)
        self.lm = TinyIPALM(**d["cfg"])
        self.lm.load_state_dict(d["state"])
        self.lm.eval()
        self.lm_vocab: list[int] = [int(x) for x in d["vocab"]]
        self.lm_s2i = {s: i for i, s in enumerate(self.lm_vocab)}
        self.bos = self.lm.bos

        # Map CTC class (1..V_ctc) -> LM vocab index (0..V_lm-1 or None)
        self.ctc_to_lm: dict[int, int] = {}
        for c_idx, kitten_id in enumerate(ctc_vocab, start=1):
            lm_i = self.lm_s2i.get(int(kitten_id))
            if lm_i is not None:
                self.ctc_to_lm[c_idx] = lm_i

    def _lm_step(self, ctx: int, h: torch.Tensor | None):
        x = torch.tensor([[ctx]], dtype=torch.long)
        with torch.inference_mode():
            logits, h_new = self.lm(x, h)
            lp = F.log_softmax(logits[0, 0], dim=-1).cpu().numpy()
        return lp, h_new

    def decode(
        self,
        log_probs_t_v: np.ndarray,
        *,
        beam_width: int = 8,
        alpha: float = 0.25,
        beta: float = 0.0,
        topk: int = 6,
    ) -> list[int]:
        """Decode (T, V_ctc+1) log-probs (class 0 = CTC blank) -> list of CTC classes."""
        T, V = log_probs_t_v.shape
        # Each beam maps prefix tuple -> (p_blank, p_nonblank, lm_lp_vec, lm_h)
        init_lp, init_h = self._lm_step(self.bos, None)
        beams: dict[tuple[int, ...], list] = {(): [0.0, -math.inf, init_lp, init_h]}

        for t in range(T):
            row = log_probs_t_v[t]
            # Restrict expansions to blank + top-k acoustic classes for speed
            top_ids = np.argpartition(row, -topk)[-topk:]
            if 0 not in top_ids:
                top_ids = np.append(top_ids, 0)
            nxt: dict[tuple[int, ...], list] = {}

            def _get(pref: tuple[int, ...], src_lp, src_h):
                if pref not in nxt:
                    nxt[pref] = [-math.inf, -math.inf, src_lp, src_h, False]
                return nxt[pref]

            for pref, (pb, pnb, lm_lp, lm_h) in beams.items():
                p_tot = _log_add(pb, pnb)
                last = pref[-1] if pref else -1
                for c in top_ids:
                    c = int(c)
                    pc = float(row[c])
                    if c == 0:
                        ent = _get(pref, lm_lp, lm_h)
                        ent[0] = _log_add(ent[0], p_tot + pc)
                    elif c == last:
                        ent = _get(pref, lm_lp, lm_h)
                        ent[1] = _log_add(ent[1], pnb + pc)
                        npref = pref + (c,)
                        lm_i = self.ctc_to_lm.get(c)
                        lm_s = float(lm_lp[lm_i]) if lm_i is not None else -6.0
                        ent2 = _get(npref, None, None)
                        ent2[1] = _log_add(ent2[1], pb + pc + alpha * lm_s + beta)
                        if not ent2[4]:
                            ent2[2] = (lm_lp, lm_h, lm_i)
                            ent2[4] = True
                    else:
                        npref = pref + (c,)
                        lm_i = self.ctc_to_lm.get(c)
                        lm_s = float(lm_lp[lm_i]) if lm_i is not None else -6.0
                        ent2 = _get(npref, None, None)
                        ent2[1] = _log_add(ent2[1], p_tot + pc + alpha * lm_s + beta)
                        if not ent2[4]:
                            ent2[2] = (lm_lp, lm_h, lm_i)
                            ent2[4] = True

            # Prune to beam_width by total score
            scored = sorted(nxt.items(), key=lambda kv: _log_add(kv[1][0], kv[1][1]), reverse=True)[:beam_width]
            beams = {}
            for pref, (pb, pnb, meta, h_cur, need_lm) in scored:
                if need_lm:
                    _prev_lp, prev_h, lm_i = meta
                    ctx = lm_i if lm_i is not None else self.bos
                    new_lp, new_h = self._lm_step(ctx, prev_h)
                    beams[pref] = [pb, pnb, new_lp, new_h]
                else:
                    beams[pref] = [pb, pnb, meta, h_cur]

        best_pref = max(beams.items(), key=lambda kv: _log_add(kv[1][0], kv[1][1]))[0]
        return list(best_pref)
