"""Direct 50-FSK Phoneme-Per-Tone + TinyIPALM Soft-Trellis JSCD modem.

Phonelink-only experimental PHY (leaves Data2G 100% untouched).
Maps KittenTTS's 50 English IPA symbols 1-to-1 onto 50 orthogonal FSK tones
with a cyclic guard interval (defeating 7 ms NVIS echoes) and stride time
interleaving (turning slow HF fades into isolated single-phoneme dips).

On RX, `TinyIPALM` runs soft-trellis beam search directly over exact
non-coherent tone log-likelihoods — acting as a natural rate-1/3 non-binary
neural FEC over GF(50) with ZERO phase lock, ZERO squaring loss, and ZERO
CRC blackout cliff!
"""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

FS = 12000.0
BW_REF = 2500.0


class FSK50JSCDModem:
    """Reusable 50-FSK phoneme-per-tone modem backed by TinyIPALM."""

    def __init__(self, lm_ckpt: Path | None = None):
        from scripts.train_ipa_lm import TinyIPALM

        if lm_ckpt is None:
            lm_ckpt = Path(__file__).resolve().parent.parent / "demo/ccodec/runs/ipa-lm-tiny/best.pt"
        d = torch.load(lm_ckpt, map_location="cpu", weights_only=False)
        self.lm = TinyIPALM(**d["cfg"])
        self.lm.load_state_dict(d["state"])
        self.lm.eval()
        self.vocab: list[int] = [int(x) for x in d["vocab"]]
        self.s2i: dict[int, int] = {s: i for i, s in enumerate(self.vocab)}
        self.V = len(self.vocab)
        self.bos = self.lm.bos

    def encode_symbols(self, ipa_ids: list[int]) -> list[int]:
        """Map KittenTTS IPA IDs -> 0..V-1 tone indices (skipping unknown rare symbols)."""
        return [self.s2i[int(x)] for x in ipa_ids if int(x) in self.s2i]

    def decode_symbols(self, syms: list[int]) -> list[int]:
        """Map 0..V-1 tone indices -> KittenTTS IPA IDs."""
        return [self.vocab[int(s)] for s in syms if 0 <= int(s) < self.V]

    def _jscd_beam(self, ll_mat: np.ndarray, *, beam_w: int = 20, lm_scale: float = 1.0, topk: int = 10) -> list[int]:
        T = len(ll_mat)
        if T == 0:
            return []
        with torch.inference_mode():
            x0 = torch.tensor([[self.bos]], dtype=torch.long)
            l0, h0 = self.lm(x0, None)
            lp0 = F.log_softmax(l0[0, 0], dim=-1).numpy()
            beams = [(0.0, [], lp0, h0)]
            for t in range(T):
                obs = ll_mat[t]
                cand = []
                for sc, seq, nxt_lp, h in beams:
                    tot = obs + lm_scale * nxt_lp
                    top = np.argpartition(tot, -topk)[-topk:]
                    for s in top:
                        cand.append((sc + float(tot[s]), seq + [int(s)], int(s), h))
                cand.sort(key=lambda c: c[0], reverse=True)
                cand = cand[:beam_w]
                toks = torch.tensor([[c[2]] for c in cand], dtype=torch.long)
                hs = torch.cat([c[3] for c in cand], dim=1)
                logits, h_new = self.lm(toks, hs)
                lps = F.log_softmax(logits[:, 0, :], dim=-1).numpy()
                beams = [
                    (cand[i][0], cand[i][1], lps[i], h_new[:, i:i + 1, :].contiguous())
                    for i in range(len(cand))
                ]
        return beams[0][1]

    def tx_rx(
        self,
        ipa_ids: list[int],
        *,
        sym_dur_s: float = 0.120,
        guard_s: float = 0.013,
        f0_hz: float = 600.0,
        channel: str = "awgn",
        snr_db: float = -14.0,
        repeats: int = 1,
        seed: int = 42,
        beam_w: int = 20,
    ) -> dict:
        """Transmit IPA IDs over 50-FSK (AWGN or real Data2G HF multipath) and JSCD-decode."""
        syms = self.encode_symbols(ipa_ids)
        n = len(syms)
        if n == 0:
            return {"ok": False, "ipa_ids": [], "hard_ser": 1.0, "jscd_ser": 1.0, "airtime_s": 0.0, "bw_hz": 0.0}

        perm = np.random.default_rng(12345 + n).permutation(n)
        inv_perm = np.argsort(perm)
        tx_syms = [syms[i] for i in perm]

        nsym = int(round(sym_dur_s * FS))
        ng = int(round(guard_s * FS))
        step = nsym + ng
        df = 1.0 / sym_dur_s
        t = np.arange(nsym, dtype=np.float64) / FS
        t_full = np.arange(-ng, nsym, dtype=np.float64) / FS
        freqs = f0_hz + np.arange(self.V, dtype=np.float64) * df
        basis = np.exp(-2j * np.pi * freqs[:, None] * t[None, :])

        energy_acc = np.zeros((n, self.V), dtype=np.float64)
        for rep in range(max(1, int(repeats))):
            rng = np.random.default_rng(int(seed) + rep * 1009)
            wave = np.zeros(n * step, dtype=np.float64)
            for i, s in enumerate(tx_syms):
                ph = rng.uniform(0.0, 2.0 * np.pi)
                wave[i * step:(i + 1) * step] = math.sqrt(2.0) * np.cos(2.0 * np.pi * freqs[s] * t_full + ph)

            if channel == "awgn":
                snr_lin = 10.0 ** (float(snr_db) / 10.0)
                nvar = (1.0 / snr_lin) * ((FS / 2.0) / BW_REF)
                y = wave + rng.normal(0.0, math.sqrt(nvar), size=wave.shape)
            else:
                import sys
                from .paths import find_data2g_root
                d2g_root = find_data2g_root()
                if d2g_root is not None and str(d2g_root) not in sys.path:
                    sys.path.insert(0, str(d2g_root))
                from data2g import hfchannel  # type: ignore
                preset = hfchannel.FADING_PRESETS.get(channel) or hfchannel.ITU_PRESETS.get(channel)
                y = hfchannel.apply_channel(
                    wave.astype(np.float32), snr_db=float(snr_db),
                    freq_offset_hz=0.0, ppm=0.0, fading_preset=preset,
                    seed=int(seed) + rep * 1009,
                )[:n * step].astype(np.float64)

            blocks = y.reshape(n, step)[:, ng:]
            mag = np.abs(blocks @ basis.T)
            energy_acc += mag ** 2

        med_e = np.median(energy_acc, axis=1, keepdims=True) + 1e-12
        e_norm = energy_acc / (med_e / math.log(2.0))
        snr_lin = 10.0 ** (float(snr_db) / 10.0)
        es_n0 = snr_lin * BW_REF * sym_dur_s * max(1, int(repeats))
        ll = e_norm * (es_n0 / (1.0 + es_n0))
        ll = ll[inv_perm]
        ll -= ll.max(axis=1, keepdims=True)

        hard_syms = energy_acc.argmax(axis=1)[inv_perm].tolist()
        pred_syms = self._jscd_beam(ll, beam_w=beam_w)
        hard_ser = sum(a != b for a, b in zip(hard_syms, syms)) / n
        jscd_ser = sum(a != b for a, b in zip(pred_syms, syms)) / n
        airtime_s = n * (sym_dur_s + guard_s) * max(1, int(repeats))
        return {
            "ok": True,
            "ipa_ids": self.decode_symbols(pred_syms),
            "hard_ser": round(float(hard_ser), 4),
            "jscd_ser": round(float(jscd_ser), 4),
            "airtime_s": round(float(airtime_s), 2),
            "bw_hz": round(self.V / sym_dur_s, 1),
            "n_syms": n,
        }
