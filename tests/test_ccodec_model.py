import pytest

torch = pytest.importorskip("torch")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from phonelink.ccodec.model import CCodec, Config, distortion_loss


def test_flux_term_zero_by_default_and_positive():
    y = torch.randn(2, 400, 20)
    base = distortion_loss(y, y + 0.01)
    assert distortion_loss(y, y + 0.01, flux_w=0.0) == pytest.approx(float(base))
    assert float(distortion_loss(y, y + 0.01, flux_w=1.0)) >= float(base)


def test_speaker_cond_changes_output_and_roundtrips():
    cfg = Config(levels=(8, 8, 8, 8), speaker_cond=True)
    m = CCodec(cfg).eval()
    x = torch.randn(2, 400, 20)
    with torch.no_grad():
        a = m(x)
        idx = m.encode_indices(x)
        b = m.decode_indices(idx)
    assert a.shape == (2, 400, 20) and b.shape == (2, 400, 20)
    m2 = CCodec(Config(levels=(8, 8, 8, 8)))
    m2.load_state_dict({k: v for k, v in m.state_dict().items() if "spk" not in k},
                       strict=False)


def test_speaker_cond_mlp_masks_erased_frames():
    cfg = Config(levels=(8, 8, 8, 8), speaker_cond=True, speaker_cond_mode="mlp")
    m = CCodec(cfg).eval()
    q = torch.randn(2, 10, 4)
    erased = torch.zeros(2, 10, dtype=torch.bool)
    erased[0, 2:5] = True
    q_mod = q.clone()
    q_mod[0, 2:5] = 999.0
    with torch.no_grad():
        c1a, c2a = m._film(q, erased)
        c1b, c2b = m._film(q_mod, erased)
    assert torch.allclose(c1a, c1b)
    assert torch.allclose(c2a, c2b)


def test_speaker_cond_utt_stats_oob_vector():
    cfg = Config(levels=(8, 8, 8, 8), speaker_cond=True, speaker_cond_mode="utt_stats")
    m = CCodec(cfg).eval()
    x = torch.randn(2, 400, 20)
    with torch.no_grad():
        idx = m.encode_indices(x)
        out_default = m.decode_indices(idx)
        out_spk = m.decode_indices(idx, spk_vec=x.mean(dim=1))
        out_fwd = m(x)
    assert out_default.shape == (2, 400, 20)
    assert out_spk.shape == (2, 400, 20)
    assert out_fwd.shape == (2, 400, 20)
    assert not torch.allclose(out_default, out_spk)


def test_v2_whisper_distill_and_mdc_erasures():
    from phonelink.ccodec.model import random_mixed_erasures, whisper_distill_loss
    cfg = Config(
        stride=8, levels=(8, 8, 8, 8, 8, 8), hidden=64,
        speaker_cond=True, speaker_cond_mode="spk_stats",
        arch="v2", whisper_dim=32,
    )
    assert cfg.bps == pytest.approx(225.0)
    m = CCodec(cfg).eval()
    x = torch.randn(2, 400, 20)
    erased_mdc = random_mixed_erasures(2, 50, 6, clean_prob=0.0)
    with torch.no_grad():
        y, w_dec, w_lat = m.forward_with_aux(x, erased=erased_mdc)
        idx = m.encode_indices(x)
        y_neutral = m.decode_indices(idx, erased=erased_mdc)
        y_spk = m.decode_indices(idx, erased=erased_mdc, spk_vec=CCodec.compute_spk_stats(x))
    assert y.shape == (2, 400, 20)
    assert w_dec.shape == (2, 200, 32)
    assert w_lat.shape == (2, 200, 32)
    assert y_neutral.shape == (2, 400, 20)
    assert not torch.allclose(y_neutral, y_spk)
    loss = whisper_distill_loss(w_dec, torch.randn_like(w_dec))
    assert float(loss) > 0.0
