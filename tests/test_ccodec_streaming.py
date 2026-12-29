import pytest

torch = pytest.importorskip("torch")

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from phonelink.ccodec.model import CCodec, Config
from phonelink.ccodec.streaming import (
    StreamingCCodecDecoder,
    StreamingCCodecEncoder,
    StreamingFARGANExtractor,
    StreamingFARGANSynthesizer,
)


def test_streaming_encoder_decoder_exact_offline_equivalence():
    """Chunk-by-chunk streaming encode/decode MUST match offline full-utterance output."""
    torch.manual_seed(123)
    cfg = Config(
        stride=8, levels=(8, 8, 8, 8, 8, 8), hidden=64,
        speaker_cond=True, speaker_cond_mode="spk_stats",
        arch="conformer_stream", stream_lookahead=4, stream_past=8,
    )
    m = CCodec(cfg).eval()
    # 12 seconds = 1200 10ms frames = 150 latents (far longer than ring buffer!)
    x = torch.randn(1, 1200, 20)
    x_np = x[0].numpy()

    with torch.no_grad():
        idx_off = m.encode_indices(x)[0].numpy()
        er_off = np.zeros((150, 6), dtype=bool)
        er_off[20, :] = True
        er_off[75, 0:2] = True  # MDC partial dim erasure
        er_off[120, :] = True
        y_off = m.decode_indices(torch.from_numpy(idx_off)[None], torch.from_numpy(er_off)[None])[0].numpy()

    # Stream in small 160 ms chunks (16 frames = 2 latents per chunk)
    enc = StreamingCCodecEncoder(m, device="cpu")
    dec = StreamingCCodecDecoder(m, device="cpu")
    idx_chunks = []
    for s in range(0, len(x_np), 16):
        out = enc.push_features(x_np[s:s + 16])
        if len(out):
            idx_chunks.append(out)
    idx_chunks.append(enc.flush())
    idx_stream = np.concatenate(idx_chunks, axis=0)

    assert idx_stream.shape == idx_off.shape
    assert np.array_equal(idx_stream, idx_off), f"mismatched indices: {(idx_stream != idx_off).sum()}"

    # Now stream those indices through the streaming decoder in 2-latent chunks
    y_chunks = []
    for s in range(0, len(idx_stream), 2):
        out = dec.push_indices(idx_stream[s:s + 2], erased=er_off[s:s + 2])
        if len(out):
            y_chunks.append(out)
    y_chunks.append(dec.flush())
    y_stream = np.concatenate(y_chunks, axis=0)

    assert y_stream.shape == y_off.shape
    max_diff = float(np.max(np.abs(y_stream - y_off)))
    assert max_diff < 1e-4, f"streaming vs offline decoder max_diff={max_diff}"


def test_streaming_fargan_pipes_roundtrip():
    """Verify live binary pipe streaming through lpcnet_demo extract + synthesis."""
    t = np.arange(16000, dtype=np.float64) / 16000.0
    pcm = (0.3 * np.sin(2 * np.pi * 220 * t) * 32767.0).astype(np.int16)  # 1.0 s = 100 frames
    feats_list, out_list = [], []
    with StreamingFARGANExtractor() as ext, StreamingFARGANSynthesizer() as syn:
        for s in range(0, len(pcm), 2560):  # 160 ms chunks
            f = ext.push_pcm(pcm[s:s + 2560])
            feats_list.append(f)
            p = syn.push_features(f)
            if len(p):
                out_list.append(p)
        p_tail = syn.flush()
        if len(p_tail):
            out_list.append(p_tail)
    feats = np.concatenate(feats_list, axis=0)
    pcm_out = np.concatenate(out_list, axis=0)
    assert feats.shape == (100, 20)
    assert len(pcm_out) >= 15000  # 100 frames (~16000 samples minus FARGAN priming)
    assert np.max(np.abs(pcm_out)) > 500
