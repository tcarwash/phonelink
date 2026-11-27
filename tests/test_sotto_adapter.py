"""Optional external Sotto-TTS adapter tests.

A checked out upstream Sotto repository is required. CI without Sotto skips,
while the developer's offline build exercises the full synthesis and decoder.
"""
from pathlib import Path
import wave

import pytest

from phonelink import symbolic, sotto_adapter

ROOT = Path(__file__).resolve().parents[1]
SOTTO = ROOT / "build" / "sotto-upstream"
DECODER = SOTTO / "build" / "c37" / "fixed" / "sotto_dec_fx"

pytestmark = pytest.mark.skipif(
    not (SOTTO / "tts" / "synth.py").is_file() or not DECODER.is_file(),
    reason="optional external Sotto checkout and fixed-point decoder absent",
)


def test_oracle_binary_receiver_independent_of_text(tmp_path):
    text = "Hello world. Is the radio ready?"
    events = sotto_adapter.ideal_events(text, SOTTO)
    assert len(events) >= 15
    assert any(ev.pitch for ev in events)
    assert events[0].phone == "PAU"
    packets = symbolic.packetize(events, mtu=34)
    path = tmp_path / "message.pl2"
    path.write_bytes(b"".join(packets))
    assert text.encode() not in path.read_bytes()
    recovered = symbolic.recover(symbolic.scan_stream(path.read_bytes()).frames)
    assert recovered.complete
    assert recovered.events == events
    for kind in ("robot", "diphone"):
        audio = tmp_path / f"{kind}.wav"
        result = sotto_adapter.decode_packet_file(path, SOTTO, audio, table=kind)
        assert result["complete"]
        assert result["input_events"] == len(events)
        assert result["output_seconds"] >= 2
        with wave.open(str(audio)) as src:
            assert src.getframerate() == 8000
            assert src.getnchannels() == 1
            assert src.getnframes() > 16000


def test_receiver_rejects_v1_and_bad_crc(tmp_path):
    from phonelink import wire
    bad = tmp_path / "wrong.pl2"
    bad.write_bytes(b"".join(wire.packetize("h@loU")))
    with pytest.raises(ValueError):
        sotto_adapter.decode_packet_file(bad, SOTTO, tmp_path / "invalid.wav")
    valid = bytearray(b"".join(symbolic.packetize((symbolic.Event("L", 10),))))
    valid[-1] ^= 1
    bad.write_bytes(valid)
    with pytest.raises(ValueError):
        sotto_adapter.decode_packet_file(bad, SOTTO, tmp_path / "invalid.wav")
