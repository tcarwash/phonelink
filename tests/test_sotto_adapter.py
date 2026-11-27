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





def test_v3_nato_radio_words_and_receiver(tmp_path):
    from phonelink import symbolic_v3 as v3

    text = "CQ CQ. This is AG7SU. Your signal is five nine."
    events = sotto_adapter.ideal_events_v3(text, SOTTO)
    words = [e.word for e in events if isinstance(e, v3.WordEvent)]
    assert words == ["alfa", "golf", "seven", "sierra", "uniform"]
    assert len(events) < len(sotto_adapter.ideal_events(text, SOTTO))
    raw = b"".join(v3.packetize(events))
    path = tmp_path / "message.pl3"
    path.write_bytes(raw)
    assert text.encode("ascii") not in raw

    returned = v3.recover(v3.scan_stream(raw).frames)
    assert returned.complete and returned.events == events
    result = sotto_adapter.decode_packet_file_v3(path, SOTTO, tmp_path/"v3.wav")
    assert result["radio_word_units"] == 5
    assert result["complete"]
    with wave.open(str(tmp_path / "v3.wav")) as src:
        assert src.getnframes() > 20000


def test_ordinary_word_not_promoted_to_callsign_unit():
    from phonelink import symbolic_v3 as v3
    events = sotto_adapter.ideal_events_v3("Golf is fun.", SOTTO)
    assert not any(isinstance(e, v3.WordEvent) for e in events)


def test_v3_word_only_and_wrong_version(tmp_path):
    from phonelink import symbolic_v3 as v3
    events = (v3.WordEvent("alfa"), v3.WordEvent("seven"))
    path = tmp_path / "words.pl3"
    path.write_bytes(b"".join(v3.packetize(events)))
    result = sotto_adapter.decode_packet_file_v3(path, SOTTO, tmp_path / "words.wav")
    assert result["radio_word_units"] == 2
    assert result["output_seconds"] > 0.1
    path.write_bytes(b"".join(symbolic.packetize((symbolic.Event("L", 12),))))
    with pytest.raises(ValueError):
        sotto_adapter.decode_packet_file_v3(path, SOTTO, tmp_path / "words.wav")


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
