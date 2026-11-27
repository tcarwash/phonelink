"""Source-disjoint F5-TTS holdout repair and review behavior."""
from copy import deepcopy

from phonelink.f5_splits import (
    apply_grouped_split, find_split_overlaps, propose_grouped_split,
)
from phonelink.voice_tts import VoiceTTSService, atomic_json
from phonelink.workbench import WorkbenchStore
import pytest


def fixture_clips():
    clips = []
    n = 0

    def add(source, role, duration=5.0, approved=True):
        nonlocal n
        n += 1
        clips.append({
            "id": f"{n:032x}", "source_recording_id": source,
            "duration_seconds": duration,
            "transcript": f"Reviewed phrase {n}.",
            "reviewed": approved, "split": role,
            "relative_audio": f"clips/{n:032x}.wav",
        })

    for _ in range(7):
        add("large-mixed", "validation")
    for _ in range(22):
        add("large-mixed", "train")
    for i in range(4):
        for _ in range(3):
            add(f"small-mixed-{i}", "train")
        add(f"small-mixed-{i}", "validation")
    for _ in range(5):
        add("medium-mixed", "train")
    add("medium-mixed", "validation")
    for i in range(4):
        add(f"validation-only-{i}", "validation")
    for i in range(3):
        add(f"training-only-{i}", "train")
    add("training-only-0", "exclude", approved=False)
    return clips


def test_repair_preserves_words_and_approvals_and_group_isolation():
    source = fixture_clips()
    original = deepcopy(source)
    assert len(find_split_overlaps(source)) == 6
    plan = propose_grouped_split(source)
    repaired = apply_grouped_split({"clips":source}, plan)["clips"]
    assert not find_split_overlaps(repaired)
    assert len(repaired) == len(source)
    assert source == original
    assert sum(a["split"] != b["split"] for a,b in zip(repaired,source)) == len(plan["changes"])
    assert all(
        (a["transcript"],a["reviewed"],a["relative_audio"],a["source_recording_id"]) ==
        (b["transcript"],b["reviewed"],b["relative_audio"],b["source_recording_id"])
        for a,b in zip(repaired,source))
    assert all(a["split"] == "exclude" for a in repaired if a["reviewed"] is False)
    assert plan["metrics"]["quality_band_satisfied"]
    second = propose_grouped_split(repaired)
    assert second["changes"] == {}


def test_duplicate_clip_id_and_missing_source_rejected():
    source = fixture_clips()
    source[0]["id"] = source[1]["id"]
    with pytest.raises(ValueError,match="duplicate"):
        propose_grouped_split(source)
    source = fixture_clips()
    source[0]["source_recording_id"] = ""
    with pytest.raises(ValueError,match="source"):
        propose_grouped_split(source)


def test_review_assigns_siblings_as_single_source_but_not_excluded(tmp_path):
    store = WorkbenchStore(tmp_path / "private")
    service = VoiceTTSService(store)
    sid = store.new_session("AG7SU",True)["id"]
    clips = [
        {"id":f"{i:032x}", "source_recording_id":source,
         "transcript": f"Original words {i}.", "reviewed": True, "split":role}
        for i,source,role in [
            (1,"source-one","train"),
            (2,"source-one","validation"),
            (3,"source-one","exclude"),
            (4,"source-two","validation"),
        ]
    ]
    clips[2]["reviewed"] = False
    clips[2]["transcript"] = ""
    service.folder(sid).mkdir(parents=True, exist_ok=True)
    atomic_json(service.folder(sid) / "review.json", {
        "schema":1, "session_id":sid, "clips":clips
    })
    assert find_split_overlaps(service.manifest(sid)["clips"])
    changed = service.review(sid, clips[0]["id"], "Corrected human text.", True, "train")
    assert changed["split"] == "train"
    result = service.manifest(sid)["clips"]
    assert [c["split"] for c in result] == ["train","train","exclude","validation"]
    assert [c["reviewed"] for c in result] == [True,True,False,True]
    assert result[1]["transcript"] == clips[1]["transcript"]
    assert result[2]["transcript"] == ""
    assert not find_split_overlaps(result)
    service.review(sid, clips[1]["id"], result[1]["transcript"], True, "validation")
    assert [c["split"] for c in service.manifest(sid)["clips"]] == [
        "validation","validation","exclude","validation"]
    service.review(sid, clips[0]["id"], "Corrected human text.", True, "exclude")
    assert [c["split"] for c in service.manifest(sid)["clips"]] == [
        "exclude","validation","exclude","validation"]
