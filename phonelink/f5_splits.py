"""Deterministic, review-preserving source-level TTS holdout split repair.

A source recording must belong entirely to the train or validation group,
except individually excluded clips. Do not adjust approval or transcript text.
Among solutions preserving already-disjoint groups, favor a 10–20% validation
duration and at least eight held-out clips, then minimize changed assignments,
maximize number of independent held-out sources, and approach 15% duration.
"""
from __future__ import annotations

from collections import defaultdict
from itertools import product
from typing import Any


def find_split_overlaps(clips: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    grouped: dict[str, dict[str, int]] = defaultdict(lambda: {"train": 0, "validation": 0})
    for c in clips:
        role = c.get("split")
        if role in ("train", "validation"):
            grouped[c["source_recording_id"]][role] += 1
    return {source: counts for source, counts in sorted(grouped.items())
            if counts["train"] and counts["validation"]}


def propose_grouped_split(clips: list[dict[str, Any]],
                          *, target_fraction: float = 0.15) -> dict[str, Any]:
    """Plan minimal source-level repairs without moving already-disjoint sources.

    Excluded clips remain excluded; reviewed state and transcript are immutable.
    Returns complete clip-ID-to-new-split changes for an explicit *opt-in* apply.
    This is an exact combinatorial search for modest source-group counts (the
    private session has six conflicts), not a general large-scale optimizer.
    """
    if not 0.0 < target_fraction < 1.0:
        raise ValueError("target_fraction must be within (0,1)")
    retained = [c for c in clips if c.get("split") in ("train", "validation")]
    ids = [c["id"] for c in clips]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate clip IDs")
    if not retained:
        raise ValueError("no retained TTS clips")
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in retained:
        sid = c.get("source_recording_id")
        if not sid:
            raise ValueError("missing source recording ID")
        dur = c.get("duration_seconds")
        if not isinstance(dur, (float, int)) or dur <= 0:
            raise ValueError("invalid clip duration")
        groups[sid].append(c)
    overlaps = find_split_overlaps(clips)
    mixed_sources = sorted(overlaps)
    total_duration = sum(float(c["duration_seconds"]) for c in retained)

    preferred_val_min = min(8, len(retained))
    variants: list[tuple[tuple[Any, ...], dict[str, str], dict[str, Any]]] = []
    # Realistic review sessions have few overlapping sources; cap enumeration.
    if len(mixed_sources) > 18:
        raise ValueError("too many overlapping source groups; repair in smaller batches")
    for roles in product(("train", "validation"), repeat=len(mixed_sources)):
        chosen = dict(zip(mixed_sources, roles))
        changed = {c["id"]: chosen[c["source_recording_id"]]
                   for c in retained
                   if c["source_recording_id"] in chosen
                   and c["split"] != chosen[c["source_recording_id"]]}
        val = [c for c in retained
               if chosen.get(c["source_recording_id"], c["split"]) == "validation"]
        train = [c for c in retained
                 if chosen.get(c["source_recording_id"], c["split"]) == "train"]
        train_duration = sum(float(c["duration_seconds"]) for c in train)
        val_duration = sum(float(c["duration_seconds"]) for c in val)
        if not train or not val or len(train) < 8 or train_duration < 60:
            continue
        fraction = val_duration / total_duration
        quality = (len(val) >= preferred_val_min
                   and 0.10 <= fraction <= 0.20)
        val_sources = len({c["source_recording_id"] for c in val})
        # Existing disjoint group choices stay fixed. Avoid unnecessarily
        # shifting approved clips while favoring meaningful heldout coverage.
        rank = (not quality, len(changed), -val_sources,
                abs(fraction - target_fraction), tuple(roles))
        variants.append((rank, changed, {
            "training_clips": len(train), "validation_clips": len(val),
            "train_seconds": round(train_duration, 3),
            "validation_seconds": round(val_duration, 3),
            "validation_fraction": round(fraction, 4),
            "validation_source_count": val_sources,
            "original_overlapping_sources": len(overlaps),
            "changed_clip_splits": len(changed),
            "target_fraction": target_fraction,
            "quality_band_satisfied": quality,
            "source_assignments": chosen,
        }))
    if not variants:
        raise ValueError("no possible non-overlapping train/validation plan with minimum training")
    _, changes, metrics = min(variants, key=lambda option: option[0])
    return {"changes": dict(sorted(changes.items())), "metrics": metrics}


def apply_grouped_split(manifest: dict[str, Any],
                        plan: dict[str, Any]) -> dict[str, Any]:
    """Pure, non-mutating application with invariants for review safety."""
    import copy
    out = copy.deepcopy(manifest)
    changes = plan["changes"]
    for clip in out["clips"]:
        if clip["id"] in changes:
            if clip["split"] == "exclude":
                raise ValueError("repair would modify an excluded clip")
            if changes[clip["id"]] not in ("train", "validation"):
                raise ValueError("unexpected target split")
            clip["split"] = changes[clip["id"]]
    if find_split_overlaps(out["clips"]):
        raise ValueError("repair left overlapping sources")
    before = {c["id"]: (c["transcript"], c["reviewed"],
                        c["source_recording_id"], c.get("relative_audio"))
              for c in manifest["clips"]}
    after = {c["id"]: (c["transcript"], c["reviewed"],
                       c["source_recording_id"], c.get("relative_audio"))
             for c in out["clips"]}
    if before != after:
        raise ValueError("repair altered transcript, review status, source or audio reference")
    return out
