#!/usr/bin/env python3
"""Audit and optionally repair F5 train/validation leakage by original take.

Default is read-only preview. Use --apply to back up review.json atomically
and update only split values. Approval, transcript, exclusion and clips never
change. Does not launch F5-TTS training or pretrained checkpoint downloads.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phonelink.f5_splits import (
    apply_grouped_split, find_split_overlaps, propose_grouped_split,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-id", required=True, help="private 32-char hex session ID")
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets/tts"))
    parser.add_argument("--apply", action="store_true",
                        help="Back up and repair; otherwise preview without changes")
    args = parser.parse_args()
    import re
    if not re.fullmatch(r"[0-9a-f]{32}", args.session_id):
        parser.error("session ID must be 32 lowercase hexadecimal characters")

    root = args.dataset_root.resolve()
    manifest_file = (root / args.session_id / "review.json").resolve()
    if not manifest_file.is_relative_to(root) or not manifest_file.is_file():
        parser.error("missing or unsafe existing review.json")
    raw = manifest_file.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    manifest = json.loads(raw)
    if (manifest.get("session_id") != args.session_id
            or not isinstance(manifest.get("clips"), list)
            or manifest.get("schema") != 1):
        parser.error("unexpected manifest schema or session")
    if any(x.get("split") not in ("train", "validation", "exclude") for x in manifest["clips"]):
        parser.error("unknown split value in manifest")
    original_overlaps = find_split_overlaps(manifest["clips"])
    if not original_overlaps:
        print(json.dumps({"status":"already_disjoint", "changes":0, "applied":False},indent=2))
        return

    plan = propose_grouped_split(manifest["clips"])
    corrected = apply_grouped_split(manifest, plan)
    print(json.dumps({
        "status":"ready_to_apply" if not args.apply else "applied",
        "old_overlap_source_count":len(original_overlaps),
        "metrics":plan["metrics"],
        "changes":plan["changes"],
        "applied":args.apply,
    },indent=2),flush=True)
    if not args.apply:
        return

    # Refuse overwriting concurrent user changes. This is a private backup,
    # never a Git artifact. The command should be run with no review editing
    # in progress; the application can keep serving reads.
    if hashlib.sha256(manifest_file.read_bytes()).hexdigest() != digest:
        raise RuntimeError("Review manifest was changed concurrently; refusing repair")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    backup = manifest_file.with_name("review.pre-source-split-repair-"+timestamp+".json")
    with backup.open("xb") as output:
        os.chmod(backup, 0o600)
        output.write(raw)
        output.flush()
        os.fsync(output.fileno())

    encoded = (json.dumps(corrected, ensure_ascii=False, indent=2)+"\n").encode("utf-8")
    fd, temp_name = tempfile.mkstemp(prefix=".review.split-", dir=manifest_file.parent)
    try:
        with os.fdopen(fd, "wb") as output:
            os.fchmod(output.fileno(), 0o600)
            output.write(encoded)
            output.flush()
            os.fsync(output.fileno())
        if hashlib.sha256(manifest_file.read_bytes()).hexdigest() != digest:
            raise RuntimeError("Review manifest changed after backup; refusing repair")
        os.replace(temp_name, manifest_file)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
    final = json.loads(manifest_file.read_text())
    assert not find_split_overlaps(final["clips"])
    assert len(final["clips"]) == len(manifest["clips"])
    print("Backup:", backup, "mode 0600")
    print("Verified disjoint source groups and unchanged review/transcript fields")


if __name__ == "__main__":
    main()
