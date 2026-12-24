"""Access guard for every V3 development read (PROTOCOL_V3_DEV.md §3).

V3 development code may read V2 TRAINING/DEVELOPMENT data and features only. It must never read:
  * the V2 sealed test (any folder named sealed / sealed_v2, or holding SEALED.json);
  * V2 evaluation outputs that hold per-image sealed results (eval_v2/, v2_scores.jsonl, v1_scores.jsonl);
  * the V3 pilot set before the V3 freeze (any folder named v3_pilot or holding PILOT_SEALED.json);
  * restricted research data (frozen_test_split, TGIF testing, pilot_plan, tgif_sample, V1 held-out records).
`check(path)` raises PermissionError for such a path; `safe_listdir`/`safe_walk` never descend into one.
Only the V3 pilot scorer (written on Day 7, after the freeze) may pass allow_pilot=True."""
from __future__ import annotations

import os

BLOCKED_DIRS = {"sealed", "sealed_v2", "eval_v2", "frozen_test_split", "tgif", "tgif_sample", "pilot_plan", "testing"}
PILOT_DIRS = {"v3_pilot", "v3_pilot_sealed"}
BLOCKED_FILES = {"v2_scores.jsonl", "v1_scores.jsonl", "heldout_scores.jsonl", "v1_heldout_run.log", "sealed_test_record.json",
                 "seal_records_summary.json"}
MARKERS = {"SEALED.json": "sealed", "PILOT_SEALED.json": "pilot"}
# Identifier-only exclusion lists (no image, no score, no result). They are the ONLY files whose names would otherwise be refused that
# V3 data builders may read, and only through read_id_list(): exact file name, in a folder that itself passes the guard. Their content
# is used for exclusion only and is never printed (callers get counts).
ID_LISTS = {"v2_sealed_exclusions.json", "v3_pilot_exclusions.json"}


def _parts(path):
    p = os.path.abspath(str(path)).replace("\\", "/")
    return [x for x in p.split("/") if x]


def reason(path, allow_pilot=False):
    """Why `path` is refused, or None if a V3 development read may use it."""
    parts = _parts(path)
    low = [x.lower() for x in parts]
    for x in low:
        if x in BLOCKED_DIRS:
            return f"blocked folder '{x}'"
        if ("seal" in x or "heldout" in x) and not (allow_pilot and x in PILOT_DIRS):
            return f"name contains 'seal'/'heldout': '{x}'"
        if "testing" in x or "held_out" in x:          # AUD-V3-003: F-series testing_candidate folders and any held-out test material
            return f"name contains 'testing'/'held_out': '{x}'"
        if x in PILOT_DIRS and not allow_pilot:
            return f"V3 pilot folder '{x}' (sealed until the V3 freeze)"
    if low and low[-1] in BLOCKED_FILES:
        return f"blocked file '{parts[-1]}'"
    if low and low[-1].startswith(("sealed_report", "seal_records_summary")):
        return f"blocked file '{parts[-1]}'"
    d = os.path.abspath(str(path))
    d = d if os.path.isdir(d) else os.path.dirname(d)
    while True:
        for m, kind in MARKERS.items():
            if os.path.exists(os.path.join(d, m)) and not (kind == "pilot" and allow_pilot):
                return f"{kind} marker {m} in {d}"
        nd = os.path.dirname(d)
        if nd == d:
            return None
        d = nd


def check(path, allow_pilot=False):
    r = reason(path, allow_pilot)
    if r:
        raise PermissionError(f"V3 guard refused {path}: {r}")
    return path


def safe_listdir(d, allow_pilot=False):
    check(d, allow_pilot)
    return sorted(x for x in os.listdir(d) if reason(os.path.join(d, x), allow_pilot) is None)


def safe_walk(top, allow_pilot=False):
    """os.walk that never enters a refused folder and never yields a refused file."""
    check(top, allow_pilot)
    for root, dirs, files in os.walk(top):
        dirs[:] = sorted(x for x in dirs if reason(os.path.join(root, x), allow_pilot) is None)
        yield root, dirs, sorted(f for f in files if reason(os.path.join(root, f), allow_pilot) is None)


def read_id_list(path):
    """Load an identifier-only exclusion list (ID_LISTS). Refuses any other file, and any list stored in a refused folder."""
    import json
    name = os.path.basename(str(path))
    if name not in ID_LISTS:
        raise PermissionError(f"V3 guard: {name} is not an identifier-only exclusion list")
    check(os.path.dirname(os.path.abspath(str(path))))
    with open(path, encoding="utf-8") as f:
        return json.load(f)
