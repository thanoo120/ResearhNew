"""Copy the reusable V2 modules into indicator_v3 BYTE-EXACT and record their provenance (V2_REUSE.json).

V2 files are only read. Each copy is checked against its V2 original and, where the V2 model freeze lists the file, against the
frozen hash in v2_final_results/models/freeze_v2.json ("code" section). A later V3 change to a copied file is detected by
`--check` (it reports which copies now differ from their V2 original); such changes must be recorded in PROTOCOL_V3_DEV.md §10.

    python tools/vendor_v2.py            # copy (refuses to overwrite a copy that differs from V2) + write V2_REUSE.json
    python tools/vendor_v2.py --check    # report copies that differ from V2 (no writes)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time

V3 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(V3)
V2 = os.path.join(REPO, "indicator_v2")
FREEZE = os.path.join(REPO, "v2_final_results", "models", "freeze_v2.json")
FILES = [
    "processing/__init__.py", "processing/conditions.py", "processing/normalise.py", "processing/content_edits.py",
    "features/__init__.py", "features/extract.py", "features/run_extract.py", "features/score_pass.py",
    "global_head/__init__.py", "global_head/select.py",
    "local_det/__init__.py", "local_det/hires_grid.py", "local_det/train.py",
    "fusion/__init__.py", "fusion/aawf.py", "fusion/context_features.py", "fusion/evaluate.py", "fusion/fit.py",
    "eval/__init__.py", "eval/stats.py", "eval/families.py", "eval/sample_size.py",
]
# Day 2 (2026-12-14): data-building code reused READ-ONLY (source path relative to the repository -> path in indicator_v3)
EXTRA = [
    ("indicator_v2/colab/v2data.py", "v2data.py"),                       # OpenFake index/fetch, prompt rules, CGL, graphic inpainting
    ("indicator_v2/eval/check_candidate.py", "eval/check_candidate.py"),  # exclusion Gate (sha256 / source id / pHash <= 8)
    ("indicator_v2/config/test_exclusions.json", "config/v2_test_exclusions.json"),  # V1 sources + external cases (no sealed data)
    ("indicator_v1/colab/datagen.py", "v1_datagen.py"),                  # V1 Open Images pipeline (URLs, COCO rule, editors, composite)
]
PAIRS = [(os.path.join(V2, f), f) for f in FILES] + [(os.path.join(REPO, *s.split("/")), d) for s, d in EXTRA]
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--check", action="store_true"); a = ap.parse_args(argv)
    frozen = json.load(open(FREEZE, encoding="utf-8"))["code"] if os.path.exists(FREEZE) else {}
    rec, changed = {}, []
    recorded = {}
    if a.check and not os.path.isdir(V2):          # Colab: no V2 tree; compare with the hashes recorded when the copies were made
        recorded = {f: r["v2_sha256"] for f, r in json.load(open(os.path.join(V3, "V2_REUSE.json"), encoding="utf-8"))["files"].items()}
    for src, f in PAIRS:
        dst = os.path.join(V3, *f.split("/"))
        s = recorded[f] if recorded else sha(src)
        if a.check:
            if not os.path.exists(dst) or sha(dst) != s:
                changed.append(f)
            continue
        if os.path.exists(dst) and sha(dst) != s:
            raise SystemExit(f"refused: {f} already differs from V2 in indicator_v3 (a V3 change); record it instead of overwriting")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.exists(dst):
            shutil.copyfile(src, dst)
        assert sha(dst) == s, f
        rec[f] = {"v2_sha256": s, "v2_model_freeze_sha256": frozen.get(f), "matches_v2_model_freeze": (frozen.get(f) == s) if f in frozen else None,
                  "source": os.path.relpath(src, REPO).replace("\\", "/")}
    if a.check:
        print("copies that differ from V2:", changed or "none"); return changed
    bad = [f for f, r in rec.items() if r["matches_v2_model_freeze"] is False]
    json.dump({"written": time.strftime("%Y-%m-%dT%H:%M:%S"), "source": "indicator_v2 (read only)", "rule": "byte-exact copies; V2 files are never modified",
               "files": rec, "differs_from_v2_model_freeze": bad}, open(os.path.join(V3, "V2_REUSE.json"), "w", encoding="utf-8"), indent=1)
    print(f"{len(rec)} V2 files copied byte-exact; {sum(r['matches_v2_model_freeze'] is True for r in rec.values())} match the V2 model freeze;"
          f" differing from the freeze: {bad or 'none'}")
    return rec


if __name__ == "__main__":
    sys.exit(0 if main() is not None else 1)
