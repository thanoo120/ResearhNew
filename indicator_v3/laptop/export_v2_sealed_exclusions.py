"""OWNER RUNS THIS (Claude does not): export a HASH/ID-ONLY exclusion list of the V2 sealed test for building V3 data.

Reads only the V2 sealed manifest (<base>/sealed_v2/sealed/manifest.jsonl): never an image, never a score, never a result. It
writes indicator_v3/config/v2_sealed_exclusions.json with the identifier columns only (sha256, group, row_id, prompt_hash and
any *_id column), so V3 data builders can refuse every V2 sealed image, Open Images/CGL source and OpenFake prompt.
It prints only counts and the output sha256. The V2 folder is not modified.

    cd D:\\Research\\AAWF-AI-Detection
    .\\.venv\\Scripts\\python.exe indicator_v3\\laptop\\export_v2_sealed_exclusions.py
"""
import argparse
import hashlib
import json
import os
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE = os.path.join(REPO, "v2_final_results")
OUT = os.path.join(REPO, "indicator_v3", "config", "v2_sealed_exclusions.json")
ID_FIELDS = ("sha256", "group", "row_id", "prompt_hash", "source_id", "image_id", "oi_id", "cgl_id")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--base", default=BASE); ap.add_argument("--out", default=OUT); a = ap.parse_args()
    man = os.path.join(a.base, "sealed_v2", "sealed", "manifest.jsonl")
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists already; nothing written")
    ids, n = {}, 0
    with open(man, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line); n += 1
            for k, v in r.items():
                if (k in ID_FIELDS or k.endswith("_id")) and v not in (None, ""):
                    ids.setdefault(k, set()).add(str(v))
    msha = hashlib.sha256(open(man, "rb").read()).hexdigest()
    rec = {"written": time.strftime("%Y-%m-%dT%H:%M:%S"), "from": "V2 sealed manifest (identifier columns only)", "manifest_sha256": msha,
           "rows": n, "ids": {k: sorted(v) for k, v in sorted(ids.items())}}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(rec, f)
    print(f"rows {n}; identifier columns exported: { {k: len(v) for k, v in ids.items()} }")
    print("written", a.out, "sha256", hashlib.sha256(open(a.out, "rb").read()).hexdigest())


if __name__ == "__main__":
    main()
