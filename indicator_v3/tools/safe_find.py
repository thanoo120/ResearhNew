"""Protected-path-aware search for the repository (AUDIT_HISTORY_V3.md, AUD-V3-001/002 corrective action).

Every directory is checked BEFORE it is opened: a protected directory is never listed (no os.scandir on it), never stat'ed
inside, and never content-searched. Protected = v3guard.reason(...) (sealed*, *heldout*, eval_v2, V3 pilot, frozen_test_split,
tgif*, pilot_plan, testing) plus the repository-specific list below. Output never names anything inside a protected directory;
pruned directories are reported only by their own path.

    python tools/safe_find.py D:\\Research\\AAWF-AI-Detection --name "*.py" --contains blockchain
    python tools/safe_find.py D:\\Research\\AAWF-AI-Detection\\v2_final_results --newer indicator_v3\\V2_REUSE.json
"""
from __future__ import annotations

import argparse
import fnmatch
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__)); V3 = os.path.dirname(HERE); REPO = os.path.dirname(V3)
sys.path.insert(0, V3)
import v3guard  # noqa: E402

REPO_PROTECTED = [  # relative to the repository root, compared case-insensitively
    "v2_final_results/sealed_v2", "v2_final_results/eval_v2",
    "data/frozen_test_split", "data/tgif", "data/tgif_derived", "data/external/tgif_sample", "data/pilot_plan",
    "experiments/r3d9/laptop/raw", "experiments/r3d8/laptop/raw", ".git", ".venv", "indicator_v1/.venv", "envs",
]


def protected(path):
    """Reason string if `path` must not be opened/listed/searched, else None."""
    r = v3guard.reason(path)
    if r:
        return r
    norm = "/" + os.path.abspath(path).replace("\\", "/").lower().strip("/") + "/"
    try:
        rel = os.path.relpath(os.path.abspath(path), REPO).replace("\\", "/").lower()
    except ValueError:                       # another drive: match the protected tails anywhere in the path
        rel = norm.strip("/")
    for p in REPO_PROTECTED:
        if rel == p or rel.startswith(p + "/") or "/" + p + "/" in norm:
            return f"repository-protected '{p}'"
    if "/data/" in "/" + rel + "/" and any(x in rel for x in ("frozen_test_split", "tgif", "pilot_plan", "testing")):
        return "restricted data path"
    return None


def walk(top, pruned=None):
    """Yield (dirpath, [file names]) for every non-protected directory under `top`; protected children are pruned before scandir."""
    if protected(top):
        raise PermissionError(f"refused: {top} is protected ({protected(top)})")
    stack = [os.path.abspath(top)]
    while stack:
        d = stack.pop()
        files, subdirs = [], []
        with os.scandir(d) as it:
            for e in it:
                p = os.path.join(d, e.name)
                if protected(p):                 # decided from the path alone, before any access to p
                    if pruned is not None and e.is_dir(follow_symlinks=False):
                        pruned.append(p)
                    continue
                if e.is_dir(follow_symlinks=False):
                    subdirs.append(p)
                elif e.is_file(follow_symlinks=False):
                    files.append(e.name)
        yield d, sorted(files)
        stack.extend(sorted(subdirs, reverse=True))


def search(top, name="*", contains=None, newer=None, max_bytes=20 << 20):
    pruned, hits = [], []
    t0 = os.path.getmtime(newer) if newer else None
    for d, files in walk(top, pruned):
        for f in files:
            if not fnmatch.fnmatch(f.lower(), name.lower()):
                continue
            p = os.path.join(d, f)
            if t0 is not None and os.path.getmtime(p) <= t0:
                continue
            if contains is not None:
                if os.path.getsize(p) > max_bytes:
                    continue
                try:
                    if contains.lower() not in open(p, encoding="utf-8", errors="ignore").read().lower():
                        continue
                except OSError:
                    continue
            hits.append(p)
    return hits, pruned


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("top"); ap.add_argument("--name", default="*"); ap.add_argument("--contains")
    ap.add_argument("--newer"); a = ap.parse_args(argv)
    hits, pruned = search(a.top, a.name, a.contains, a.newer)
    for h in hits:
        print(h)
    print(f"[safe_find] {len(hits)} matches; {len(pruned)} protected directories pruned before traversal")
    return hits


if __name__ == "__main__":
    main()
