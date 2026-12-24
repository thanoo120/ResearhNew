"""V3 Day 3 -> laptop transfer (run ONCE on Colab, CPU runtime, after the r2 notebook's cells 1-2 so /content/v3 exists).

Lists exactly the Drive files the local Windows run needs, hashes every one (sha256) and writes
    MyDrive/AAWF_indicator_v3/local_transfer/transfer_manifest.json
and, with --zip, one uncompressed archive with the same files under their LOCAL names
    MyDrive/AAWF_indicator_v3/local_transfer/aawf_day3_local_transfer.zip
(single pass: each file is read once, hashed and written). Reads ONLY the listed files; every path passes v3guard first.
Never reads images, the pilot, V2 sealed data or V2 evaluation outputs. Nothing on Drive is modified or deleted.

    !python /content/drive/MyDrive/AAWF_indicator_v3/colab_make_transfer.py --zip

The same mapping is used locally (run_day3_local.py import --drive-root) when the files come from Google Drive for desktop.
STOP the Colab Day-3 run (cell 9/10) before running this: units written after the manifest would not be in it."""
from __future__ import annotations

import glob
import hashlib
import json
import os
import sys
import time
import zipfile

KEYS = ["clip_l14__multicrop__emb", "clip_l14__single__emb", "clip_b32__single__emb", "dino_b__single__emb",
        "dino_b__single__patchmean", "forensic16", "context"]
# (local folder name, base, path under base). The local folder NAME matters: the trainer derives row identities from it, and the
# Colab CPU run staged the folders under exactly these names (r2 notebook cell 6). The ORDER is the Table's folder order.
FEATURES = [("v2_traindev_v1", "V2", "features/traindev_v1"), ("v2_v1_250src", "V2", "features/v1_250src"),
            ("v2ext_traindev_v1", "V3", "day3/features/v2ext_traindev_v1"), ("v2ext_v1_250src", "V3", "day3/features/v2ext_v1_250src"),
            ("v3_dev", "V3", "day3/features/v3_dev")]
DAY3_TOP = ["timings.jsonl", "timings_cpu.jsonl", "extraction_smoke.json", "day2_shortfall_record.json", "v2_threshold_check.json",
            "day3_spec_approval.json", "e1_approval.json"]
TRAIN_TOP = ["families.json", "cpu_calibration.json", "cpu_progress.json", "selection.json", "preflight.json"]
ALLOWED_TOP = ("features/", "v2_bundle/", "day3/", "day2_dev/")


def items(v2, v3, guard):
    """[(local relative path, source path, required)] for the local Day-3 run. guard(path) raises for a protected path."""
    out = []

    def add(rel, src, req=True):
        guard(src)
        if os.path.isfile(src):
            out.append((rel, src, req))
        elif req:
            raise FileNotFoundError(f"required file missing on Drive: {src}")

    def ls(d, pat):
        if not os.path.isdir(d):
            return []
        guard(d); keep = []
        for p in sorted(glob.glob(os.path.join(d, pat))):
            try:
                guard(p); keep.append(p)
            except PermissionError:                         # a protected name is skipped, never read
                print(f"[guard] skipped protected path {p}")
        return keep

    feats = list(FEATURES)
    for p in ls(os.path.join(v3, "day3", "features"), "supp_*"):
        if os.path.isfile(os.path.join(p, "run_info.json")):
            feats.append((os.path.basename(p), "V3", "day3/features/" + os.path.basename(p)))
    for name, base, rel in feats:
        root = os.path.join(v2 if base == "V2" else v3, *rel.split("/"))
        for k in KEYS:
            add(f"features/{name}/{k}.npy", os.path.join(root, k + ".npy"))
        add(f"features/{name}/index.jsonl", os.path.join(root, "index.jsonl"))
        add(f"features/{name}/run_info.json", os.path.join(root, "run_info.json"), req=not name.startswith("v2_"))
        add(f"features/{name}/args.json", os.path.join(root, "args.json"), req=False)
    for f in ("bundle.json", "bundle.npz"):
        add(f"v2_bundle/{f}", os.path.join(v2, "models", "v2_bundle", f))
    d3 = os.path.join(v3, "day3")
    add("day3/preflight/preflight.json", os.path.join(d3, "preflight", "preflight.json"))
    add("day3/preflight/e1_prefit_confirmations.json", os.path.join(d3, "preflight", "e1_prefit_confirmations.json"))
    add("day3/preflight/protected_source_audit.json", os.path.join(d3, "preflight", "protected_source_audit.json"), req=False)
    for f in DAY3_TOP:
        add(f"day3/{f}", os.path.join(d3, f), req=False)
    tr = os.path.join(d3, "train")
    for f in TRAIN_TOP:
        add(f"day3/train/{f}", os.path.join(tr, f), req=(f == "families.json"))
    cands = ls(os.path.join(tr, "candidates"), "*.json")
    if not cands:
        raise FileNotFoundError(f"no saved candidates in {tr}/candidates")
    for p in cands:
        add(f"day3/train/candidates/{os.path.basename(p)}", p)
    for sub in ("cpu_parity", "gates"):
        for p in ls(os.path.join(tr, sub), "*.json"):
            add(f"day3/train/{sub}/{os.path.basename(p)}", p, req=False)
    ud = os.path.join(tr, "cpu_units")
    for cd in ls(ud, "*"):
        if os.path.isdir(cd):
            for p in ls(cd, "*"):
                if p.endswith((".json", ".npz")):
                    add(f"day3/train/cpu_units/{os.path.basename(cd)}/{os.path.basename(p)}", p, req=False)
    for p in ls(os.path.join(tr, "incidents"), "*"):          # incident records only, never the quarantined files
        add(f"day3/train/incidents/{os.path.basename(p)}/incident.json", os.path.join(p, "incident.json"), req=False)
    for p in ls(os.path.join(v3, "day2_dev", "gates"), "*.json"):
        add(f"day2_dev/gates/{os.path.basename(p)}", p, req=False)
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", action="store_true", help="also write the single transfer archive (uncompressed, about 3 GB)")
    ap.add_argument("--plan", action="store_true", help="sizes only (no hashing, no zip): writes transfer_plan.json, about 1 minute")
    ap.add_argument("--drive", default="/content/drive/MyDrive")
    ap.add_argument("--pkg", default="/content/v3", help="extracted r2 package (for v3guard)")
    a = ap.parse_args()
    sys.path.insert(0, a.pkg)
    import v3guard
    v2, v3 = os.path.join(a.drive, "AAWF_indicator_v2"), os.path.join(a.drive, "AAWF_indicator_v3")
    L = items(v2, v3, v3guard.check)
    dst = os.path.join(v3, "local_transfer"); v3guard.check(dst); os.makedirs(dst, exist_ok=True)
    if a.plan:
        groups = {}
        for rel, src, req in L:
            g = "/".join(rel.split("/")[:2]) if rel.startswith(("features/", "day3/train/")) else rel.split("/")[0]
            groups[g] = groups.get(g, 0) + os.path.getsize(src)
        plan = {"format": "aawf_v3_day3_transfer_plan/1", "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_files": len(L),
                "total_bytes": sum(groups.values()), "bytes_by_group": groups,
                "files": {rel: os.path.getsize(src) for rel, src, _ in L}}
        open(os.path.join(dst, "transfer_plan.json"), "w").write(json.dumps(plan, indent=1))
        for g, b in sorted(groups.items(), key=lambda kv: -kv[1]):
            print(f"{g:40s} {b / 2**30:8.3f} GB")
        print(f"TOTAL {len(L)} files, {plan['total_bytes'] / 2**30:.2f} GB (= transfer zip size, uncompressed); "
              f"{sum(r.startswith('day3/train/candidates/') for r in plan['files'])} candidate files, "
              f"{sum(r.startswith('day3/train/cpu_units/') for r in plan['files'])} unit files -> {dst}/transfer_plan.json")
        return
    zpath = os.path.join(dst, "aawf_day3_local_transfer.zip")
    zf = zipfile.ZipFile(zpath + ".part", "w", zipfile.ZIP_STORED, allowZip64=True) if a.zip else None
    man = {"format": "aawf_v3_day3_local_transfer/1", "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "files": {}}
    t0 = time.time(); tot = 0
    for i, (rel, src, req) in enumerate(L):
        h = hashlib.sha256(); n = 0
        with open(src, "rb") as fi:
            w = zf.open(rel, "w", force_zip64=True) if zf else None
            for b in iter(lambda: fi.read(1 << 22), b""):
                h.update(b); n += len(b)
                if w:
                    w.write(b)
            if w:
                w.close()
        man["files"][rel] = {"size": n, "sha256": h.hexdigest(), "source": os.path.relpath(src, a.drive).replace("\\", "/"), "required": req}
        tot += n
        if i % 25 == 0 or n > 1 << 28:
            print(f"[{i + 1}/{len(L)}] {rel} {n / 2**20:.0f} MB | total {tot / 2**30:.2f} GB | {time.time() - t0:.0f} s", flush=True)
    man["total_bytes"] = tot; man["n_files"] = len(L)
    js = json.dumps(man, indent=1)
    if zf:
        zf.writestr("transfer_manifest.json", js); zf.close(); os.replace(zpath + ".part", zpath)
    open(os.path.join(dst, "transfer_manifest.json"), "w").write(js)
    units = sum(r.startswith("day3/train/cpu_units/") for r in man["files"])
    cands = sum(r.startswith("day3/train/candidates/") for r in man["files"])
    print(f"done: {len(L)} files, {tot / 2**30:.2f} GB, {cands} candidate files, {units} saved unit files, {time.time() - t0:.0f} s")
    print("download:", os.path.join(dst, "transfer_manifest.json"), "and" if zf else "", zpath if zf else "")


if __name__ == "__main__":
    main()
