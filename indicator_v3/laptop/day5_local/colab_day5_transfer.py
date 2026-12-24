"""V3 Day 5: transfer of the calibration and dev_eval photo ORIGINALS to the laptop (run on Colab, CPU runtime; Drive is only read).

Image set (approved Day-5 spec 1.1, rows): every clean PHOTO row of calibration-role and dev_eval-role groups (v3data.role_of) in the
Day-3 feature indexes:
  V3 store      MyDrive/AAWF_indicator_v3/day2_dev/store/<file>                 (index day3/features/v3_dev)
  V2 traindev   MyDrive/AAWF_indicator_v2/traindev_v1/traindev/<file>          (index AAWF_indicator_v2/features/traindev_v1)
  V1 devgen     MyDrive/AAWF_indicator_v1/devgen/<file>                         (index AAWF_indicator_v2/features/v1_250src)
V1 held-out-split rows are dropped BEFORE any path is formed (E1); every path passes v3guard.check before it is opened. Images already
transferred on Day 4 (sha256 in local_transfer/day4_transfer_manifest.json) are skipped. Degraded versions are NOT transferred: the
laptop re-creates them with the same seeded code and checks them against the Day-3 features (spec condition_parity_precheck).

  !python colab_day5_transfer.py            sizes only: day5_transfer_census.json
  !python colab_day5_transfer.py --zip      + sha256 of every file against the index + one uncompressed zip

Outputs (MyDrive/AAWF_indicator_v3/local_transfer/): day5_transfer_census.json, day5_transfer_manifest.json, aawf_day5_images.zip."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import zipfile

PKG_NAME = "indicator_v3_package_d3cpu_r2.zip"
PKG_SHA = "9cb2963fed875d90abe388beece49f2b6b8f5ced1d0070241a616a96a18f7448"
MARK = ".extract_complete.json"
NEEDED = ("v3guard.py", "v3data.py", "processing/normalise.py", "eval/families.py", "config/v3_dataset_rules.json")
ROLES = ("calibration", "dev_eval")


def ensure_pkg(dest, pkg_zip):
    """Verified package (archive + every member sha256), extracted all-or-nothing to `dest`, first on sys.path (as Day 4)."""
    import io
    import shutil

    def ok_tree(root, info):
        try:
            if json.load(open(os.path.join(root, MARK)))["package_sha256"] != PKG_SHA:
                return False
        except Exception:  # noqa: BLE001
            return False
        return all(os.path.isfile(os.path.join(root, n)) and hashlib.sha256(open(os.path.join(root, n), "rb").read()).hexdigest() == h
                   for n, h in info["files"].items())
    if not os.path.isfile(pkg_zip):
        raise SystemExit(f"V3 package not found: {pkg_zip}. Upload {PKG_NAME} (indicator_v3/colab/dist/) to MyDrive/AAWF_indicator_v3/")
    raw = open(pkg_zip, "rb").read(); got = hashlib.sha256(raw).hexdigest()
    if got != PKG_SHA:
        raise SystemExit(f"wrong V3 package {pkg_zip}: sha256 {got[:12]}, expected {PKG_SHA[:12]}")
    zf = zipfile.ZipFile(io.BytesIO(raw)); info = json.loads(zf.read("package_info.json"))
    for n, h in info["files"].items():
        if hashlib.sha256(zf.read(n)).hexdigest() != h:
            raise SystemExit(f"package member {n} fails its sha256: re-upload {PKG_NAME}")
    if not ok_tree(dest, info):
        stage = dest + ".partial"
        for p in (dest, stage):
            if os.path.exists(p):
                shutil.rmtree(p)
        zf.extractall(stage); json.dump({"package_sha256": PKG_SHA, "at": time.strftime("%Y-%m-%dT%H:%M:%S")}, open(os.path.join(stage, MARK), "w"))
        if not ok_tree(stage, info):
            raise SystemExit("package extraction incomplete: rerun")
        os.rename(stage, dest); print(f"[pkg] extracted and verified {len(info['files'])} files -> {dest}")
    else:
        print(f"[pkg] reusing verified extraction {dest}")
    miss = [n for n in NEEDED if not os.path.isfile(os.path.join(dest, n))]
    if miss:
        raise SystemExit(f"package lacks {miss}: wrong package")
    for k in [k for k in sys.modules if k.split(".")[0] in ("v3guard", "v3data", "processing", "eval", "features", "global_head")]:
        del sys.modules[k]
    while dest in sys.path:
        sys.path.remove(dest)
    sys.path.insert(0, dest)


def rows(drive, v3guard, v3data):
    """(src, rel, abs path, sha256) of every clean calibration / dev_eval photo image, deduplicated by sha256 (first kept)."""
    V3S = os.path.join(drive, "AAWF_indicator_v3", "day2_dev", "store")
    V2B = os.path.join(drive, "AAWF_indicator_v2", "traindev_v1", "traindev")
    V1B = os.path.join(drive, "AAWF_indicator_v1", "devgen")
    srcs = (("v3", os.path.join(drive, "AAWF_indicator_v3", "day3", "features", "v3_dev", "index.jsonl"), V3S),
            ("v2td", os.path.join(drive, "AAWF_indicator_v2", "features", "traindev_v1", "index.jsonl"), V2B),
            ("v1", os.path.join(drive, "AAWF_indicator_v2", "features", "v1_250src", "index.jsonl"), V1B))
    out, seen, cnt = [], set(), {}
    for src, idx, base in srcs:
        v3guard.check(idx); v3guard.check(base)
        for l in open(idx, encoding="utf-8"):
            r = json.loads(l)
            if r.get("condition") != "clean" or r.get("domain", "photo") != "photo":
                continue
            if src == "v1" and r.get("v1_split") not in ("train", "dev"):
                continue                                   # E1: the V1 held-out split never enters; no path is formed for it
            role = v3data.role_of(str(r["group"]))
            if role not in ROLES:
                continue
            k = (src, role); cnt[k] = cnt.get(k, 0) + 1
            if r["sha256"] in seen:
                continue
            seen.add(r["sha256"]); out.append((src, f"{src}/{r['file']}", os.path.join(base, *r["file"].split("/")), r["sha256"], role))
    return out, {f"{a}|{b}": v for (a, b), v in sorted(cnt.items())}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", action="store_true"); ap.add_argument("--drive", default="/content/drive/MyDrive")
    ap.add_argument("--pkg", default="/content/v3"); ap.add_argument("--pkg-zip", default=None)
    a = ap.parse_args()
    ensure_pkg(a.pkg, a.pkg_zip or os.path.join(a.drive, "AAWF_indicator_v3", PKG_NAME))
    import v3guard
    import v3data
    dst = os.path.join(a.drive, "AAWF_indicator_v3", "local_transfer"); v3guard.check(dst); os.makedirs(dst, exist_ok=True)
    R, rows_by = rows(a.drive, v3guard, v3data)
    d4 = os.path.join(dst, "day4_transfer_manifest.json"); have = set()
    if os.path.isfile(d4):
        have = {m["sha256"] for m in json.load(open(d4))["files"].values()}
    todo = [r for r in R if r[3] not in have]
    for _, _, p, _, _ in todo:
        v3guard.check(p)
    miss = [rel for _, rel, p, _, _ in todo if not os.path.isfile(p)]
    if miss:
        raise SystemExit(f"{len(miss)} source files missing on Drive (e.g. {miss[:2]}): stop")
    size = sum(os.path.getsize(p) for _, _, p, _, _ in todo)
    cen = {"format": "aawf_v3_day5_transfer_census/1", "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "clean_rows_by_src_role": rows_by,
           "distinct_images": len(R), "already_on_laptop_day4": len(R) - len(todo), "to_transfer": len(todo), "transfer_bytes": size,
           "by_src": {s: sum(r[0] == s for r in todo) for s in ("v3", "v2td", "v1")}}
    open(os.path.join(dst, "day5_transfer_census.json"), "w").write(json.dumps(cen, indent=1))
    print(f"[census] {len(R)} distinct calibration/dev_eval photo images; {len(R) - len(todo)} already on the laptop (Day 4); "
          f"to transfer {len(todo)} = {size / 2**30:.2f} GB {cen['by_src']}")
    if not a.zip:
        return
    zpath = os.path.join(dst, "aawf_day5_images.zip"); zf = zipfile.ZipFile(zpath + ".part", "w", zipfile.ZIP_STORED, allowZip64=True)
    man = {"format": "aawf_v3_day5_transfer/1", "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "files": {}}; bad = []; t0 = time.time()
    for i, (src, rel, p, want, role) in enumerate(todo):
        h = hashlib.sha256(); n = 0
        with open(p, "rb") as fi, zf.open(rel, "w", force_zip64=True) as w:
            for b in iter(lambda: fi.read(1 << 22), b""):
                h.update(b); n += len(b); w.write(b)
        d = h.hexdigest(); man["files"][rel] = {"size": n, "sha256": d}
        if d != want:
            bad.append(rel)
        if i % 300 == 0:
            print(f"[zip] {i + 1}/{len(todo)} {time.time() - t0:.0f} s", flush=True)
    man["index_sha_mismatch"] = bad
    js = json.dumps(man, indent=1); zf.writestr("day5_transfer_manifest.json", js); zf.writestr("day5_transfer_census.json", json.dumps(cen, indent=1))
    zf.close(); os.replace(zpath + ".part", zpath); open(os.path.join(dst, "day5_transfer_manifest.json"), "w").write(js)
    print(f"[zip] done {len(todo)} files; sha mismatches vs index: {len(bad)} -> {zpath}")
    if bad:
        raise SystemExit("sha256 differs from the feature index for some files: do not use this zip")


if __name__ == "__main__":
    main()
