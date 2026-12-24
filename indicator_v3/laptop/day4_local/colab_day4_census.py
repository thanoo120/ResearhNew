"""V3 Day 4: image census and laptop transfer of the partial-detection set (run on Colab, CPU runtime; no GPU; Drive is only read).

Image set (Day-4 spec, all roles so Day 5 needs no second download):
  V3 store (MyDrive/AAWF_indicator_v3/day2_dev/store): P (600), A with tag 'partial' (600), A_reenc (600): original file, 512 normalised
     file, and for P the native mask and the 512 mask.
  V1 (MyDrive/AAWF_indicator_v1/devgen): v1_P (with mask) and v1_A of the V1 train and dev splits. V1 held-out-split rows are
     excluded (amendment E1) BEFORE any path is formed; every path also passes v3guard.check first.
  Existing V2 local features for V1 rows (MyDrive/AAWF_indicator_v2/features/v1_250src/local_dino_b@896.npy + local_rows.npy), if present.
Rows come from the Day-3 feature indexes (day3/features/v3_dev/index.jsonl, AAWF_indicator_v2/features/v1_250src/index.jsonl).

  !python colab_day4_census.py              census only (sizes + mask geometry; ~5-10 min): day4_census.json
  !python colab_day4_census.py --zip        census + sha256 check against the indexes + one uncompressed zip for the laptop

Outputs (MyDrive/AAWF_indicator_v3/local_transfer/): day4_census.json, day4_transfer_manifest.json, aawf_day4_images.zip.
The census holds sizes, mask-pixel counts and keys of development images only (no pilot, no sealed, no held-out item)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import zipfile

V3_CELLS = ("P", "A", "A_reenc")

PKG_NAME = "indicator_v3_package_d3cpu_r2.zip"
PKG_SHA = "9cb2963fed875d90abe388beece49f2b6b8f5ced1d0070241a616a96a18f7448"   # the verified r2 package (Day-3 CPU resume)
MARK = ".extract_complete.json"
NEEDED = ("v3guard.py", "v3data.py", "processing/normalise.py", "eval/families.py", "config/v3_dataset_rules.json")


def ensure_pkg(dest, pkg_zip):
    """Make the verified V3 package importable from `dest`: reuse a verified extraction, else verify the zip (sha256 of the archive
    and of every member against package_info.json) and extract it all-or-nothing. Then put `dest` first on sys.path."""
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
        raise SystemExit(f"V3 package not found: {pkg_zip}. Upload {PKG_NAME} (indicator_v3/colab/dist/ on the laptop) to MyDrive/AAWF_indicator_v3/")
    raw = open(pkg_zip, "rb").read(); got = hashlib.sha256(raw).hexdigest()
    if got != PKG_SHA:
        raise SystemExit(f"wrong V3 package {pkg_zip}: sha256 {got[:12]}, expected {PKG_SHA[:12]}: re-upload {PKG_NAME}")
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


def rows(drive):
    v3i = os.path.join(drive, "AAWF_indicator_v3", "day3", "features", "v3_dev", "index.jsonl")
    v1i = os.path.join(drive, "AAWF_indicator_v2", "features", "v1_250src", "index.jsonl")
    out = []
    for l in open(v3i, encoding="utf-8"):
        r = json.loads(l)
        if r["condition"] != "clean" or r["cell"] not in V3_CELLS or (r["cell"] == "A" and r.get("tag") != "partial"):
            continue
        out.append({"src": "v3", "key": r["key"], "cell": r["cell"], "group": r["group"], "role": r["role"], "file": r["file"],
                    "sha256": r["sha256"], "norm_file": r["norm_file"], "norm_sha256": r["norm_sha256"], "mask_file": r.get("mask_file"),
                    "mask512_file": r.get("mask512_file"), "editor": r.get("editor"), "stratum": r.get("stratum"),
                    "ai_area_512": r.get("ai_area_512"), "ai_area_native": r.get("ai_area_native")})
    seen = set()
    for l in open(v1i, encoding="utf-8"):
        r = json.loads(l)
        if r["condition"] != "clean" or r["cell"] not in ("v1_P", "v1_A") or r.get("v1_split") not in ("train", "dev"):
            continue                                  # held-out split never enters (E1); only V1 train / dev
        if r["sha256"] in seen:
            continue
        seen.add(r["sha256"])
        out.append({"src": "v1", "key": f"{r['cell']}/{r['group']}", "cell": r["cell"], "group": str(r["group"]), "role": None,
                    "file": r["file"], "sha256": r["sha256"], "norm_file": r["file"], "norm_sha256": r["sha256"],
                    "mask_file": r.get("mask_file"), "mask512_file": r.get("mask_file"), "v1_split": r["v1_split"]})
    return out


def main():
    import argparse
    import numpy as np
    from PIL import Image
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", action="store_true")
    ap.add_argument("--drive", default="/content/drive/MyDrive")
    ap.add_argument("--pkg", default="/content/v3", help="extracted V3 package (v3guard, v3data.role_of)")
    ap.add_argument("--v1-base", default=None, help="default MyDrive/AAWF_indicator_v1/devgen")
    ap.add_argument("--pkg-zip", default=None, help="default MyDrive/AAWF_indicator_v3/indicator_v3_package_d3cpu_r2.zip")
    a = ap.parse_args()
    ensure_pkg(a.pkg, a.pkg_zip or os.path.join(a.drive, "AAWF_indicator_v3", PKG_NAME))
    import v3guard
    import v3data
    V3S = os.path.join(a.drive, "AAWF_indicator_v3", "day2_dev", "store"); V1B = a.v1_base or os.path.join(a.drive, "AAWF_indicator_v1", "devgen")
    dst = os.path.join(a.drive, "AAWF_indicator_v3", "local_transfer"); v3guard.check(dst); os.makedirs(dst, exist_ok=True)
    R = rows(a.drive); t0 = time.time(); img = []; files = []; seen = set()
    for i, r in enumerate(R):
        base = V3S if r["src"] == "v3" else V1B
        if r["role"] is None:
            r["role"] = v3data.role_of(r["group"])
        paths = {"orig": r["file"], "norm": r["norm_file"]}
        if r.get("mask_file"):
            paths["mask"] = r["mask_file"]
        if r.get("mask512_file") and r["mask512_file"] != r.get("mask_file"):
            paths["mask512"] = r["mask512_file"]
        rec = {k: r[k] for k in ("src", "key", "cell", "group", "role", "editor", "stratum", "ai_area_512", "ai_area_native") if k in r}
        rec["files"] = {}; rec["orig_sha256"] = r["sha256"]
        for kind, rel in paths.items():
            p = os.path.join(base, *rel.split("/")); v3guard.check(p)
            rec[f"{kind}_bytes"] = os.path.getsize(p)
            local = f"{r['src']}/{rel}"; rec["files"][kind] = local
            if local not in seen:
                seen.add(local); files.append((local, p, r["sha256"] if kind == "orig" else (r["norm_sha256"] if kind == "norm" else None)))
        with Image.open(os.path.join(base, *r["file"].split("/"))) as im:
            w, h = im.size; rec["exif_orientation"] = (im.getexif() or {}).get(274, 1)
            if rec["exif_orientation"] in (5, 6, 7, 8):
                w, h = h, w                              # decode_rgb applies the EXIF orientation first
        rec["w"], rec["h"] = w, h; s = min(w, h); rec["square_side"] = s
        if r.get("mask_file"):                          # where the labelled pixels lie relative to the analysed centre square
            m = np.asarray(Image.open(os.path.join(base, *r["mask_file"].split("/"))).convert("L")) >= 128
            mh, mw = m.shape; ms = min(mh, mw); y, x = (mh - ms) // 2, (mw - ms) // 2
            tot = int(m.sum()); ins = int(m[y:y + ms, x:x + ms].sum())
            rec.update({"mask_shape": [mw, mh], "mask_px": tot, "mask_px_in_square": ins, "mask_px_outside_square": tot - ins,
                        "region_square": round(ins / float(ms * ms), 5)})
        img.append(rec)
        if i % 200 == 0:
            print(f"[census] {i + 1}/{len(R)} {time.time() - t0:.0f} s", flush=True)
    sides = np.array([r["square_side"] for r in img if r["src"] == "v3"])
    P = [r for r in img if r["cell"] == "P"]
    tot_mask = sum(r["mask_px"] for r in P); out_mask = sum(r["mask_px_outside_square"] for r in P)
    cen = {"format": "aawf_v3_day4_census/1", "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "n_images": len(img),
           "by_src_cell_role": {}, "bytes_total": int(sum(v for r in img for k, v in r.items() if k.endswith("_bytes"))),
           "v3_square_side": {q: float(np.percentile(sides, q)) for q in (0, 5, 25, 50, 75, 95, 100)} if len(sides) else {},
           "v3_megapixels_full": {q: float(np.percentile([r["w"] * r["h"] / 1e6 for r in img if r["src"] == "v3"], q)) for q in (5, 50, 95)},
           "v3_P_mask": {"images": len(P), "mask_px_total": tot_mask, "mask_px_outside_square": out_mask,
                         "share_outside_square": out_mask / tot_mask if tot_mask else None,
                         "images_with_any_outside": sum(r["mask_px_outside_square"] > 0 for r in P),
                         "note": "V3 inpainting edits ONLY the centre square (v3data.inpaint_native); native-mask pixels outside it are unedited source pixels"},
           "exif_rotated_images": sum(r.get("exif_orientation", 1) not in (1, None) for r in img), "images": img}
    for r in img:
        k = f"{r['src']}|{r['cell']}|{r['role']}"; cen["by_src_cell_role"][k] = cen["by_src_cell_role"].get(k, 0) + 1
    v2l = os.path.join(a.drive, "AAWF_indicator_v2", "features", "v1_250src")
    for f in ("local_dino_b@896.npy", "local_rows.npy"):
        p = os.path.join(v2l, f)
        if os.path.isfile(p):
            files.append((f"v2_local_v1_250src/{f}", p, None)); cen.setdefault("v2_local_features", {})[f] = os.path.getsize(p)
    cen["n_files"] = len(files); cen["transfer_bytes"] = int(sum(os.path.getsize(p) for _, p, _ in files))
    open(os.path.join(dst, "day4_census.json"), "w").write(json.dumps(cen, indent=1))
    print(f"[census] {len(img)} images, {len(files)} files, transfer {cen['transfer_bytes'] / 2**30:.2f} GB; V3 square side median "
          f"{cen['v3_square_side'].get(50)}; P mask outside square {cen['v3_P_mask']['share_outside_square']} -> {dst}/day4_census.json")
    if not a.zip:
        return
    zpath = os.path.join(dst, "aawf_day4_images.zip"); zf = zipfile.ZipFile(zpath + ".part", "w", zipfile.ZIP_STORED, allowZip64=True)
    man = {"format": "aawf_v3_day4_transfer/1", "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "files": {}}; bad = []
    for i, (rel, p, want) in enumerate(files):
        h = hashlib.sha256(); n = 0
        with open(p, "rb") as fi, zf.open(rel, "w", force_zip64=True) as w:
            for b in iter(lambda: fi.read(1 << 22), b""):
                h.update(b); n += len(b); w.write(b)
        d = h.hexdigest(); man["files"][rel] = {"size": n, "sha256": d}
        if want and d != want:
            bad.append(rel)
        if i % 300 == 0:
            print(f"[zip] {i + 1}/{len(files)} {time.time() - t0:.0f} s", flush=True)
    man["index_sha_mismatch"] = bad
    js = json.dumps(man, indent=1); zf.writestr("day4_transfer_manifest.json", js); zf.writestr("day4_census.json", json.dumps(cen, indent=1))
    zf.close(); os.replace(zpath + ".part", zpath); open(os.path.join(dst, "day4_transfer_manifest.json"), "w").write(js)
    print(f"[zip] done {len(files)} files; sha mismatches vs index: {len(bad)} -> {zpath}")
    if bad:
        raise SystemExit("sha256 differs from the feature index for some files: do not use this zip; send day4_transfer_manifest.json")


if __name__ == "__main__":
    main()
