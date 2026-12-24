"""Synthetic end-to-end test of the Day-4 laptop pipeline (no real image, no Drive, no protected path).

A fake My Drive tree (V3 store with P / A / A_reenc of several native sizes, P masks that ALSO extend outside the centre square,
V1 P / A at 512, the two feature indexes) -> the real colab_day4_census.py (--zip) -> import -> census -> bench -> extract (refused
before approval, then with a TEST approvals file) -> G5 for every feature set -> select -> final -> heatmaps -> report -> zip,
then resume after one lost feature file. Backbone = d4local's fixed random projection (fake_backbone) for speed."""
from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import d4local as D  # noqa: E402


def tex(h, w, rng, smooth):
    a = rng.normal(128, 40, (h, w, 3))
    if smooth:
        from scipy.ndimage import gaussian_filter
        a = gaussian_filter(a, (2.5, 2.5, 0)) * 1.0 + 0
    return np.clip(a, 0, 255).astype(np.uint8)


def jpg(a):
    b = io.BytesIO(); Image.fromarray(a).save(b, "JPEG", quality=92); return b.getvalue()


def png(a):
    b = io.BytesIO(); Image.fromarray(a).save(b, "PNG"); return b.getvalue()


def sq512(a, nearest=False):
    h, w = a.shape[:2]; s = min(h, w); y, x = (h - s) // 2, (w - s) // 2
    return np.asarray(Image.fromarray(a[y:y + s, x:x + s]).resize((512, 512), Image.NEAREST if nearest else Image.BICUBIC))


def build(root):
    import hashlib
    sys.path.insert(0, D.PKG)
    import v3data
    rng = np.random.default_rng(0); drv = os.path.join(root, "MyDrive"); st = os.path.join(drv, "AAWF_indicator_v3", "day2_dev", "store")
    v1 = os.path.join(drv, "AAWF_indicator_v1", "devgen"); idx3, idx1 = [], []
    sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731

    def put(base, rel, b):
        p = os.path.join(base, *rel.split("/")); os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "wb").write(b); return sha(b)
    n_train = i = 0
    while n_train < 40:
        g = f"oi:syn{i:04d}"; i += 1; role = v3data.role_of(g); n_train += role == "train"
        if role != "train" and i % 3:
            continue
        h, w = [(560, 760), (640, 640), (700, 540), (600, 900)][i % 4]; src = tex(h, w, rng, False); s = min(h, w); y0, x0 = (h - s) // 2, (w - s) // 2
        m = np.zeros((h, w), np.uint8); a0 = int(s * (0.15 + 0.25 * rng.random())); yy, xx = y0 + rng.integers(0, s - a0), x0 + rng.integers(0, s - a0)
        m[yy:yy + a0, xx:xx + a0] = 255
        if h != w:
            m[:20, :40] = 255                                              # label outside the square: never edited
        p_img = src.copy(); edit = tex(h, w, rng, True); p_img[m > 0] = edit[m > 0]; p_img[:20, :40] = src[:20, :40]   # outside: source pixels
        for cell, im in (("A", src), ("A_reenc", src), ("P", p_img)):
            stem = f"{cell}__{g.replace(':', '_')}"; ob = jpg(im); nb = png(sq512(im))
            r = {"key": f"{cell}/{g}", "cell": cell, "group": g, "role": role, "condition": "clean", "tag": "partial", "origin": "v3_dev",
                 "file": f"orig/{cell}/{stem}.jpg", "sha256": put(st, f"orig/{cell}/{stem}.jpg", ob), "norm_file": f"norm/{cell}/{stem}.png",
                 "norm_sha256": put(st, f"norm/{cell}/{stem}.png", nb)}
            if cell == "P":
                put(st, f"masks/P/{stem}_mask.png", png(np.dstack([m] * 3))); m5 = sq512(m, True); put(st, f"masks/P/{stem}_mask512.png", png(np.dstack([m5] * 3)))
                r.update({"mask_file": f"masks/P/{stem}_mask.png", "mask512_file": f"masks/P/{stem}_mask512.png", "editor": ["sd2-inpaint", "sdxl-inpaint"][i % 2],
                          "stratum": "medium", "ai_area_512": round(float((m5 >= 128).mean()), 5), "ai_area_native": round(float((m >= 128).mean()), 5)})
            idx3.append(r); idx3.append({**r, "condition": "jpeg60"})
    for j in range(12):
        g = f"oi_v1syn{j:03d}"; src = tex(512, 512, rng, False)
        for cell, var in (("v1_A", "A"), ("v1_P", "P_sd2_sp"), ("v1_P", "P_sdxl_sp"), ("v1_P", "P_sd2_fr")):   # real V1 layout: several P per source
            im = src.copy(); r = {"cell": cell, "group": g, "condition": "clean", "v1_split": "train" if j % 4 else "dev", "mask_file": None}
            if cell == "v1_P":
                m = np.zeros((512, 512), np.uint8); m[100:260, 150:330] = 255
                if var.endswith("_fr"):
                    im = tex(512, 512, rng, True); im[m == 0] = (src[m == 0] * 0.97).astype(np.uint8)
                else:
                    im[m > 0] = tex(512, 512, rng, True)[m > 0]
                put(v1, f"sources/{g}/mask.png", png(m)); r["mask_file"] = f"sources/{g}/mask.png"
            b = png(im); r["file"] = f"images/{r['v1_split']}/{g}/{var}.png"; r["sha256"] = put(v1, r["file"], b); idx1.append(r)
    idx1.append({"cell": "v1_P", "group": "oi_hidden", "condition": "clean", "v1_split": "heldout", "file": "images/heldout/x/P.png", "sha256": "0"})
    for p, rows in ((os.path.join(drv, "AAWF_indicator_v3", "day3", "features", "v3_dev", "index.jsonl"), idx3),
                    (os.path.join(drv, "AAWF_indicator_v2", "features", "v1_250src", "index.jsonl"), idx1)):
        os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "w").write("\n".join(json.dumps(r) for r in rows) + "\n")
    return drv


def main():
    t0 = time.time(); root = os.path.join(tempfile.gettempdir(), "aawf_d4_test")
    if os.path.exists(root):
        subprocess.call(["attrib", "-R", os.path.join(root, "*"), "/S", "/D"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        shutil.rmtree(root)
    os.makedirs(root); drv = build(root)
    shutil.copy(os.path.join(D.V3, "colab", "dist", "indicator_v3_package_d3cpu_r2.zip"), os.path.join(drv, "AAWF_indicator_v3"))
    r = subprocess.run([sys.executable, os.path.join(HERE, "colab_day4_census.py"), "--zip", "--drive", drv, "--pkg", os.path.join(root, "content_v3")],
                       capture_output=True, text=True)
    print(r.stdout[-600:], r.stderr[-1500:]); assert r.returncode == 0
    zp = os.path.join(drv, "AAWF_indicator_v3", "local_transfer", "aawf_day4_images.zip")
    cen = json.load(open(os.path.join(drv, "AAWF_indicator_v3", "local_transfer", "day4_census.json")))
    assert not any("heldout" in json.dumps(x) for x in cen["images"]), "held-out row entered the census"
    assert 0 < cen["v3_P_mask"]["images_with_any_outside"] < cen["v3_P_mask"]["images"]
    cfg = D.Cfg(local=os.path.join(root, "local"), threads=4, fake_backbone=True, approval_override=os.path.join(root, "approvals_test.json"))
    json.dump({"items": {}}, open(cfg.approval_override, "w"))
    D.import_zip(cfg, zp); D.import_zip(cfg, zp)                                   # idempotent
    rep = D.census_report(cfg); assert rep["centre_square"]["share_outside"] > 0 and rep["centre_square"]["edited_px_outside_square"] == 0
    b = D.bench(cfg, n=3); assert b["day4_total_hours"] >= 0 and set(b["seconds_per_image_at_median_side"]) == set(D.CANDS)
    try:
        D.extract(cfg); raise AssertionError("extract ran without approval")
    except PermissionError as e:
        print("PASS refused before approval:", e)
    json.dump({"items": {"day4_spec": {"status": "APPROVED", "sha256": D.spec_sha()}}}, open(cfg.approval_override, "w"))
    # D4-001: unique keys, ai_regenerated V1 P outside the set, an old-name file is migrated, an incomplete set refuses evaluation
    R = D.images(cfg); assert len({D.safe(r["key"]).lower() for r in R}) == len(R)
    assert D.excluded(cfg) and not any(r.get("edit_kind") == "ai_regenerated" for r in R); print("PASS unique keys;", len(D.excluded(cfg)), "ai_regenerated V1 P excluded")
    D.extract(cfg, max_images=2); st = D.status(cfg); assert min(st["verified_per_feature_set"].values()) == 2 and not st["complete"], st
    try:
        D.evaluate(cfg, "s224"); raise AssertionError("evaluate ran on an incomplete set")
    except RuntimeError as e:
        assert "no verified features" in str(e); print("PASS evaluation refused on incomplete features")
    D.extract(cfg); st = D.status(cfg); assert st["complete"] and st["percent_verified_work"] == 100, st
    v = [r for r in R if r["cell"] == "v1_P"][0]; newp = D.feat_path(cfg, "s224", v); oldp = os.path.join(os.path.dirname(newp), D.safe(v["key_census"]) + ".npz")
    os.replace(newp, oldp); assert not D.status(cfg)["complete"]
    mg = D.migrate_keys(cfg); assert mg["moved"] == 1 and D.status(cfg)["complete"]; print("PASS old-name feature file migrated unchanged")
    other = [r for r in R if r["cell"] == "v1_P" and r["group"] == v["group"] and r is not v][0]
    try:
        D.save_feat(cfg, "s224", {**other, "key": v["key"]}, {"X": np.zeros((1, 2), np.float16), "frac": np.zeros(1, np.float32)}); raise AssertionError("overwrite allowed")
    except RuntimeError as e:
        assert "DIFFERENT image" in str(e); print("PASS overwrite of another image's features refused")
    any_p = next(r for r in D.images(cfg) if r["cell"] == "P")
    with np.load(D.feat_path(cfg, "s224", any_p)) as z:                       # cells over the outside-square label are never positive
        assert z["frac"].max() > 0.5 and z["X"].shape[1] == 384 + 6
    for c in list(D.CANDS) + [D.COMP]:
        g = D.evaluate(cfg, c); print(c, round(g["image_auc_pooled"], 3), round(g["pixel_f1_mean"], 3))
        assert 0 <= g["image_auc_pooled"] <= 1 and g["n_g5_pos"] > 10
    t1 = time.time(); g2 = D.evaluate(cfg, 's224'); assert time.time() - t1 < 5 and 'image_auc_pooled' in g2; print('PASS evaluate resume keeps a complete G5')
    dv = D.deployed_v2_local(cfg); assert 0 <= dv['image_auc'] <= 1
    sel = D.select(cfg); fin = D.fit_final(cfg); D.heatmaps(cfg, n=4); D.report(cfg); zp2 = D.make_zip(cfg)
    assert os.path.exists(os.path.join(cfg.P["models"], "local_model.pkl")) and os.path.exists(zp2)
    os.remove(D.feat_path(cfg, "b448", any_p)); rr = D.extract(cfg); assert rr["computed"] == 1, rr
    print(f"PASS selected {sel['chosen']}, G5 met {sel['G5']['met']}; final C {fin['C']} t {fin['pixel_threshold']}; resume recomputed 1 image; "
          f"ALL PASSED ({time.time() - t0:.0f} s)")
    return True


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
