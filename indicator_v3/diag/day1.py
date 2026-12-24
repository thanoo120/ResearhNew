"""V3 Day 1: read-only inventory of the reusable V2 development assets and CPU diagnosis of the V2 photo failure (PROTOCOL_V3_DEV.md §4).

Reads ONLY V2 training/development data (feature folders, the selection out-of-fold scores, development model reports). Every path
passes v3guard.check, so the V2 sealed test, eval_v2 (per-image sealed scores) and restricted folders are refused. Nothing in the V2
folder is written. All outputs go to OUT (one JSON per stage + DAY1_SUMMARY.md). Each stage writes <stage>.json last; a finished
stage is skipped on a re-run (resume after a Colab disconnect), unless --redo <stage>.

Stages
  inventory     : every folder under V2BASE except refused ones: files, sizes, npy shapes/dtypes, row counts vs index.jsonl,
                  finite check (sampled rows), completion records, optional sha256 of each npy (resumable per file).
  codecs        : Pillow version and WebP / AVIF / HEIF support in this runtime (needed for the approved V3 augmentation).
  composition   : images / rows by domain, cell, source family (CF, OF, V1, graphic), generator family, real source, condition.
  threshold     : the V2 operating-point rule re-applied to the selection out-of-fold global score (global_oof.npy, verified against
                  the V2 model freeze hash): per-condition 97.5th percentiles of each photo negative cell, the resulting thresholds
                  (V2 rule on the fusion set / on the whole photo pool / clean-only), and TPR per positive cell and condition at each.
  transfer      : clean photo rows, CLIP L/14 multicrop [mean,max]: train on one source family, test on another (AUC, oracle TPR at
                  5 % FPR of the test negatives, and TPR/FPR at the threshold transferred from the training source).
  regularisation: grouped 5-fold AUC and TPR at 5 % FPR over a wider C grid; LOGO-by-family TPR at 5 % FPR (clean photo rows).
  shortcut      : forensic16 real/fake AUC per source family; real-source identity probe among photo reals (CLIP features).

Run (Colab CPU runtime is enough):
  python diag/day1.py --v2base /content/drive/MyDrive/AAWF_indicator_v2 --out /content/drive/MyDrive/AAWF_indicator_v3/day1 [--hash]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT)
import v3guard  # noqa: E402

FEATURE_FOLDERS = ["features/traindev_v1", "features/v1_250src"]          # order = order of global_oof.npy (V2 selection)
GLOBAL_OOF = "selection/global_v1/global_oof.npy"
GLOBAL_OOF_SHA = "25d2235f6b336e305100181f8877c2df0b25845bd131ae76915e3569fdfd6975"   # V2 model freeze, files.global_oof
GLOBAL_KEY = "clip_l14__multicrop__emb"; SINGLE_KEY = "clip_l14__single__emb"
STAGES = ["inventory", "codecs", "composition", "threshold", "transfer", "regularisation", "shortcut"]
FPR_TARGET = 0.05


# ----------------------------------------------------------------------------------------------------------------- helpers
def jdump(obj, path):
    tmp = path + ".partial"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(tmp, path)


def sha_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(v3guard.check(p), "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def src_of(r):
    c = str(r.get("cell", ""))
    return "CF" if c.startswith("cf_") else "OF" if c.startswith("of_") else "V1" if c.startswith("v1_") else "graphic"


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    y, s = np.asarray(y), np.asarray(s, float); m = ~np.isnan(s)
    return float(roc_auc_score(y[m], s[m])) if len(np.unique(y[m])) == 2 else None


def rate(x):
    x = np.asarray(x, bool)
    return {"k": int(x.sum()), "n": int(x.size), "rate": float(x.mean()) if x.size else None}


def lr(C):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))


class Data:
    """Lazy access to the V2 development feature folders (guarded, memory-mapped)."""

    def __init__(self, v2base):
        self.base = v2base
        self.folders = [v3guard.check(os.path.join(v2base, f)) for f in FEATURE_FOLDERS]
        self._idx = None

    @property
    def idx(self):
        if self._idx is None:
            self._idx = []
            for f in self.folders:
                self._idx += [json.loads(l) for l in open(v3guard.check(os.path.join(f, "index.jsonl")), encoding="utf-8")]
        return self._idx

    def arr(self, key, rows=None):
        parts = [np.load(v3guard.check(os.path.join(f, key + ".npy")), mmap_mode="r") for f in self.folders]
        if rows is None:
            return np.concatenate([np.asarray(p) for p in parts])
        rows = np.asarray(rows); out, off = [], 0
        for p in parts:
            sel = rows[(rows >= off) & (rows < off + len(p))] - off
            out.append(np.asarray(p[sel])); off += len(p)
        return np.concatenate(out)

    def pooled(self, key, rows):
        a = self.arr(key, rows).astype(np.float32)
        return a[:, 0] if a.shape[1] == 1 else np.concatenate([a.mean(1), a.max(1)], 1)

    def meta(self):
        if getattr(self, "_meta", None) is None:
            self._meta = self._build_meta()
        return self._meta

    def _build_meta(self):
        from global_head.select import family
        I = self.idx
        return {"y": np.array([int(r["ai_involved"]) for r in I]), "dom": np.array([r.get("domain", "photo") for r in I]),
                "cell": np.array([str(r.get("cell")) for r in I]), "cond": np.array([r["condition"] for r in I]),
                "src": np.array([src_of(r) for r in I]), "group": np.array([str(r["group"]) for r in I]),
                "gen": np.array([family(str(r.get("generator") or "")) if r["ai_involved"] else "" for r in I]),
                "real": np.array([str(r.get("real_source") or ("openimages" if src_of(r) == "V1" else "")) if not r["ai_involved"] else "" for r in I]),
                "sha": np.array([r["sha256"] for r in I])}


# ----------------------------------------------------------------------------------------------------------------- stages
def st_inventory(a, D, log):
    """Everything reusable under V2BASE (refused folders are never entered and are listed only by name)."""
    part_p = os.path.join(a.out, "inventory.partial_hashes.json")
    hashes = json.load(open(part_p)) if os.path.exists(part_p) else {}
    top = sorted(os.listdir(v3guard.check(a.v2base)))
    rep = {"v2base": a.v2base, "refused_top_level": [x for x in top if v3guard.reason(os.path.join(a.v2base, x))],
           "folders": {}, "feature_folders": {}, "total_bytes": 0}
    for root, dirs, files in v3guard.safe_walk(a.v2base):
        rel = os.path.relpath(root, a.v2base).replace("\\", "/")
        if "/shards/" in rel + "/" or rel.endswith("/shards"):
            dirs[:] = []
        nbytes = sum(os.path.getsize(os.path.join(root, f)) for f in files)
        rep["total_bytes"] += nbytes
        imgs = sum(f.lower().endswith((".png", ".jpg", ".jpeg", ".webp")) for f in files)
        rep["folders"][rel] = {"files": len(files), "images": imgs, "bytes": nbytes}
        if "index.jsonl" in files and any(f.endswith(".npy") for f in files):
            n_idx = sum(1 for _ in open(os.path.join(root, "index.jsonl"), encoding="utf-8"))
            nl = None
            if "local_rows.npy" in files:
                nl = len(np.load(os.path.join(root, "local_rows.npy"), mmap_mode="r"))
            arrays = {}
            for f in files:
                if not f.endswith(".npy"):
                    continue
                p = os.path.join(root, f); m = np.load(p, mmap_mode="r"); key = f"{rel}/{f}"
                expect = None if f == "local_rows.npy" else (nl if f.startswith("local_") else n_idx)
                take = np.unique(np.linspace(0, len(m) - 1, num=min(len(m), 64)).astype(int)) if len(m) else []
                finite = bool(np.isfinite(np.asarray(m[take], np.float32)).all()) if len(m) else None
                if a.hash and key not in hashes:
                    hashes[key] = sha_file(p); jdump(hashes, part_p)
                arrays[f] = {"shape": list(m.shape), "dtype": str(m.dtype), "bytes": os.path.getsize(p), "rows_ok": (expect is None or len(m) == expect),
                             "finite_sample": finite, "sha256": hashes.get(key)}
            rep["feature_folders"][rel] = {"index_rows": n_idx, "local_rows": nl, "arrays": arrays,
                                           "run_info": os.path.exists(os.path.join(root, "run_info.json")),
                                           "completion_records": sorted(f for f in files if f.startswith("completion")),
                                           "all_rows_ok": all(x["rows_ok"] for x in arrays.values()),
                                           "all_finite": all(x["finite_sample"] in (True, None) for x in arrays.values())}
            log(f"[inventory] {rel}: {n_idx} rows, {len(arrays)} arrays, rows_ok {rep['feature_folders'][rel]['all_rows_ok']}")
    go = os.path.join(a.v2base, GLOBAL_OOF)
    rep["global_oof"] = {"exists": os.path.exists(go)}
    if os.path.exists(go):
        rep["global_oof"].update({"sha256": sha_file(go), "matches_v2_model_freeze": sha_file(go) == GLOBAL_OOF_SHA,
                                  "rows": int(len(np.load(go, mmap_mode="r"))), "index_rows_of_selection_folders": len(D.idx)})
    rep["reusable_for_v3_global"] = all(rep["feature_folders"].get(f, {}).get("all_rows_ok") for f in FEATURE_FOLDERS)
    return rep


def st_codecs(a, D, log):
    import io
    import PIL
    from PIL import Image, features
    out = {"pillow": PIL.__version__}
    rgb = (np.random.default_rng(0).integers(0, 255, (64, 64, 3))).astype(np.uint8)
    for fmt in ("WEBP", "AVIF", "HEIF"):
        try:
            b = io.BytesIO(); Image.fromarray(rgb).save(b, fmt, quality=60); b.seek(0)
            ok = np.asarray(Image.open(b).convert("RGB")).shape == rgb.shape
            out[fmt.lower()] = {"roundtrip": ok}
        except Exception as e:  # noqa: BLE001
            out[fmt.lower()] = {"roundtrip": False, "error": f"{type(e).__name__}: {e}"[:200]}
    out["pil_features"] = {k: _safe_check(features, k) for k in ("webp", "avif")}
    return out


def _safe_check(features, k):
    try:
        return features.check(k)
    except Exception:  # noqa: BLE001
        return None


def st_composition(a, D, log):
    M = D.meta(); img = {}
    for i, r in enumerate(D.idx):
        img.setdefault(r["sha256"], i)
    first = np.array(sorted(img.values()))
    cnt = lambda keys: {"|".join(map(str, k)): int(v) for k, v in zip(*np.unique(np.stack(keys, 1), axis=0, return_counts=True))}
    return {"rows": len(D.idx), "images": len(first),
            "images_by_domain_src_cell": cnt([M["dom"][first], M["src"][first], M["cell"][first]]),
            "photo_positive_images_by_src_generator_family": cnt([M["src"][first][(M["dom"][first] == "photo") & (M["y"][first] == 1)],
                                                                  M["gen"][first][(M["dom"][first] == "photo") & (M["y"][first] == 1)]]),
            "photo_negative_images_by_src_real_source": cnt([M["src"][first][(M["dom"][first] == "photo") & (M["y"][first] == 0)],
                                                             M["real"][first][(M["dom"][first] == "photo") & (M["y"][first] == 0)]]),
            "rows_by_condition": cnt([M["cond"]])}


def st_threshold(a, D, log):
    from processing.conditions import K_TRAIN, K_UNK
    go = v3guard.check(os.path.join(a.v2base, GLOBAL_OOF)); s = np.load(go).astype(np.float64)
    if len(s) != len(D.idx):
        raise RuntimeError(f"global_oof rows {len(s)} != selection index rows {len(D.idx)}: alignment unknown, stage stopped")
    if sha_file(go) != GLOBAL_OOF_SHA:
        raise RuntimeError("global_oof.npy differs from the V2 model freeze hash: stage stopped")
    M = D.meta(); ph = M["dom"] == "photo"; tm = np.isin(M["cond"], K_TRAIN); clean = M["cond"] == "clean"
    neg_cells = sorted(set(M["cell"][ph & (M["y"] == 0)])); pos_cells = sorted(set(M["cell"][ph & (M["y"] == 1)]))
    fusion_set = ph & (M["src"] == "V1")                       # V2 photo fusion/threshold set = the V1 local-detector cells
    rep = {"score": "V2 selection out-of-fold probability of the chosen global head (clip_l14 multicrop); rank-equivalent to the deployed photo single_global",
           "neg_cells": neg_cells, "pos_cells": pos_cells,
           "fusion_set_positive_images": {c: int(len(set(M["sha"][fusion_set & (M["cell"] == c)]))) for c in pos_cells},
           "neg_p975_by_cell_condition": {}, "thresholds": {}, "tpr": {}, "fpr": {}, "auc_vs_photo_negatives": {}}
    for c in neg_cells:
        rep["neg_p975_by_cell_condition"][c] = {k: float(np.percentile(s[ph & (M["cell"] == c) & (M["cond"] == k)], 97.5))
                                                for k in list(K_TRAIN) + list(K_UNK) if (ph & (M["cell"] == c) & (M["cond"] == k)).any()}
    rules = {"v2_rule_fusion_set": (fusion_set & tm, [c for c in neg_cells if c.startswith("v1_")]),
             "v2_rule_whole_photo_pool": (ph & tm, neg_cells),
             "clean_only_whole_photo_pool": (ph & clean, neg_cells)}
    for name, (mask, negs) in rules.items():
        t = max(float(np.percentile(s[mask & (M["cell"] == c)], 97.5)) for c in negs if (mask & (M["cell"] == c)).any())
        rep["thresholds"][name] = t
        rep["tpr"][name] = {c: {k: rate(s[ph & (M["cell"] == c) & (M["cond"] == k)] > t)["rate"] for k in ["clean"] + list(K_TRAIN[1:]) + list(K_UNK)}
                            for c in pos_cells}
        rep["fpr"][name] = {c: {k: rate(s[ph & (M["cell"] == c) & (M["cond"] == k)] > t)["rate"] for k in ["clean"] + list(K_TRAIN[1:]) + list(K_UNK)}
                            for c in neg_cells}
        if name == "v2_rule_fusion_set":
            pos = fusion_set & tm & (M["y"] == 1)
            rep["fusion_set_pooled_tpr_k_train"] = rate(s[pos] > t)
            rep["fusion_set_pooled_tpr_k_train_by_cell"] = {c: rate(s[pos & (M["cell"] == c)] > t) for c in pos_cells if (pos & (M["cell"] == c)).any()}
    negm = ph & (M["y"] == 0)
    for c in pos_cells:
        rep["auc_vs_photo_negatives"][c] = {k: auc(np.r_[np.ones(((M["cell"] == c) & (M["cond"] == k)).sum()), np.zeros((negm & (M["cond"] == k)).sum())],
                                                   np.r_[s[(M["cell"] == c) & (M["cond"] == k)], s[negm & (M["cond"] == k)]]) for k in ("clean", "jpeg60", "resize0.5", "noise4", "resize1.5")}
    return rep


def _clean_photo(D):
    M = D.meta(); m = (M["dom"] == "photo") & (M["cond"] == "clean"); rows = np.where(m)[0]
    return rows, {k: v[rows] for k, v in M.items()}


def _thr_tpr(s_tr_neg, s_te_pos, s_te_neg, q=100 * (1 - FPR_TARGET)):
    t = float(np.percentile(s_tr_neg, q))
    return {"threshold": t, "tpr": float((s_te_pos > t).mean()) if len(s_te_pos) else None, "fpr": float((s_te_neg > t).mean()) if len(s_te_neg) else None}


def _oracle_tpr(s_pos, s_neg):
    if not len(s_pos) or not len(s_neg):
        return None
    t = float(np.percentile(s_neg, 100 * (1 - FPR_TARGET))); return float((s_pos > t).mean())


def st_transfer(a, D, log):
    from global_head.select import grouped_folds
    rows, M = _clean_photo(D); X = D.pooled(GLOBAL_KEY, rows)
    sets = {"CF": M["src"] == "CF", "OF": M["src"] == "OF", "V1_A_vs_F": (M["src"] == "V1") & np.isin(M["cell"], ["v1_A", "v1_F"]),
            "V1_A_vs_P": (M["src"] == "V1") & np.isin(M["cell"], ["v1_A", "v1_P"]), "CF+OF": np.isin(M["src"], ["CF", "OF"])}
    rep = {"features": GLOBAL_KEY + " [mean,max] over views, clean rows", "C": 0.01, "fpr_target": FPR_TARGET,
           "n": {k: {"pos": int((v & (M["y"] == 1)).sum()), "neg": int((v & (M["y"] == 0)).sum())} for k, v in sets.items()}, "pairs": {}}
    f = grouped_folds(M["group"])
    for tr_name in ("CF", "OF", "CF+OF"):
        trm = sets[tr_name]
        if len(np.unique(M["y"][trm])) < 2 or (trm & (M["y"] == 1)).sum() < 10:
            continue
        oof = np.full(len(rows), np.nan)                      # within-source grouped OOF -> transferable threshold
        for i in range(5):
            tr, te = trm & (f != i), trm & (f == i)
            if te.any() and len(np.unique(M["y"][tr])) == 2:
                oof[te] = lr(0.01).fit(X[tr], M["y"][tr]).decision_function(X[te])
        t_src = float(np.nanpercentile(oof[trm & (M["y"] == 0)], 100 * (1 - FPR_TARGET)))
        model = lr(0.01).fit(X[trm], M["y"][trm])
        for te_name, tem in sets.items():
            if te_name == tr_name:
                y, sc = M["y"][trm], oof[trm]
            else:
                tem = tem & ~(np.isin(M["group"], M["group"][trm]))      # no shared source group across train/test
                y, sc = M["y"][tem], model.decision_function(X[tem]) if tem.any() else np.array([])
            if len(np.unique(y)) < 2:
                continue
            rep["pairs"][f"{tr_name}->{te_name}"] = {"auc": auc(y, sc), "oracle_tpr_at_5pct_fpr": _oracle_tpr(sc[y == 1], sc[y == 0]),
                                                      "transferred_threshold": {"tpr": float((sc[y == 1] > t_src).mean()), "fpr": float((sc[y == 0] > t_src).mean())},
                                                      "n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum()), "within_source_oof": te_name == tr_name}
            log(f"[transfer] {tr_name}->{te_name}: {rep['pairs'][f'{tr_name}->{te_name}']}")
    return rep


def st_regularisation(a, D, log):
    from global_head.select import grouped_folds
    rows, M = _clean_photo(D); f = grouped_folds(M["group"]); y = M["y"]
    rep = {"C_grid": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 1e-1], "features": {}, "logo": {}}
    for key in (GLOBAL_KEY, SINGLE_KEY):
        X = D.pooled(key, rows); res = {}
        for C in rep["C_grid"]:
            oof = np.full(len(y), np.nan); tp = []; fp = []
            for i in range(5):
                tr, te = f != i, f == i
                if not te.any() or len(np.unique(y[tr])) < 2:
                    continue
                m = lr(C).fit(X[tr], y[tr]); oof[te] = m.decision_function(X[te])
                r = _thr_tpr(m.decision_function(X[tr & (y == 0)]), oof[te & (y == 1)], oof[te & (y == 0)]); tp.append(r["tpr"]); fp.append(r["fpr"])
            res[str(C)] = {"auc": auc(y, oof), "tpr_at_train_5pct_fpr_mean": float(np.mean(tp)), "test_fpr_mean": float(np.mean(fp)),
                           "oracle_tpr_at_5pct_fpr": _oracle_tpr(oof[y == 1], oof[y == 0])}
            log(f"[regularisation] {key} C={C}: {res[str(C)]}")
        rep["features"][key] = res
    best_C = max(rep["features"][GLOBAL_KEY], key=lambda c: rep["features"][GLOBAL_KEY][c]["auc"] or 0); rep["logo_C"] = float(best_C)
    X = D.pooled(GLOBAL_KEY, rows)
    for g in sorted(set(M["gen"][y == 1])):
        pos = (M["gen"] == g) & (y == 1)
        if len(set(M["sha"][pos])) < 10:
            continue
        sp, sn, tn = [], [], []
        for i in range(5):
            te = (f == i) & (pos | (y == 0)); tr = (f != i) & (M["gen"] != g)
            if not (te & pos).any() or len(np.unique(y[tr])) < 2:
                continue
            m = lr(float(best_C)).fit(X[tr], y[tr]); sp.append(m.decision_function(X[te & pos])); sn.append(m.decision_function(X[te & (y == 0)]))
            tn.append(m.decision_function(X[tr & (y == 0)]))
        if sp:
            sp, sn, tn = map(np.concatenate, (sp, sn, tn))
            rep["logo"][g] = {"n_pos": int(len(sp)), "src": sorted(set(M["src"][pos])), "auc": auc(np.r_[np.ones(len(sp)), np.zeros(len(sn))], np.r_[sp, sn]),
                              "tpr_at_train_5pct_fpr": float((sp > np.percentile(tn, 95)).mean()), "oracle_tpr_at_5pct_fpr": _oracle_tpr(sp, sn)}
    return rep


def st_shortcut(a, D, log):
    from global_head.select import grouped_folds
    rows, M = _clean_photo(D); f = grouped_folds(M["group"]); rep = {"forensic16_real_vs_fake_auc_by_src": {}, "real_source_probe": None}
    Fo = D.arr("forensic16", rows).astype(np.float32)
    for s in ("CF", "OF", "V1"):
        m = M["src"] == s
        if len(np.unique(M["y"][m])) < 2:
            continue
        oof = np.full(len(rows), np.nan)
        for i in range(5):
            tr, te = m & (f != i), m & (f == i)
            if te.any() and len(np.unique(M["y"][tr])) == 2:
                oof[te] = lr(1.0).fit(Fo[tr], M["y"][tr]).decision_function(Fo[te])
        rep["forensic16_real_vs_fake_auc_by_src"][s] = auc(M["y"][m], oof[m])
    neg = M["y"] == 0; labs = M["real"][neg]; keep = np.isin(labs, [k for k, v in zip(*np.unique(labs, return_counts=True)) if v >= 20])
    if keep.sum() and len(np.unique(labs[keep])) >= 2:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        X = D.pooled(GLOBAL_KEY, rows[neg][keep]); yl = labs[keep]; ff = f[neg][keep]; pred = np.empty(len(yl), dtype=object)
        for i in range(5):
            tr, te = ff != i, ff == i
            if te.any() and len(np.unique(yl[tr])) >= 2:
                pred[te] = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000)).fit(X[tr], yl[tr]).predict(X[te])
        ok = pred != None  # noqa: E711
        rep["real_source_probe"] = {"classes": {k: int(v) for k, v in zip(*np.unique(yl, return_counts=True))},
                                    "grouped_cv_accuracy": float((pred[ok] == yl[ok]).mean()) if ok.any() else None,
                                    "majority_baseline": float(np.max(np.unique(yl, return_counts=True)[1]) / len(yl)),
                                    "meaning": "high accuracy = real photos of different sources are trivially separable by content (shortcut risk if sources are unevenly paired with fakes)"}
    return rep


# ----------------------------------------------------------------------------------------------------------------- summary
def summary(out):
    L = ["# V3 Day 1 diagnosis summary (development data only; generated)", ""]
    g = lambda n: json.load(open(os.path.join(out, n + ".json"))) if os.path.exists(os.path.join(out, n + ".json")) else None
    inv, co, th, tr, rg, sc, cd = (g(n) for n in STAGES[0:1] + ["composition", "threshold", "transfer", "regularisation", "shortcut", "codecs"])
    if inv:
        L += [f"* Inventory: {len(inv['feature_folders'])} feature folders; reusable for the V3 global head: **{inv['reusable_for_v3_global']}**; "
              f"global_oof matches the V2 freeze: {inv['global_oof'].get('matches_v2_model_freeze')}; total {inv['total_bytes'] / 2**30:.1f} GiB; "
              f"refused (not entered): {inv['refused_top_level']}"]
    if cd:
        L += [f"* Codecs: Pillow {cd['pillow']}; WebP {cd['webp']['roundtrip']}; AVIF {cd['avif']['roundtrip']}; HEIF {cd['heif']['roundtrip']}"]
    if co:
        L += [f"* Composition: {co['images']} images / {co['rows']} rows", "  * photo positives by source|family: " + json.dumps(co["photo_positive_images_by_src_generator_family"])[:1500],
              "  * photo negatives by source|real source: " + json.dumps(co["photo_negative_images_by_src_real_source"])]
    if th:
        L += [f"* Fusion-set positive images: {th['fusion_set_positive_images']}", f"* Thresholds: {json.dumps(th['thresholds'])}",
              f"* Fusion-set pooled TPR (K_TRAIN) at the V2 rule: {th.get('fusion_set_pooled_tpr_k_train')} by cell {th.get('fusion_set_pooled_tpr_k_train_by_cell')}"]
        for rule, d in th["tpr"].items():
            L += [f"  * clean TPR at `{rule}`: " + ", ".join(f"{c} {v['clean']:.3f}" for c, v in d.items() if v.get("clean") is not None)]
    if tr:
        L += ["* Source transfer (clean): " + "; ".join(f"{k}: AUC {v['auc']:.3f}, oracle TPR {v['oracle_tpr_at_5pct_fpr']:.3f}, transferred TPR {v['transferred_threshold']['tpr']:.3f} / FPR {v['transferred_threshold']['fpr']:.3f}"
                                                 for k, v in tr["pairs"].items() if v["auc"] is not None)]
    if rg:
        for k, d in rg["features"].items():
            L += [f"* C grid {k}: " + ", ".join(f"C={c}: AUC {v['auc']:.3f} TPR {v['tpr_at_train_5pct_fpr_mean']:.3f}" for c, v in d.items())]
        L += ["* LOGO weakest families (TPR at 5 % FPR): " + ", ".join(f"{g} {v['tpr_at_train_5pct_fpr']:.2f} (AUC {v['auc']:.2f}, n {v['n_pos']})"
                                                             for g, v in sorted(rg["logo"].items(), key=lambda kv: kv[1]["tpr_at_train_5pct_fpr"])[:10])]
    if sc:
        L += [f"* forensic16 AUC by source: {sc['forensic16_real_vs_fake_auc_by_src']}", f"* Real-source probe: {sc['real_source_probe']}"]
    open(os.path.join(out, "DAY1_SUMMARY.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--v2base", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--hash", action="store_true", help="sha256 every feature array (slow on Drive; resumable)")
    ap.add_argument("--stages", default=",".join(STAGES)); ap.add_argument("--redo", default="")
    a = ap.parse_args(argv)
    v3guard.check(a.v2base); os.makedirs(a.out, exist_ok=True)
    if os.path.abspath(a.out).startswith(os.path.abspath(a.v2base) + os.sep):
        raise SystemExit("refused: V3 outputs may not be written inside the V2 folder")
    D = Data(a.v2base); fns = {n: globals()["st_" + n] for n in STAGES}; redo = set(filter(None, a.redo.split(",")))
    for n in a.stages.split(","):
        p = os.path.join(a.out, n + ".json")
        if os.path.exists(p) and n not in redo:
            print(f"[day1] {n}: done earlier (skipped)"); continue
        t0 = time.time(); print(f"[day1] {n} ...", flush=True)
        try:
            rep = fns[n](a, D, lambda s: print(s, flush=True))
        except Exception as e:  # noqa: BLE001  (a failing stage is recorded and reported; the others still run)
            jdump({"stage": n, "error": f"{type(e).__name__}: {e}"}, os.path.join(a.out, n + ".FAILED.json")); print(f"[day1] {n} FAILED: {e}"); continue
        rep["_stage"] = {"name": n, "seconds": round(time.time() - t0, 1), "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        jdump(rep, p); fp = os.path.join(a.out, n + ".FAILED.json")
        if os.path.exists(fp):
            os.remove(fp)
        print(f"[day1] {n} done in {rep['_stage']['seconds']} s", flush=True)
    print(summary(a.out))


if __name__ == "__main__":
    main()
