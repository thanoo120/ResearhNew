"""Local AI-edit detector AND conventional-manipulation detector (task='conventional', §5.3: N/Ng edit masks vs A/H on the same
hires-grid features): training, dev evaluation and candidate selection (PROTOCOL_V2.md §4, §5.2-5.3). Development data only.

Input: run_extract feature folders that hold local_<backbone>@<res>.npy (225 boxes x d per local row) + local_rows.npy + index.jsonl,
and the image folders (`bases`, same order) so the masks (mask_file) can be read.
Labels per box (64 px box, stride 32 px on the 512 px canvas): AI-generated pixel fraction of the box >= 0.5 -> 1, == 0 -> 0, otherwise
ignored (boundary boxes). Images: AI-edited (P/M with a mask), not AI (A/N/H/Ng: every box 0). Full-AI images (F/G) and V are not used
to train the local detector (it localises *partial* edits; full-AI detection is the global head's task).
Head: StandardScaler + L2 logistic regression on boxes (C chosen by grouped CV), negatives subsampled to at most 3x the positives
per fold. Grouped 5-fold CV by source group gives out-of-fold box probabilities for every local row.
Image score: mean of the top-3 box probabilities. Localisation: box probabilities -> per-pixel max over covering boxes -> threshold.
Dev metrics: AUC (edited vs not AI, per domain, mean of domains), mean pixel F1 on edited images with region >= 5 % at the threshold
that maximises the dev mean F1 (that threshold is frozen with the model), and the small-region (1-5 %) F1 descriptively.
Selection rule (fixed): highest mean of [domain-mean AUC, pixel F1]; candidates within 0.01 -> the cheaper (lower resolution, then
smaller backbone); a candidate is rejected if its measured median laptop-CPU time exceeds 10 s/image (PROTOCOL S10).
Run: python local_det/train.py --features F1 [F2 ...] --bases B1 [B2 ...] --out OUT"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT)
from global_head.select import grouped_folds, auc, CS  # noqa: E402
from local_det.hires_grid import boxes, PATCH  # noqa: E402

TASKS = {   # task -> (positive cells with an edit mask, negative cells)
    "ai_edit": (("P", "M", "v1_P"), ("A", "N", "H", "Ng", "v1_A", "v1_N")),          # local AI-edit detector (PROTOCOL §5.2)
    "conventional": (("N", "Ng", "v1_N"), ("A", "H", "v1_A")),                       # conventional-manipulation detector (§5.3)
}
EDITED, NOT_AI = TASKS["ai_edit"]
COST = {"dino_s": 1, "dino_b": 2}


def _cell(r):
    c = str(r.get("cell", ""))
    return c.split("_")[0] if not c.startswith("v1_") else c


def box_labels(mask01):
    """mask01: (512, 512) float in [0, 1] of AI-generated pixels -> (225,) labels 1 / 0 / -1 (ignored)."""
    ys, xs = boxes(); out = np.empty(len(ys) * len(xs), np.int8); i = 0
    for y in ys:
        for x in xs:
            f = float(mask01[y:y + PATCH, x:x + PATCH].mean()); out[i] = 1 if f >= 0.5 else (0 if f == 0 else -1); i += 1
    return out


def box_to_pixels(p):
    ys, xs = boxes(); m = np.zeros((512, 512), np.float32); i = 0
    for y in ys:
        for x in xs:
            np.maximum(m[y:y + PATCH, x:x + PATCH], p[i], out=m[y:y + PATCH, x:x + PATCH]); i += 1
    return m


def load(folders, bases, key, task="ai_edit"):
    """Rows usable for the local detector from every folder holding `key` (e.g. 'local_dino_s@896')."""
    from PIL import Image
    EDITED, NOT_AI = TASKS[task]
    X, Y, meta = [], [], []
    for f, base in zip(folders, bases):
        p = os.path.join(f, key + ".npy")
        if not os.path.exists(p):
            continue
        idx = [json.loads(l) for l in open(os.path.join(f, "index.jsonl"), encoding="utf-8")]
        from eval.families import assert_no_unseen
        assert_no_unseen(idx, f"local detector rows of {f}")
        L = np.load(p, mmap_mode="r"); rows = np.load(os.path.join(f, "local_rows.npy"))
        for j, ri in enumerate(rows):
            r = idx[int(ri)]; c = _cell(r)
            if c in EDITED and r.get("mask_file"):
                m = np.asarray(Image.open(os.path.join(base, r["mask_file"])).convert("L"), np.float32) / 255.0
                if m.shape != (512, 512):
                    continue
                lab = box_labels(m); area = float((m >= 0.5).mean())
            elif c in NOT_AI:
                lab = np.zeros(225, np.int8); area = 0.0; m = None
            else:
                continue
            X.append(np.asarray(L[j], np.float32)); Y.append(lab)
            meta.append({"group": str(r["group"]), "domain": r.get("domain", "photo"), "edited": int(c in EDITED), "area": area,
                         "condition": r["condition"], "mask_path": os.path.join(base, r["mask_file"]) if r.get("mask_file") and c in EDITED else None})
    return (np.stack(X) if X else np.zeros((0, 225, 1), np.float32)), (np.stack(Y) if Y else np.zeros((0, 225), np.int8)), meta


def _fit(Xb, yb, C, seed=0):
    from global_head.select import _lr
    pos = np.where(yb == 1)[0]; neg = np.where(yb == 0)[0]
    rng = np.random.default_rng(seed)
    if len(neg) > 3 * max(1, len(pos)):
        neg = rng.choice(neg, 3 * max(1, len(pos)), replace=False)
    sel = np.r_[pos, neg]
    return _lr(C).fit(Xb[sel], yb[sel])


def oof_boxes(X, Y, meta, C, k=5):
    g = np.array([m["group"] for m in meta]); f = grouped_folds(g, k); P = np.full(Y.shape, np.nan, np.float32); d = X.shape[-1]
    for i in range(k):
        tr, te = f != i, f == i
        if not te.any() or not tr.any():
            continue
        Xb = X[tr].reshape(-1, d); yb = Y[tr].reshape(-1)
        if len(np.unique(yb[yb >= 0])) < 2:
            continue
        model = _fit(Xb[yb >= 0], yb[yb >= 0], C)
        P[te] = model.predict_proba(X[te].reshape(-1, d))[:, 1].reshape(-1, 225)
    return P


def image_scores(P, k=3):
    return np.sort(np.nan_to_num(P, nan=0.0), 1)[:, -k:].mean(1)


def pixel_f1(P, meta, thr, min_area=0.05, max_area=1.0):
    from PIL import Image
    f1 = []
    for p, m in zip(P, meta):
        if not m["edited"] or not (min_area <= m["area"] < max_area) or m["mask_path"] is None or m["condition"] != "clean":
            continue
        gt = np.asarray(Image.open(m["mask_path"]).convert("L")) >= 128; pr = box_to_pixels(np.nan_to_num(p)) >= thr
        tp = float((gt & pr).sum()); f1.append(2 * tp / max(1.0, gt.sum() + pr.sum()))
    return float(np.mean(f1)) if f1 else float("nan"), len(f1)


def evaluate(X, Y, meta):
    cv = {}
    for C in CS:
        P = oof_boxes(X, Y, meta, C); s = image_scores(P); y = np.array([m["edited"] for m in meta])
        cv[C] = (auc(y, s), P)
    C = max(cv, key=lambda c: (np.nan_to_num(cv[c][0]), -c)); P = cv[C][1]; s = image_scores(P)
    y = np.array([m["edited"] for m in meta]); dom = np.array([m["domain"] for m in meta])
    aucs = {d: auc(y[dom == d], s[dom == d]) for d in sorted(set(dom)) if len(set(y[dom == d])) == 2}
    thr_grid = np.linspace(0.05, 0.8, 16); f1s = {float(t): pixel_f1(P, meta, t)[0] for t in thr_grid}
    thr = max(f1s, key=lambda t: np.nan_to_num(f1s[t])); f1, n_f1 = pixel_f1(P, meta, thr); f1s_small, n_small = pixel_f1(P, meta, thr, 0.01, 0.05)
    auc_mean = float(np.nanmean(list(aucs.values()))) if aucs else float("nan")
    return {"C": C, "auc_per_domain": aucs, "auc_mean": auc_mean, "pixel_f1_region>=5%": f1, "n_f1": n_f1, "pixel_threshold": thr,
            "pixel_f1_small_1-5%_descriptive": f1s_small, "n_small": n_small, "score": float(np.nanmean([auc_mean, f1])),
            "n_rows": len(meta), "n_edited_rows": int(y.sum())}, P


def select(folders, bases, out, cpu_seconds=None, log=print, task="ai_edit"):
    """cpu_seconds: {'dino_s@896': 3.0, ...} measured laptop-CPU s/image (tests_v2 / smoke). Candidates over 10 s are rejected."""
    keys = sorted({os.path.basename(p)[:-4] for f in folders for p in glob.glob(os.path.join(f, "local_*@*.npy"))})
    rep = {"task": task, "folders": folders, "candidates": {}, "cpu_seconds": cpu_seconds or {}}
    for key in keys:
        X, Y, meta = load(folders, bases, key, task)
        if not len(meta):
            continue
        res, P = evaluate(X, Y, meta); bb, r = key[len("local_"):].split("@"); res["cost"] = (int(r), COST.get(bb, 3))
        cs = (cpu_seconds or {}).get(f"{bb}@{r}"); res["cpu_s_per_image"] = cs; res["rejected_runtime"] = bool(cs is not None and cs > 10)
        rep["candidates"][key] = res; log(f"[local] {key}: AUC {res['auc_mean']:.3f} F1 {res['pixel_f1_region>=5%']:.3f} score {res['score']:.3f}")
    ok = {k: v for k, v in rep["candidates"].items() if not v["rejected_runtime"] and not np.isnan(v["score"])}
    if not ok:
        raise ValueError("no eligible local candidate")
    top = max(v["score"] for v in ok.values()); tied = [k for k, v in ok.items() if v["score"] >= top - 0.01]
    rep.update({"best_score": top, "tied_within_0.01": tied, "chosen": min(tied, key=lambda k: ok[k]["cost"]),
                "rule": "max mean(domain-mean AUC, pixel F1 at region >= 5%); ties within 0.01 -> lower resolution, then smaller backbone; >10 s CPU rejected"})
    os.makedirs(out, exist_ok=True); json.dump(rep, open(os.path.join(out, f"{task}_selection.json"), "w"), indent=1, default=str)
    log(f"[local] chosen {rep['chosen']} (tied {tied})")
    return rep


def fit_final(folders, bases, key, out, C, pixel_threshold, task="ai_edit", k=5):
    """Fold models (grouped folds by the same group hash as every other detector) + one full model, pickled. The scoring pass uses the
    fold model of an image's held-out fold, so every dev score fed to the fusion is out-of-fold; the full model is the deployed one."""
    import pickle
    X, Y, meta = load(folders, bases, key, task); d = X.shape[-1]
    g = np.array([m["group"] for m in meta]); f = grouped_folds(g, k); models = {}
    for i in list(range(k)) + ["full"]:
        tr = (f != i) if i != "full" else np.ones(len(meta), bool)
        Xb = X[tr].reshape(-1, d); yb = Y[tr].reshape(-1); models[i] = _fit(Xb[yb >= 0], yb[yb >= 0], C)
    bb, res = key[len("local_"):].split("@")
    obj = {"task": task, "key": key, "backbone": bb, "res": int(res), "C": C, "pixel_threshold": pixel_threshold, "k": k, "models": models,
           "topk": 3, "n_rows": len(meta)}
    os.makedirs(out, exist_ok=True); pickle.dump(obj, open(os.path.join(out, f"{task}_model.pkl"), "wb"))
    return obj


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--features", nargs="+", required=True); ap.add_argument("--bases", nargs="+", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--task", default="ai_edit", choices=sorted(TASKS)); a = ap.parse_args()
    select(a.features, a.bases, a.out, task=a.task)
