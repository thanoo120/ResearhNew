"""Read-only verification of the frozen V2 photo operating point on its own scoring scale (owner request 2026-12-16).
Development evidence only: the frozen bundle (sha-verified), V2's development fusion report (models/fusion_report.json), the V2 selection
out-of-fold global scores (selection/global_v1/global_oof.npy, sha = V2 model freeze) and the V2 development feature index rows. Nothing
in V2 is written; no sealed file is read (v3guard).

Checks
  1. bundle t_detect == the development fusion report's photo t_detect (same frozen threshold);
  2. deployed scale: s = (p - mu_0) / sd_0 with the bundle's photo standardisation; p needed for s > t_detect; s at p = 1;
  3. on every V2 development photo K_TRAIN row, s computed from its out-of-fold global probability: count with s > t_detect (deployed scale);
  4. why the development report still shows a positive TPR: V2 fusion/fit.py chose t_detect on OUT-OF-FOLD fused scores, each fold
     standardised with that fold's training negatives (fusion/aawf._Std inside the fold loop), while the deployed SingleDetector is
     standardised once on all K_TRAIN negatives. The per-fold standardisation is re-computed here (approximate: V2's assembled fusion
     rows are the photo rows with local scores; fold map = V2 global_head.select.grouped_folds) and the TPR at t_detect on that scale reported."""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

import v3guard

GLOBAL_OOF_SHA = "25d2235f6b336e305100181f8877c2df0b25845bd131ae76915e3569fdfd6975"
FOLDERS = ["features/traindev_v1", "features/v1_250src"]          # order of global_oof.npy (V2 selection; checked on Day 1)


def run(v2base, out_json=None):
    from eval.v2_comparator import V2Photo
    from global_head.select import grouped_folds
    from processing.conditions import K_TRAIN
    v3guard.check(v2base)
    B = V2Photo(os.path.join(v2base, "models", "v2_bundle"))
    rep = {"bundle": B.info()}
    fr = json.load(open(v3guard.check(os.path.join(v2base, "models", "fusion_report.json")), encoding="utf-8"))["photo"]
    rep["fusion_report_photo"] = {k: fr.get(k) for k in ("deployed", "c_star", "t_detect", "t_not_detected", "dev_oof_tpr_k_train", "dev_oof_fpr_per_class_k_train")}
    rep["check1_same_threshold"] = abs(float(fr["t_detect"]) - B.t_detect) < 1e-12
    rep["check2_deployed_scale"] = {"p_needed": B.mu0 + B.sd0 * B.t_detect, "s_at_p_equal_1": (1 - B.mu0) / B.sd0, "t_detect": B.t_detect,
                                    "reachable": (1 - B.mu0) / B.sd0 > B.t_detect}
    gp = v3guard.check(os.path.join(v2base, "selection", "global_v1", "global_oof.npy"))
    if hashlib.sha256(open(gp, "rb").read()).hexdigest() != GLOBAL_OOF_SHA:
        raise ValueError("global_oof.npy differs from the V2 model freeze")
    p = np.load(gp).astype(np.float64); idx = []
    for f in FOLDERS:
        idx += [json.loads(l) for l in open(v3guard.check(os.path.join(v2base, f, "index.jsonl")), encoding="utf-8")]
    assert len(idx) == len(p), "global_oof rows != index rows"
    photo = np.array([r.get("domain", "photo") == "photo" for r in idx]); tm = np.isin([r["condition"] for r in idx], K_TRAIN)
    y = np.array([int(r["ai_involved"]) for r in idx]); ok = photo & tm & ~np.isnan(p)
    s = (p - B.mu0) / B.sd0
    rep["check3_dev_rows_deployed_scale"] = {"rows": int(ok.sum()), "max_s": float(np.nanmax(s[ok])), "rows_s_gt_t": int((s[ok] > B.t_detect).sum()),
                                             "max_p": float(np.nanmax(p[ok]))}
    g = np.array([str(r["group"]) for r in idx]); f = grouped_folds(g); sf = np.full(len(p), np.nan); per = []
    for i in range(5):
        tr, te = ok & (f != i) & (y == 0), ok & (f == i)
        mu, sd = p[tr].mean(), p[tr].std() + 1e-9; sf[te] = (p[te] - mu) / sd; per.append({"mu": float(mu), "sd": float(sd), "max_s": float(np.nanmax(sf[te]))})
    rep["check4_per_fold_scale_approx"] = {"folds": per, "tpr_at_t_detect": float((sf[ok & (y == 1)] > B.t_detect).mean()),
                                           "note": "approximate re-computation (all V2 photo K_TRAIN rows; V2 fusion used the rows with local scores)"}
    rep["conclusion"] = ("frozen V2 photo threshold unreachable on the deployed scale" if not rep["check2_deployed_scale"]["reachable"]
                         else "threshold reachable on the deployed scale")
    if out_json:
        json.dump(rep, open(out_json, "w"), indent=1, default=float)
    return rep
