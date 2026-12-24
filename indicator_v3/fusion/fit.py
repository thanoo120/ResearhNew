"""Fusion fitting, operating points, calibration and the A/N/P/F decision layer (PROTOCOL_V2.md §1, §4, §5.4, S8). Dev data only.

Per row (image x condition) of the fusion set (local-detector cells, every K_TRAIN + K_UNK condition), detector scores, all OUT-OF-FOLD:
  z = [global (global_head/select.py OOF), local AI-edit (score_pass), conventional (score_pass), forensic16 comparator (grouped LR here)]
plus the 14 context statistics and the condition family.
Per domain:
 1. fusion.evaluate.evaluate(): grouped CV comparison of single detectors, equal, fixed and AAWF weights, plus leave-one-condition-
    family-out (LOFO). Selection quantity (§4): the WORST LOFO TPR at the per-class operating point; ties within 0.005 -> higher mean
    K_TRAIN AUC. C* = best non-adaptive model by that rule; the deployed fusion = AAWF if it beats C* by that rule, otherwise C*.
 2. OOF fused scores of the deployed fusion (grouped 5-fold) -> t_detect = largest per-negative-class 97.5th percentile (K_TRAIN rows),
    t_not = 5th percentile of AI-involved rows; between them 'uncertain'. Isotonic calibration (OOF score -> P(AI-involved)).
 3. Conventional threshold = largest 97.5th percentile of the conventional OOF score over the not-manipulated negatives (A / H).
 4. Category rules (S8 on dev, clean + K_TRAIN rows): partial vs full from a 2-feature LR (local AI-edit score, global score) fitted
    on AI-detected positives (OOF); A / N from conventional score among AI-not-detected rows. Each rule's threshold is the one with
    the highest target coverage that meets S8 (non-target CP upper <= 0.10, target CP lower > that upper); no threshold -> rule disabled.
The fitted objects are pickled to out/fusion_model.pkl with a JSON report; eval/freeze_v2.py hashes them before the sealed scoring."""
from __future__ import annotations

import json
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT)
from eval.stats import cp  # noqa: E402

CLASS_OF = {"v1_A": "A", "v1_N": "N", "v1_P": "P", "v1_F": "F", "A": "A", "N": "N", "P": "P", "F": "F", "H": "H", "Ng": "Ng", "M": "M",
            "G": "G", "G_of": "G", "G_ofm": "G"}     # A2.1: G_ofm (A2 history-matched re-processing of G_of) is fully-AI graphic G
NEG = {"photo": ["A", "N"], "graphic": ["H", "Ng"]}
FULL, PARTIAL = {"F", "G"}, {"P", "M"}


def _key(r):
    return (r["sha256"], r["condition"])


def assemble(global_folders, global_oof, score_folders):
    """Align every detector on (sha256, condition) over the fusion set (rows present in the score pass)."""
    from global_head.select import load_folders, grouped_folds, _lr
    gidx, garr = load_folders(global_folders); goof = np.load(global_oof)
    from eval.families import assert_no_unseen
    assert_no_unseen(gidx, "fusion/calibration rows")
    ctx = np.concatenate([np.load(os.path.join(f, "context.npy")) for f in global_folders])
    fo = np.concatenate([np.load(os.path.join(f, "forensic16.npy")) for f in global_folders]).astype(np.float32)
    from processing.conditions import K_TRAIN
    y_all = np.array([int(r["ai_involved"]) for r in gidx]); g_all = np.array([str(r["group"]) for r in gidx])
    tm = np.isin([r["condition"] for r in gidx], K_TRAIN); f = grouped_folds(g_all); foof = np.full(len(gidx), np.nan)
    for i in range(5):                                        # forensic comparator: grouped OOF LR, trained on K_TRAIN rows
        tr, te = (f != i) & tm, f == i
        if te.any() and len(set(y_all[tr])) == 2:
            foof[te] = _lr(0.1).fit(fo[tr], y_all[tr]).decision_function(fo[te])
    pos = {_key(r): i for i, r in enumerate(gidx)}
    rows, Z, C = [], [], []
    for sf in score_folders:
        sidx = [json.loads(l) for l in open(os.path.join(sf, "index.jsonl"), encoding="utf-8")]
        a = np.load(os.path.join(sf, "ai_edit_score.npy")); c = np.load(os.path.join(sf, "conventional_score.npy"))
        ab = np.load(os.path.join(sf, "ai_edit_box.npy"), mmap_mode="r")
        for j, r in enumerate(sidx):
            i = pos.get(_key(r))
            if i is None or np.isnan(goof[i]) or np.isnan(foof[i]):
                continue
            cls = CLASS_OF.get(str(r.get("cell")))
            if cls is None:
                continue
            rows.append({**r, "cls": cls, "local_frac": float((np.asarray(ab[j], np.float32) > 0.5).mean())})
            Z.append([goof[i], a[j], c[j], foof[i]]); C.append(ctx[i])
    return rows, np.array(Z, np.float64), np.array(C, np.float64)


def _s8_threshold(score, target, nontarget, mask, higher=True):
    """Highest-coverage threshold meeting S8 on dev; None if no threshold does."""
    if not np.any(mask):              # A2.1: no eligible dev rows -> no threshold meets S8 -> rule disabled (was: IndexError)
        return None
    s = score[mask]; t = target[mask]; nt = nontarget[mask]; best = None
    for thr in np.unique(np.quantile(s, np.linspace(0.02, 0.98, 49))):
        lab = s >= thr if higher else s <= thr
        k_nt, n_nt = int((lab & nt).sum()), int(nt.sum()); k_t, n_t = int((lab & t).sum()), int(t.sum())
        if n_nt == 0 or n_t == 0:
            continue
        up = cp(k_nt, n_nt)[1]; lo = cp(k_t, n_t)[0]
        if up <= 0.10 and lo > up and (best is None or k_t > best[1]):
            best = (float(thr), k_t, {"target_rate": k_t / n_t, "target_cp_lower": lo, "nontarget_rate": k_nt / n_nt, "nontarget_cp_upper": up})
    return None if best is None else {"threshold": best[0], "higher": higher, **best[2]}


def fit_domain(rows, Z, C, dom, log=print):
    from processing.conditions import K_TRAIN, K_UNK, family
    from fusion.aawf import standard_set
    from fusion.evaluate import evaluate, operating_point
    from global_head.select import grouped_folds
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    m = np.array([r.get("domain", "photo") == dom for r in rows]); R = [r for r, k in zip(rows, m) if k]; Z, C = Z[m], C[m]
    cond = np.array([r["condition"] for r in R]); fam = np.array([family(c) for c in cond]); y = np.array([int(r["ai_involved"]) for r in R])
    cls = np.array([r["cls"] for r in R]); groups = np.array([str(r["group"]) for r in R]); neg = NEG[dom]
    names = ["global", "local", "conventional", "forensic"]
    res = evaluate(Z, C, fam, cond, y, cls, groups, list(K_TRAIN), neg, names=names)
    lofo = res["_lofo"]; models = [k for k in res if not k.startswith("_")]
    rank = {k: (min(lofo[f][k] for f in lofo), res[k]["mean_k_train_auc"]) for k in models}
    nonad = [k for k in models if k != "aawf"]
    cstar = max(nonad, key=lambda k: (round(rank[k][0], 3), rank[k][1]))
    deployed = "aawf" if rank["aawf"][0] > rank[cstar][0] + 0.005 or (abs(rank["aawf"][0] - rank[cstar][0]) <= 0.005 and rank["aawf"][1] > rank[cstar][1]) else cstar
    proto = {mm.name: mm for mm in standard_set(4, names)}
    # OOF fused scores of the deployed model -> operating points + calibration
    f = grouped_folds(groups); tm = np.isin(cond, K_TRAIN); oof = np.full(len(y), np.nan)
    for i in range(5):
        tr, te = (f != i) & tm, f == i
        if te.any() and len(set(y[tr])) == 2:
            mm = {x.name: x for x in standard_set(4, names)}[deployed]; mm.fit(Z[tr], C[tr], fam[tr], y[tr]); oof[te] = mm.score(Z[te], C[te])
    ok = ~np.isnan(oof) & tm
    t_det = operating_point(oof[ok], y[ok], cls[ok], neg); t_not = float(np.percentile(oof[ok & (y == 1)], 5))
    t_not = min(t_not, t_det)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(oof[ok], y[ok])
    final = proto[deployed]; final.fit(Z[tm], C[tm], fam[tm], y[tm])
    # conventional threshold (A / H are the not-manipulated, not-AI negatives)
    base_neg = "A" if dom == "photo" else "H"; conv = Z[:, 2]
    t_conv = float(np.percentile(conv[tm & (cls == base_neg)], 97.5))
    det = oof > t_det; notdet = oof < t_not
    # partial vs full (AI-detected positives; 2-feature LR, OOF)
    pf_mask = tm & det & np.isin(cls, list(FULL | PARTIAL)); X2 = np.c_[Z[:, 1], Z[:, 0]]; isfull = np.isin(cls, list(FULL)).astype(int)
    p_full = np.full(len(y), np.nan)
    for i in range(5):
        tr, te = pf_mask & (f != i), f == i
        if te.any() and len(set(isfull[tr])) == 2:
            p_full[te] = LogisticRegression(max_iter=2000).fit(X2[tr], isfull[tr]).predict_proba(X2[te])[:, 1]
    full_lab = "F" if dom == "photo" else "G"; part_lab = "P" if dom == "photo" else "M"
    pfm = pf_mask & ~np.isnan(p_full)
    rules = {}
    rules[full_lab] = _s8_threshold(np.nan_to_num(p_full), np.isin(cls, list(FULL)), np.isin(cls, list(PARTIAL)), pfm, higher=True)
    rules[part_lab] = _s8_threshold(np.nan_to_num(p_full), np.isin(cls, list(PARTIAL)), np.isin(cls, list(FULL)), pfm, higher=False)
    an_mask = tm & notdet
    a_lab, n_lab = ("A", "N") if dom == "photo" else ("H", "Ng")
    rules[n_lab] = _s8_threshold(conv, cls == n_lab, cls != n_lab, an_mask, higher=True)
    rules[a_lab] = _s8_threshold(conv, cls == a_lab, cls != a_lab, an_mask, higher=False)
    pf_final = LogisticRegression(max_iter=2000).fit(X2[pf_mask], isfull[pf_mask]) if len(set(isfull[pf_mask])) == 2 else None
    rep = {"domain": dom, "n_rows": int(len(y)), "comparison": {k: {"worst_lofo_tpr": rank[k][0], "mean_k_train_auc": rank[k][1],
           "worst_k_unk_tpr": res[k]["worst_k_unk_tpr"]} for k in models}, "c_star": cstar, "deployed": deployed,
           "t_detect": float(t_det), "t_not_detected": float(t_not), "t_conventional": t_conv,
           "dev_oof_fpr_per_class_k_train": {c: float((oof[ok & (cls == c)] > t_det).mean()) for c in neg},
           "dev_oof_tpr_k_train": float((oof[ok & (y == 1)] > t_det).mean()), "rules": rules,
           "rules_enabled": {k: v is not None for k, v in rules.items()}}
    obj = {"deployed": final, "c_star_name": cstar, "iso": iso, "partial_full_lr": pf_final, **{k: rep[k] for k in ("t_detect", "t_not_detected", "t_conventional", "rules")}}
    log(f"[fusion:{dom}] C*={cstar} deployed={deployed} dev FPR {rep['dev_oof_fpr_per_class_k_train']} TPR {rep['dev_oof_tpr_k_train']:.3f} rules {rep['rules_enabled']}")
    return obj, rep


def decide(obj, z, ctx):
    """Decision for ONE image of one domain (used by the V2 app and score_sealed). z: 4 detector scores; ctx: 14 context stats."""
    s = float(obj["deployed"].score(z[None], ctx[None])[0]); p = float(obj["iso"].predict([s])[0])
    ai = "detected" if s > obj["t_detect"] else ("not_detected" if s < obj["t_not_detected"] else "uncertain")
    conv = "detected" if z[2] > obj["t_conventional"] else "not_detected"
    cat, R = "uncertain", obj["rules"]
    if ai == "detected" and obj["partial_full_lr"] is not None:
        pf = float(obj["partial_full_lr"].predict_proba(np.array([[z[1], z[0]]]))[0, 1])
        for lab, r in R.items():
            if r and lab in ("F", "G") and pf >= r["threshold"]:
                cat = lab
            if r and lab in ("P", "M") and pf <= r["threshold"]:
                cat = lab if cat == "uncertain" else "uncertain"          # both rules firing -> uncertain
    elif ai == "not_detected":
        for lab, r in R.items():
            if r and lab in ("N", "Ng") and z[2] >= r["threshold"]:
                cat = lab
            if r and lab in ("A", "H") and z[2] <= r["threshold"]:
                cat = lab if cat == "uncertain" else "uncertain"
    out = {"score": s, "p_ai_calibrated": p, "ai_involvement": ai, "conventional_manipulation": conv, "category": cat}
    if hasattr(obj["deployed"], "explain"):
        out["attack_context"] = obj["deployed"].explain(z[None], ctx[None])[0]
    return out


def fit(global_folders, global_oof, score_folders, out, log=print):
    rows, Z, C = assemble(global_folders, global_oof, score_folders)
    objs, reps = {}, {}
    for dom in sorted({r.get("domain", "photo") for r in rows}):
        objs[dom], reps[dom] = fit_domain(rows, Z, C, dom, log)
    os.makedirs(out, exist_ok=True); pickle.dump(objs, open(os.path.join(out, "fusion_model.pkl"), "wb"))
    json.dump(reps, open(os.path.join(out, "fusion_report.json"), "w"), indent=1, default=float)
    return reps
