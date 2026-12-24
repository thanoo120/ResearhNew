"""V3 consolidated development metrics and threshold audit (aggregates only; no identifiers, no images). CPU, numpy / scipy.

threshold_audit(out, E=None)
    Every saved candidate: each outer-fold threshold is finite and equals the maximum of its per-source inner 95th percentiles (the
    criteria's nested rule), each source contributed scores. With the experiment E and OUT/chosen_outer_scores.npz (written by VT.final):
    per fold, the threshold lies inside the range of attainable scores (reachable), how many outer-test clean negatives / positives
    reach it, and the scale (classifier logit = decision_function, the same function at selection and at test). This is the check the
    V2 photo threshold failed (V2: t_detect on a standardised probability scale that p <= 1 can never reach).

day3(E, out, d2_gates=None, v3_root=None)
    For the chosen candidate on the outer-test rows of the train role (nested, out-of-fold; VT.final's degraded run): confusion
    matrices, accuracy, precision, recall (TPR), F1, specificity, FPR, FNR, balanced accuracy, ROC-AUC (per fold and pooled), per
    negative source FPR with exact 95 % Clopper-Pearson intervals, per positive source / generator family TPR, robustness per
    condition, unseen-family (LOGO) detection from G3, the G0-G8 verdict table and the qualified V2 comparison from G3 (d)/(e).
    Accuracy, precision and F1 depend on the class mix of the development rows (prevalence is reported with them); TPR / FPR do not."""
from __future__ import annotations

import glob
import json
import os

import numpy as np

NEG = ("open_images", "openfake_real", "community_forensics")


# ------------------------------------------------------------------------------------------------------------ basic statistics
def cp_interval(k, n, alpha=0.05):
    if not n:
        return [None, None]
    from scipy.stats import beta
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1)); hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return [lo, hi]


def rate(flags):
    f = np.asarray(flags, bool); n = int(f.size); k = int(f.sum())
    return {"k": k, "n": n, "rate": (k / n) if n else None, "ci95": cp_interval(k, n), "evaluable": n >= 30}


def auc(scores, y):
    """ROC-AUC (Mann-Whitney, ties = 1/2); None if a class is empty."""
    from scipy.stats import rankdata
    s = np.asarray(scores, float); y = np.asarray(y, bool); n1 = int(y.sum()); n0 = int((~y).sum())
    if not n1 or not n0:
        return None
    r = rankdata(s); return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def confusion(flag, y):
    flag = np.asarray(flag, bool); y = np.asarray(y, bool)
    tp = int((flag & y).sum()); fn = int((~flag & y).sum()); fp = int((flag & ~y).sum()); tn = int((~flag & ~y).sum()); n = tp + fn + fp + tn
    d = lambda a, b: (a / b) if b else None  # noqa: E731
    prec, rec, spec = d(tp, tp + fp), d(tp, tp + fn), d(tn, tn + fp)
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn, "n": n, "prevalence": d(tp + fn, n), "accuracy": d(tp + tn, n), "precision": prec,
            "recall_tpr": rec, "specificity": spec, "fpr": d(fp, fp + tn), "fnr": d(fn, tp + fn),
            "f1": (2 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and prec + rec > 0) else (0.0 if prec == 0 or rec == 0 else None),
            "balanced_accuracy": ((rec + spec) / 2) if (rec is not None and spec is not None) else None,
            "formulas": "accuracy=(tp+tn)/n; precision=tp/(tp+fp); recall=tp/(tp+fn); fpr=fp/(fp+tn); fnr=fn/(tp+fn); f1=2PR/(P+R)"}


# ------------------------------------------------------------------------------------------------------------ threshold audit
def _outer(E, out):
    p = os.path.join(out, "chosen_outer_scores.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p, allow_pickle=False); row = z["row"]; ui = np.searchsorted(E.U, row)
    if not (len(row) and (ui < len(E.U)).all() and (E.U[ui] == row).all()):
        raise ValueError("chosen_outer_scores.npz rows are not rows of this experiment's universe: different data; stop")
    u = E.u
    return {"ui": ui, "score": z["score"].astype(float), "fold": z["fold"].astype(int), "t": z["t"].astype(float), "flag": z["flag"].astype(bool),
            "cond": z["cond"].astype(str), "kind": u["kind"][ui], "src": u["src"][ui], "clean": u["clean"][ui], "fam": u["fam"][ui],
            "gan": u["gan"][ui], "possrc": u["possrc"][ui], "v3F": u["v3F"][ui], "cell": u["cell"][ui]}


def threshold_audit(out, E=None):
    rep = {"rule": "per outer fold t = max over the three negative sources of the inner out-of-fold 95th percentile ('higher') of clean "
                   "negatives; flag = score >= t; score = classifier logit (decision_function) of the model refitted on the outer training set",
           "candidates": {}, "problems": []}
    for f in sorted(glob.glob(os.path.join(out, "candidates", "*.json"))):
        r = json.load(open(f)); m = r["main"]; ok = []
        for i, (t, per) in enumerate(zip(m["thresholds"], m["threshold_per_source"])):
            mx = max(p["p95"] for p in per.values()); good = bool(np.isfinite(t) and t == mx and set(per) == set(NEG) and all(p["n"] > 0 for p in per.values()))
            ok.append(good)
            if not good:
                rep["problems"].append(f"{os.path.basename(f)} fold {i}: t {t} vs max per-source p95 {mx}, sources {sorted(per)}")
        for fam, v in r["logo"].items():
            if not all(np.isfinite(v["thresholds"])):
                rep["problems"].append(f"{os.path.basename(f)} LOGO {fam}: non-finite threshold")
        rep["candidates"][r["candidate"]["name"]] = {"folds_consistent": all(ok), "thresholds": m["thresholds"],
                                                     "binding_source_per_fold": [max(per, key=lambda s: per[s]["p95"]) for per in m["threshold_per_source"]]}
    if E is not None:
        o = _outer(E, out)
        if o is not None:
            folds = []
            for i in sorted(set(o["fold"])):
                m = o["fold"] == i; t = float(o["t"][m][0]); cl = m & o["clean"]; s = o["score"]
                neg = cl & (o["kind"] == "neg"); pos = cl & (o["kind"] == "full")
                folds.append({"fold": int(i), "t": t, "score_min": float(s[m].min()), "score_max": float(s[m].max()),
                              "reachable": bool(s[m].max() >= t), "inside_score_range": bool(s[m].min() < t <= s[m].max()),
                              "clean_neg_flagged": rate(s[neg] >= t), "clean_pos_flagged": rate(s[pos] >= t),
                              "clean_neg_flagged_per_source": {src: rate(s[neg & (o["src"] == src)] >= t) for src in NEG},
                              "stored_flag_equals_score_ge_t": bool(((s[m] >= t) == o["flag"][m]).all())})
            rep["chosen_outer_folds"] = folds
            rep["chosen_reachable_all_folds"] = all(f["reachable"] and f["inside_score_range"] and f["stored_flag_equals_score_ge_t"] for f in folds)
            if not rep["chosen_reachable_all_folds"]:
                rep["problems"].append("chosen candidate: a fold threshold is outside the attainable score range or the stored flags disagree")
    g3 = os.path.join(out, "gates", "G3.json")
    if os.path.exists(g3):
        e = json.load(open(g3)).get("e_v2_original_operating_point")
        if e:
            rep["v2_original_threshold"] = {"t_detect": e["info"]["t_detect"], "p_threshold_equivalent": e["info"]["p_threshold_equivalent"],
                                            "reachable": e["info"]["p_threshold_equivalent"] < 1.0,
                                            "note": "frozen V2 photo head at its original operating point: reported, never used by V3"}
    rep["pass"] = not rep["problems"]
    json.dump(rep, open(os.path.join(out, "threshold_audit.json"), "w"), indent=1, default=float)
    return rep


# ------------------------------------------------------------------------------------------------------------ Day-3 metrics
def _gate(path):
    if not os.path.exists(path):
        return None
    j = json.load(open(path)); return bool(j.get("pass"))


def gate_table(out, d2_gates=None, v3_root=None):
    crit = json.load(open(os.path.join(v3_root or os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config", "v3_dev_criteria.json"), encoding="utf-8"))
    g = {x["id"]: x for x in crit["gates"]}; rows = {}
    rows["G0"] = {"what": g["G0"]["what"], "verdict": "MET" if str(g["G0"].get("status", "")).startswith("MET") else "see criteria", "source": "config/v3_dev_criteria.json G0.status"}
    for gid in ("G1", "G2"):
        v = _gate(os.path.join(d2_gates, f"{gid}.json")) if d2_gates else None
        rows[gid] = {"what": g[gid]["what"], "verdict": {True: "PASS", False: "NOT MET", None: "not read here"}[v], "source": f"day2_dev/gates/{gid}.json pass"}
    for gid in ("G3", "G4"):
        v = _gate(os.path.join(out, "gates", f"{gid}.json"))
        rows[gid] = {"what": g[gid]["what"], "verdict": {True: "PASS", False: "NOT MET", None: "not evaluated yet"}[v], "source": f"day3/train/gates/{gid}.json pass"}
    for gid, day in (("G5", 4), ("G6", 5), ("G7", 6), ("G8", 6)):
        rows[gid] = {"what": g[gid]["what"], "verdict": f"not evaluated yet (Day {day})", "source": "-"}
    for gid, r in rows.items():
        r["stops_pipeline"] = gid in crit["stopping"]["stop_pipeline"]
    return rows


def day3(E, out, d2_gates=None, v3_root=None):
    o = _outer(E, out)
    if o is None:
        raise FileNotFoundError("chosen_outer_scores.npz missing: run the final stage first")
    G3 = json.load(open(os.path.join(out, "gates", "G3.json"))); G4 = json.load(open(os.path.join(out, "gates", "G4.json")))
    sel = json.load(open(os.path.join(out, "selection.json")))
    test = np.isin(o["kind"], ["full", "neg"]); y = o["kind"] == "full"; cl = o["clean"] & test
    s, flag, fold = o["score"], o["flag"], o["fold"]
    rep = {"scope": "development data, train role, nested out-of-fold outer-test rows (5 outer folds, threshold per fold from inner folds); "
                    "positives = full-AI photos, negatives = authentic photos of the three mandatory sources; partial images are Day 4 (G5)",
           "chosen": sel.get("chosen"), "cf_mode": sel.get("stage2", {}).get("cf", {}).get("chosen")}
    rep["clean_overall"] = confusion(flag[cl], y[cl])
    rep["clean_overall"]["roc_auc_per_fold"] = {int(i): auc(s[cl & (fold == i)], y[cl & (fold == i)]) for i in sorted(set(fold))}
    pf = [v for v in rep["clean_overall"]["roc_auc_per_fold"].values() if v is not None]
    rep["clean_overall"]["roc_auc_mean_of_folds"] = float(np.mean(pf)) if pf else None
    rep["clean_overall"]["roc_auc_pooled"] = auc(s[cl], y[cl])
    rep["clean_overall"]["auc_note"] = "per-fold AUC is primary (each fold has its own model); pooled AUC mixes five models' score scales"
    rep["paired_v3_oi"] = {"tpr_v3F_all_generators": rate(flag[cl & o["v3F"]]), "fpr_v3_A_open_images": rate(flag[cl & (o["cell"] == "A") & ~y]),
                           "note": "G3 (c): V3 F (Open Images source + its generated counterpart); target >= 0.70"}
    rep["fpr_per_negative_source_clean"] = {src: rate(flag[cl & ~y & (o["src"] == src)]) for src in NEG}
    rep["tpr_per_positive_source_clean"] = {p: rate(flag[cl & y & (o["possrc"] == p)]) for p in sorted(set(o["possrc"][cl & y]))}
    rep["tpr_per_generator_family_clean_in_distribution"] = {f: rate(flag[cl & y & (o["fam"] == f)]) for f in sorted(set(o["fam"][cl & y]))}
    rep["unseen_family_logo"] = {"A1_primary": {k: G3["b_amended_A1"][k] for k in ("families", "mean", "min", "met")},
                                 "per_family": {f: {k: v[k] for k in ("k", "n", "rate", "evaluable")} for f, v in G3["b_logo"].items()},
                                 "original_rule": {k: G3["b_original_rule"][k] for k in ("mean", "min", "not_evaluable_families", "met")},
                                 "gan_reported": {f: {k: v[k] for k in ("k", "n", "rate")} for f, v in G3.get("gan_families_logo_reported", {}).items()},
                                 "note": "LOGO = the family's images never in training or threshold selection: detection of an unseen generator family"}
    conds = sorted(set(o["cond"][test]))
    rep["robustness_per_condition"] = {c: confusion(flag[test & (o["cond"] == c)], y[test & (o["cond"] == c)]) |
                                       {"fpr_per_source": {src: rate(flag[test & ~y & (o["cond"] == c) & (o["src"] == src)])["rate"] for src in NEG}} for c in conds}
    rep["robustness_G4"] = {"median_drop": G4["median_drop"], "pass": G4["pass"], "tpr_clean": G4["tpr_clean_all_full"]["rate"]}
    rep["G3"] = {k: G3.get(k) for k in ("a_met", "b_met", "c_met", "d_met", "pass", "pass_original_rule", "d_improvement")}
    d = G3.get("d_v2_same_procedure"); e = G3.get("e_v2_original_operating_point")
    rep["v2_vs_v3_qualified"] = {
        "same_rows_same_procedure_G3d": None if not d else {"v3_tpr_v3F": G3["c_oi_pairs_tpr"]["rate"], "v2_tpr_v3F": d["c_v2"]["rate"],
                                                            "improvement": G3.get("d_improvement"), "target": 0.20,
                                                            "v3_fpr": {s_: G3["a_fpr_per_source"][s_]["rate"] for s_ in NEG},
                                                            "v2_fpr": {s_: d["a_fpr_v2"][s_]["rate"] for s_ in NEG}},
        "v2_original_operating_point_G3e": None if not e else {"tpr_v3F": e["tpr_v3_F"]["rate"], "fpr": {s_: v["rate"] for s_, v in e["fpr_per_source"].items()},
                                                               "p_threshold_equivalent": e["info"]["p_threshold_equivalent"]},
        "qualifiers": ["Development data (train role, out-of-fold), not the independent pilot; the pilot comparison is Day 7.",
                       "G3 (d) gives the frozen V2 head the same nested threshold on its own scores; V2-reused negatives were in V2's training "
                       "data (in-sample for V2), which can only favour V2.",
                       "G3 (e) is V2 as deployed: its photo threshold needs p > 1.0029, so it flags nothing by construction.",
                       "V2 sealed-test figures (photo 0/540) are on different data and are not directly comparable with these numbers."]}
    rep["gates"] = gate_table(out, d2_gates, v3_root)
    os.makedirs(os.path.join(out, "consolidated"), exist_ok=True)
    json.dump(rep, open(os.path.join(out, "consolidated", "day3_metrics.json"), "w"), indent=1, default=float)
    open(os.path.join(out, "consolidated", "DAY3_METRICS.md"), "w", encoding="utf-8").write(markdown(rep))
    return rep


def _p(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def markdown(r):
    c = r["clean_overall"]; L = ["# V3 Day 3: consolidated development metrics (chosen candidate)", "", r["scope"], "",
                                f"Chosen: `{(r.get('chosen') or {}).get('name')}`; Community Forensics mode: {r.get('cf_mode')}", "",
                                "## Clean images: confusion matrix (positive = full-AI photo)", "",
                                "| TP | FN | FP | TN | n | prevalence | accuracy | precision | recall (TPR) | F1 | FPR | FNR | balanced acc. | ROC-AUC (mean of folds) | ROC-AUC (pooled) |",
                                "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
                                f"| {c['tp']} | {c['fn']} | {c['fp']} | {c['tn']} | {c['n']} | {_p(c['prevalence'])} | {_p(c['accuracy'])} | {_p(c['precision'])} | "
                                f"{_p(c['recall_tpr'])} | {_p(c['f1'])} | {_p(c['fpr'])} | {_p(c['fnr'])} | {_p(c['balanced_accuracy'])} | {_p(c['roc_auc_mean_of_folds'])} | {_p(c['roc_auc_pooled'])} |",
                                "", "Accuracy, precision and F1 depend on the development class mix (prevalence above); TPR and FPR do not.", "",
                                "## Per negative source FPR (clean; G3 (a) limit 0.07)", "", "| source | k/n | FPR | 95 % CI |", "|---|---|---|---|"]
    for s, v in r["fpr_per_negative_source_clean"].items():
        L.append(f"| {s} | {v['k']}/{v['n']} | {_p(v['rate'])} | {_p(v['ci95'][0])}-{_p(v['ci95'][1])} |")
    pv = r["paired_v3_oi"]["tpr_v3F_all_generators"]
    L += ["", f"Paired V3 Open Images set (G3 (c), target 0.70): TPR {pv['k']}/{pv['n']} = {_p(pv['rate'])}", "",
          "## Unseen generator families (LOGO; G3 (b) A1: mean >= 0.60, min >= 0.30)", "", "| family | k/n | TPR | evaluable |", "|---|---|---|---|"]
    for f, v in r["unseen_family_logo"]["per_family"].items():
        L.append(f"| {f} | {v['k']}/{v['n']} | {_p(v['rate'])} | {v['evaluable']} |")
    a1 = r["unseen_family_logo"]["A1_primary"]
    L += ["", f"A1 primary families {a1['families']}: mean {_p(a1['mean'])}, min {_p(a1['min'])} -> {'MET' if a1['met'] else 'NOT MET'}", "",
          "## Per positive source and generator family (in-distribution, clean)", "", "| positive source | k/n | TPR |", "|---|---|---|"]
    L += [f"| {p} | {v['k']}/{v['n']} | {_p(v['rate'])} |" for p, v in r["tpr_per_positive_source_clean"].items()]
    L += ["", "| generator family | k/n | TPR |", "|---|---|---|"] + [f"| {p} | {v['k']}/{v['n']} | {_p(v['rate'])} |" for p, v in r["tpr_per_generator_family_clean_in_distribution"].items()]
    L += ["", f"## Robustness (G4: median TPR drop {_p(r['robustness_G4']['median_drop'])}, {'PASS' if r['robustness_G4']['pass'] else 'NOT MET'})", "",
          "| condition | TPR | FPR OI | FPR OF | FPR CF | accuracy |", "|---|---|---|---|---|---|"]
    for cnd, v in r["robustness_per_condition"].items():
        f = v["fpr_per_source"]; L.append(f"| {cnd} | {_p(v['recall_tpr'])} | {_p(f['open_images'])} | {_p(f['openfake_real'])} | {_p(f['community_forensics'])} | {_p(v['accuracy'])} |")
    q = r["v2_vs_v3_qualified"]; d = q["same_rows_same_procedure_G3d"]
    L += ["", "## V2 vs V3 (qualified)", ""]
    if d:
        L += [f"Same rows, same nested threshold procedure (G3 (d)): V3 TPR {_p(d['v3_tpr_v3F'])} vs V2 {_p(d['v2_tpr_v3F'])}; improvement {_p(d['improvement'])} (target 0.20)."]
    e = q["v2_original_operating_point_G3e"]
    if e:
        L += [f"V2 as deployed (G3 (e), reported only): TPR {_p(e['tpr_v3F'])}; its threshold equals p > {_p(e['p_threshold_equivalent'], 4)}."]
    L += [""] + [f"* {x}" for x in q["qualifiers"]]
    L += ["", "## Gates G0-G8", "", "| gate | what | verdict | stops pipeline | source |", "|---|---|---|---|---|"]
    L += [f"| {g} | {v['what']} | {v['verdict']} | {v['stops_pipeline']} | {v['source']} |" for g, v in r["gates"].items()]
    return "\n".join(L) + "\n"
