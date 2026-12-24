"""Diagnosis of the laptop-vs-Colab HGB parity difference (2026-12-22). Read-only with respect to every checkpoint: it recomputes
units in memory with the verified package code (CR._init / E.logo, exactly as a scheduler unit) and writes only
day3/train/cpu_parity_local/hgb_diagnosis.json and logs/hgb_diagnosis.json.

Question: is the HGB difference (chroma LOGO unit: k 2 vs 3 of 14, thresholds up to 0.54 apart) a data / ordering / seed error, or the
numerical sensitivity of the HGB pipeline (float32 StandardScaler -> randomised PCA -> histogram binning -> 200 boosting rounds) to
last-bit floating-point differences between machines / BLAS builds?

Design (same feature cache, same universe, same folds, same seeds, same code):
  A  baseline, 1 thread                 (repeatability on this laptop; must equal the local parity record)
  B  2 BLAS/OpenMP threads              (only the order of floating-point reductions changes)
  C  input x (1 +/- 2^-23)              (each feature value moved by about one float32 ulp; seed fixed)
  D  input x (1 +/- 2^-23), other seed
  E  LR  C0.0001 chroma, perturbation C (contrast: a classifier that passed parity)
  F  MLP cf-cap25 chroma, perturbation C (contrast; the stage-2a winner)
If HGB moves under B/C/D by amounts like the Colab difference while LR / MLP do not, the difference is HGB's numerical sensitivity."""
from __future__ import annotations

import json
import os
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = ""
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import d3local as D  # noqa: E402

CFG = D.Cfg()
if CFG.P["pkg"] not in sys.path:
    sys.path.insert(0, CFG.P["pkg"])

FEAT = "combined:clip_l14_multi+dino_b_single"
UNIT = "chroma"


def _job(job):
    import numpy as np
    from threadpoolctl import threadpool_limits
    import global_head.v3_cpu_resume as CR
    tag, c, threads, eps, seed = job
    E = CR._W["E"]; CR._prep(E, c["feature"])
    if eps:
        X = np.array(E.X(c["feature"]), dtype=np.float32)          # private copy; the memmapped cache is never written
        s = np.random.default_rng(seed).choice(np.array([-1.0, 1.0], np.float32), size=X.shape)
        X *= (np.float32(1.0) + np.float32(eps) * s)
        changed = float(np.mean(X != np.asarray(E._X[c["feature"]])))
        E._X[c["feature"] + "#orig"] = E._X[c["feature"]]; E._X[c["feature"]] = X
    else:
        changed = 0.0
    t = time.time()
    with threadpool_limits(threads):
        r = E.logo(c, [UNIT])[UNIT]
    if eps:
        E._X[c["feature"]] = E._X.pop(c["feature"] + "#orig")
    return tag, json.loads(json.dumps(r, default=float)), round(time.time() - t, 1), changed


def main():
    VT, CR, _ = D.activate(CFG); P = CFG.P; out = P["out"]
    cand = lambda clf, C=None, cf="include": VT.cand(FEAT, clf, C, cf=cf)  # noqa: E731
    hgb, lr, mlp = cand("hgb"), cand("lr", 0.0001), cand("mlp", cf="cap25")
    colab = {c["name"]: D.jload(CR._unit_file(out, c, UNIT))["result"] for c in (hgb, lr, mlp)}
    local = {}
    for c in (hgb, lr, mlp):
        p = os.path.join(out, "cpu_parity_local", CR.safe(f"colab_cpu__{c['name']}__{UNIT}") + ".json")
        local[c["name"]] = D.jload(p) if os.path.exists(p) else None
    jobs = [("A_hgb_baseline_1thread", hgb, 1, 0.0, 0), ("B_hgb_2threads", hgb, 2, 0.0, 0),
            ("C_hgb_ulp_seed1", hgb, 1, 2.0 ** -23, 1), ("D_hgb_ulp_seed2", hgb, 1, 2.0 ** -23, 2),
            ("E_lr_ulp_seed1", lr, 1, 2.0 ** -23, 1), ("F_mlp_ulp_seed1", mlp, 1, 2.0 ** -23, 1)]
    log = D.Log(D.rec_path(CFG, "hgb_diagnosis").replace(".json", ".log"))
    log(f"[diag] {len(jobs)} recomputations of the {UNIT} LOGO unit (3 workers x 1 thread); checkpoints are read, never written")
    pool, ok = CR._Pool(D.folders(CFG), out, P["day3"], 3, 1, CFG.spec_path, CFG.eligibility, log, xcache=P["xcache"]), False
    try:
        res = pool.p.map(_job, jobs, chunksize=1); ok = True
    finally:
        pool.close(ok)
    rows = []
    for (tag, c, threads, eps, seed), (_, r, sec, changed) in zip(jobs, res):
        ref = colab[c["name"]]
        row = {"variant": tag, "candidate": c["name"], "threads": threads, "perturbation_rel": eps, "seed": seed,
               "fraction_values_changed": changed, "k": r["k"], "n": r["n"], "rate": r["rate"],
               "colab_k": ref["k"], "delta_rate_vs_colab": r["rate"] - ref["rate"],
               "max_abs_threshold_delta_vs_colab": max(abs(a - b) for a, b in zip(r["thresholds"], ref["thresholds"])),
               "thresholds": r["thresholds"], "seconds": sec}
        rows.append(row)
        log(f"[diag] {tag:24s} k {r['k']}/{r['n']} (Colab {ref['k']}) |dt| max vs Colab {row['max_abs_threshold_delta_vs_colab']:.4f} ({sec} s)")
    base = rows[0]["thresholds"]
    for row in rows[1:4]:
        row["max_abs_threshold_delta_vs_A"] = max(abs(a - b) for a, b in zip(row["thresholds"], base))
    rep = {"at": D.now(), "unit": UNIT, "feature": FEAT, "machine": CR._cpu_id(), "versions": D._versions(),
           "colab_saved": colab, "local_parity_records": local, "variants": rows,
           "note": "recomputed in memory only; no unit, candidate or checkpoint file was written"}
    D.jdump(rep, os.path.join(out, "cpu_parity_local", "hgb_diagnosis.json")); D.jdump(rep, D.rec_path(CFG, "hgb_diagnosis"))
    return rep


if __name__ == "__main__":
    main()
