"""Synthetic tests for the Day-3 CPU resume (global_head/v3_cpu_resume.py) and the consolidation (eval/v3_consolidate.py).
No GPU, no real data. The reference is the shipped trainer itself: VT.run computes every candidate in-process; the CPU scheduler
computes the same candidates as units in spawned worker processes; the candidate JSONs (except timing / provenance), selection.json,
G3 and G4 must be identical.   ..\\.venv\\Scripts\\python.exe tests_v3_day3_cpu.py [--fast]"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
import traceback

import numpy as np

V3 = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V3)
FAST = "--fast" in sys.argv
RESULTS = {}


def _strip(r):
    return {k: v for k, v in r.items() if k not in ("seconds", "compute")}


def _setup(d):
    import tests_v3_day3 as T3
    import global_head.v3_train as VT
    F = T3.synth_folders(d, 0.6); b = T3.synth_bundle(d); spec_path = T3.small_spec(d)
    _, sha = VT.load_spec(spec_path)
    json.dump({"spec_sha256": sha, "approved": True, "at": "test"}, open(os.path.join(d, "day3_spec_approval.json"), "w"))
    return F, b, spec_path


def main():
    import global_head.v3_train as VT
    import global_head.v3_cpu_resume as CR
    import eval.v2_comparator as VC
    from eval import v3_consolidate as CO
    import tempfile
    d = os.path.join(tempfile.gettempdir(), "aawf_v3_day3_cpu_tests"); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    XC = os.path.join(d, "xcache")
    F, b, spec_path = _setup(d); outA = os.path.join(d, "A", "train"); outB = os.path.join(d, "B", "train")
    for o in (outA, outB):
        os.makedirs(o); shutil.copy(os.path.join(d, "day3_spec_approval.json"), os.path.dirname(o))
    old = VT.SPEC_PATH; VT.SPEC_PATH = spec_path; vinit = VC.V2Photo.__init__
    VC.V2Photo.__init__ = lambda self, folder, verify=True: vinit(self, folder, verify=False)
    q = lambda *a: None  # noqa: E731
    kw = dict(log=q, preflight_expected=None, eligibility=None)

    def check(name, fn):
        t = time.time()
        try:
            fn(); RESULTS[name] = {"ok": True, "s": round(time.time() - t, 1)}; print(f"PASS {name} ({time.time() - t:.1f} s)")
        except Exception as e:  # noqa: BLE001
            RESULTS[name] = {"ok": False, "error": repr(e)}; print(f"FAIL {name}: {e!r}"); traceback.print_exc()
    try:
        # reference: the shipped trainer, everything in-process, single-threaded like the scheduler's workers (torch / BLAS reductions)
        from threadpoolctl import threadpool_limits
        import torch
        _tp = threadpool_limits(1); torch.set_num_threads(1)
        VT.run(F, outA, b, **kw) if not FAST else VT.run(F, outA, stages=("families", "stage1"), **kw)
        # CPU path: families (VT), then the 4-feature grid only as a "saved GPU stage 1" stand-in copied from A, then the scheduler
        VT.run(F, outB, stages=("families",), **kw)

        def t_plan_order():
            S = CR.spec(spec_path); mod = CR.families(outB)["modern"]
            c, step, _ = CR.plan(outB, S, mod); assert step.startswith("stage 1: feature") and c["feature"] == S["selection"]["stage1_features"][0]
            grid = [VT.cand(f, "lr", C) for f in S["selection"]["stage1_features"] for C in S["selection"]["lr_C"]]
            os.makedirs(os.path.join(outB, "candidates"), exist_ok=True)
            for c in grid:                                    # the saved stage-1 grid (as produced by the GPU run)
                shutil.copy(CR.cand_path(outA, c), CR.cand_path(outB, c))
            c, step, tr = CR.plan(outB, S, mod)
            assert step.startswith("stage 1: best CLIP") and c["feature"].startswith("combined:") and tr["stage1_best_clip"]
        check("t_plan_order", t_plan_order)

        def t_scheduler_equals_trainer():
            made = CR.run_remaining(F, outB, workers=2, threads=1, spec_path=spec_path, eligibility=None, log=q, xcache=XC,
                                    max_candidates=len(CR.spec(spec_path)["selection"]["lr_C"]) if FAST else None)
            assert made and (FAST or CR.plan(outB, CR.spec(spec_path))[0] is None)
            A = sorted(os.listdir(os.path.join(outA, "candidates"))); B = sorted(os.listdir(os.path.join(outB, "candidates")))
            assert A == B, (A, B)
            for f in A:
                ra, rb = json.load(open(os.path.join(outA, "candidates", f))), json.load(open(os.path.join(outB, "candidates", f)))
                assert _strip(ra) == _strip(rb), f"candidate {f} differs"
            if FAST:
                return
            n = len(B)
            # selection (VT.run), final units in workers, the trainer's VT.final on them: same files as VT.run's final + probes
            CR.run_final(F, outB, v2_bundle=b, workers=2, spec_path=spec_path, eligibility=None, log=q, xcache=XC, preflight_expected=None)
            assert len(os.listdir(os.path.join(outB, "candidates"))) == n
            for f in ("selection.json", "gates/G3.json", "gates/G4.json", "probes.json"):
                ja, jb = json.load(open(os.path.join(outA, f))), json.load(open(os.path.join(outB, f)))
                assert ja == jb, f"{f} differs"
            za, zb = np.load(os.path.join(outA, "chosen_outer_scores.npz")), np.load(os.path.join(outB, "chosen_outer_scores.npz"))
            assert set(za.files) == set(zb.files) and all(np.array_equal(za[k], zb[k]) for k in za.files), "chosen_outer_scores differ"
            # resumed final: every final unit saved -> nothing recomputed, same G3
            logs = []; CR.run_final(F, outB, v2_bundle=b, spec_path=spec_path, eligibility=None, log=logs.append, xcache=XC, preflight_expected=None)
            assert any("0 final unit(s) to compute" in x for x in logs), logs[-5:]
            assert json.load(open(os.path.join(outA, "gates/G3.json"))) == json.load(open(os.path.join(outB, "gates/G3.json")))
        check("t_scheduler_equals_trainer", t_scheduler_equals_trainer)

        def t_resume_per_unit():
            S = CR.spec(spec_path); mod = CR.families(outB)["modern"]
            c = next(json.load(open(p))["candidate"] for p in sorted(map(lambda f: os.path.join(outB, "candidates", f), os.listdir(os.path.join(outB, "candidates"))))
                     if json.load(open(p)).get("compute"))
            ref = json.load(open(CR.cand_path(outB, c))); os.remove(CR.cand_path(outB, c))
            lost = mod[0]; os.remove(CR._unit_file(outB, c, lost))
            logs = []; CR.run_remaining(F, outB, workers=1, threads=1, spec_path=spec_path, eligibility=None, log=logs.append, max_candidates=1)
            assert sum("  unit " in x for x in logs) == 1 and any(f"unit {lost}" in x for x in logs), logs
            assert _strip(json.load(open(CR.cand_path(outB, c)))) == _strip(ref)
            assert set(json.load(open(CR.cand_path(outB, c)))["compute"]["units"]) == {CR.MAIN, *mod}
        check("t_resume_per_unit", t_resume_per_unit)

        def t_cache_and_estimate():
            S = CR.spec(spec_path); E = CR.build(F, outB, eligibility=None, log=q)
            f = next(c for c in os.listdir(XC) if c.endswith(".json")); feat = json.load(open(os.path.join(XC, f)))["feature"]
            X = np.load(os.path.join(XC, CR.safe(feat) + ".npy"), mmap_mode="r")
            assert np.array_equal(np.asarray(X), E.X(feat)), "feature cache differs from Experiment.X"     # whole matrix, bit for bit
            E2 = CR.build(F, outB, eligibility=None, log=q); assert CR.attach(E2, feat, XC) and isinstance(E2._X[feat], np.memmap)
            # a cache with other values is refused (sampled rows recomputed)
            bad = os.path.join(d, "xbad"); shutil.copytree(XC, bad); Y = np.load(os.path.join(bad, CR.safe(feat) + ".npy"), mmap_mode="r+")
            Y[:] = Y * 2 + 1; Y.flush(); del Y
            E3 = CR.build(F, outB, eligibility=None, log=q)
            try:
                CR.attach(E3, feat, bad); raise AssertionError("a corrupted cache was accepted")
            except RuntimeError:
                pass
            es = CR.estimate(outB, workers=2, spec_path=spec_path)
            assert es.get("scenarios_h") and all(v > 0 for v in es["scenarios_h"].values()), es
            st = CR.status(outB, spec_path=spec_path); assert st["units_per_candidate"] == 1 + len(st["modern"])
            if FAST:
                miss, step, _ = CR.pending(outB, S, st["modern"]); assert step.startswith("stage 2a") and len(miss) == 2, (step, len(miss))
        check("t_cache_and_estimate", t_cache_and_estimate)

        def t_parity():
            r = CR.parity(F, outB, spec_path=spec_path, eligibility=None, log=q)
            assert r["verdict"] == "identical" and all(v == 0 for v in r["delta_k"].values())
            p = os.path.join(outB, "cpu_parity", CR.safe(r["candidate"]) + ".json"); J = json.load(open(p))
            k = next(iter(J["delta_rate"])); J["delta_rate"][k] = 0.02; J["max_abs_delta_rate"] = 0.02; J["verdict"] = "differs"; json.dump(J, open(p, "w"))
            try:
                CR.parity(F, outB, spec_path=spec_path, eligibility=None, log=q); raise AssertionError("a differing parity record did not stop")
            except CR.ParityStop:
                pass
            os.remove(p)
        check("t_parity", t_parity)

        def t_threshold_audit_and_metrics():
            if FAST:
                assert CO.threshold_audit(outB)["pass"]; return
            E = CR.build(F, outB, eligibility=None, log=q)
            ta = CO.threshold_audit(outB, E); assert ta["pass"] and ta["chosen_reachable_all_folds"], ta["problems"]
            assert all(f["stored_flag_equals_score_ge_t"] for f in ta["chosen_outer_folds"])
            m = CO.day3(E, outB, d2_gates=None, v3_root=V3); c = m["clean_overall"]
            assert c["tp"] + c["fn"] + c["fp"] + c["tn"] == c["n"] and abs(c["accuracy"] - (c["tp"] + c["tn"]) / c["n"]) < 1e-12
            g3 = json.load(open(os.path.join(outB, "gates", "G3.json")))
            assert m["paired_v3_oi"]["tpr_v3F_all_generators"]["k"] == g3["c_oi_pairs_tpr"]["k"]
            assert {s: v["k"] for s, v in m["fpr_per_negative_source_clean"].items()} == {s: v["k"] for s, v in g3["a_fpr_per_source"].items()}
            assert set(m["gates"]) == {f"G{i}" for i in range(9)} and m["gates"]["G5"]["verdict"].startswith("not evaluated")
            assert 0.5 < m["clean_overall"]["roc_auc_mean_of_folds"] <= 1 and os.path.exists(os.path.join(outB, "consolidated", "DAY3_METRICS.md"))
            # a broken threshold record is detected
            p = sorted(os.listdir(os.path.join(outB, "candidates")))[0]; P = os.path.join(outB, "candidates", p); J = json.load(open(P))
            J["main"]["thresholds"][0] += 1.0; json.dump(J, open(P, "w")); assert not CO.threshold_audit(outB)["pass"]
        check("t_threshold_audit_and_metrics", t_threshold_audit_and_metrics)

        def t_stats():
            assert CO.auc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]) == 0.75
            lo, hi = CO.cp_interval(0, 30); assert lo == 0.0 and abs(hi - 0.1157) < 1e-3
            cm = CO.confusion([1, 1, 0, 0, 1], [1, 0, 1, 0, 1]); assert (cm["tp"], cm["fp"], cm["fn"], cm["tn"]) == (2, 1, 1, 1) and abs(cm["f1"] - 2 / 3) < 1e-12
        check("t_stats", t_stats)
    finally:
        VT.SPEC_PATH = old; VC.V2Photo.__init__ = vinit
    ok = sum(v["ok"] for v in RESULTS.values()); print(f"{ok}/{len(RESULTS)} passed")
    json.dump({"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "results": RESULTS},
              open(os.path.join(V3, "eval", "tests_v3_day3_cpu_fast_results.json" if FAST else "tests_v3_day3_cpu_results.json"), "w"), indent=1)
    return ok == len(RESULTS)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
