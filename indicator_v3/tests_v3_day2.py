"""Synthetic tests of the V3 Day-2 data builders (no download, no GPU, no real data). Run:  ..\\.venv\\Scripts\\python.exe tests_v3_day2.py

1 approvals: refuses PENDING items and changed files
2 guard: identifier-only lists readable only by exact name and only from an allowed folder
3 pilot end to end (dry): 360 images = design, strata/editor balance, history matching, planted V2-sealed ids and V2-training
  near-duplicates rejected, seal written, pilot not reopened, pilot folder refused by the guard
4 development end to end (dry, reduced counts): pilot exclusions loaded, roles, prompts unique, smoke report, full run refused without
  CONFIRM_FULL_RUN, G1 and G2 pass, G1 detects planted overlaps and unseen families
5 frozen counts cannot be overridden outside dry mode
6 notebooks (if built): pinned to the package, CONFIRM_FULL_RUN guard present, dev notebook never opens the pilot folder"""
from __future__ import annotations

import io
import json
import os
import shutil
import sys
import tempfile
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import v3data as VD  # noqa: E402
import v3guard  # noqa: E402

RESULTS = {}
QUIET = lambda *a: None


def _v2_traindev(root, synth, near_dup_ids):
    """Synthetic V2 traindev folder: normalised copies of some Open Images TEST synthetic photos (must be rejected as near-duplicates)."""
    from PIL import Image
    d = os.path.join(root, "AAWF_indicator_v2", "traindev_v1", "traindev"); os.makedirs(os.path.join(d, "cf_real"), exist_ok=True)
    with open(os.path.join(d, "manifest.jsonl"), "w", encoding="utf-8") as f:
        for iid in near_dup_ids:
            rgb = VD.normalise(Image.open(io.BytesIO(synth.oi_image(iid)))); rel = f"cf_real/{iid}.png"; b = VD.png_bytes(rgb)
            open(os.path.join(d, rel), "wb").write(b)
            f.write(json.dumps({"file": rel, "sha256": VD._sha(b), "group": f"cf:{iid}", "cell": "cf_real", "generator": None}) + "\n")
        f.write(json.dumps({"file": "missing.png", "group": "cf:x", "generator": "sdxl"}) + "\n")
    return d


def _base(tmp, synth):
    base = os.path.join(tmp, "AAWF_indicator_v3"); os.makedirs(os.path.join(base, "config"), exist_ok=True)
    idx = synth.of_index("test"); z12 = [r for r in idx if r["model"] == "z-image-turbo"][12]
    sealed = {"ids": {"sha256": ["0" * 64], "group": ["oit_te00003", "cgl:syn5"], "row_id": ["ter00010"],
                      "prompt_hash": [VD.v2d()._prompt_hash(z12["prompt"], z12["row_id"])]}}
    json.dump(sealed, open(os.path.join(base, "config", "v2_sealed_exclusions.json"), "w"))
    return base, z12["row_id"]


def _copy_config(dst):
    """Writable copy of config/ (the approved files are read-only on the laptop)."""
    shutil.copytree(os.path.join(HERE, "config"), dst)
    for f in os.listdir(dst):
        os.chmod(os.path.join(dst, f), 0o644)


class _PendingCriteria:
    """Temporary config copy with dev_criteria set back to PENDING (tests the refusal path after the real approval)."""
    def __enter__(self):
        self.tmp = tempfile.mkdtemp(prefix="v3pend_"); _copy_config(os.path.join(self.tmp, "config"))
        a = os.path.join(self.tmp, "config", "approvals_v3.json"); A = json.load(open(a, encoding="utf-8"))
        A["items"]["dev_criteria"]["status"] = "PENDING"; json.dump(A, open(a, "w", encoding="utf-8"))
        self.old = (VD.V3, VD.CFG); VD.V3, VD.CFG = self.tmp, os.path.join(self.tmp, "config")
        return self

    def __exit__(self, *e):
        VD.V3, VD.CFG = self.old; shutil.rmtree(self.tmp, ignore_errors=True)


def t_approvals():
    r = VD.require("pilot_design", "dataset_rules", "dev_criteria")
    A = json.load(open(os.path.join(HERE, "config", "approvals_v3.json"), encoding="utf-8"))["items"]
    assert all(A[k]["status"] == "APPROVED" and A[k].get("approved_on") == "2026-12-14" for k in ("pilot_design", "dataset_rules", "dev_criteria")), A
    assert all(A[k]["status"] == "APPROVED" for k in A), A          # Day-3 items (day3_spec, criteria_amendment_A1) approved 2026-12-16
    with _PendingCriteria():
        try:
            VD.require("dev_criteria"); raise AssertionError("PENDING criteria accepted")
        except PermissionError as e:
            assert "PENDING" in str(e)
    with tempfile.TemporaryDirectory() as tmp:          # a changed approved file is refused
        _copy_config(os.path.join(tmp, "config"))
        p = os.path.join(tmp, "config", "v3_dataset_rules.json"); os.chmod(p, 0o644); open(p, "a").write(" ")
        old = (VD.V3, VD.CFG); VD.V3, VD.CFG = tmp, os.path.join(tmp, "config")
        try:
            VD.require("pilot_design")
            try:
                VD.require("dataset_rules"); raise AssertionError("changed rules accepted")
            except PermissionError as e:
                assert "differs from the approved" in str(e)
        finally:
            VD.V3, VD.CFG = old
    for k in ("dev_criteria",):
        with tempfile.TemporaryDirectory() as tmp:
            _copy_config(os.path.join(tmp, "config"))
            p = os.path.join(tmp, "config", "v3_dev_criteria.json"); os.chmod(p, 0o644); open(p, "a").write(" ")
            old = (VD.V3, VD.CFG); VD.V3, VD.CFG = tmp, os.path.join(tmp, "config")
            try:
                VD.require(k); raise AssertionError("changed criteria accepted")
            except PermissionError as e:
                assert "differs from the approved" in str(e)
            finally:
                VD.V3, VD.CFG = old
    return "all three APPROVED 2026-12-14 (" + ", ".join(v.split()[1] for v in r.values()) + "); PENDING and changed files refused"


def t_guard_id_lists():
    with tempfile.TemporaryDirectory() as tmp:
        ok = os.path.join(tmp, "config"); bad = os.path.join(tmp, "sealed_v2"); os.makedirs(ok); os.makedirs(bad)
        for d in (ok, bad):
            json.dump({"ids": {}}, open(os.path.join(d, "v2_sealed_exclusions.json"), "w")); json.dump({}, open(os.path.join(d, "other.json"), "w"))
        assert v3guard.read_id_list(os.path.join(ok, "v2_sealed_exclusions.json")) == {"ids": {}}
        assert v3guard.reason(os.path.join(ok, "v2_sealed_exclusions.json"))            # still refused for ordinary reads
        for p in (os.path.join(ok, "other.json"), os.path.join(bad, "v2_sealed_exclusions.json")):
            try:
                v3guard.read_id_list(p); raise AssertionError(f"read {p}")
            except PermissionError:
                pass
    return "exact names only; refused folders refused"


def t_pilot_and_dev():
    from PIL import Image
    synth = VD.Synth(); tmp = tempfile.mkdtemp(prefix="v3day2_")
    try:
        base, banned_row = _base(tmp, synth)
        near = [f"te{i:05d}" for i in range(0, 50)]; v2td = _v2_traindev(tmp, synth, near)
        cache = os.path.join(tmp, "cache"); t0 = time.time()
        P = VD.Pilot(base, v2_traindev=v2td, local_cache=cache, dry=True, log=QUIET, synth=synth)
        P.access(); P.audit_openfake(); P.sources(); P.prompts_and_pa(); P.graphic_sources(); P.gpu(); P.pf_unseen()
        v = P.verify(); assert v["pass"], v["problems"]
        real_indep = VD.pilot_independence
        VD.pilot_independence = lambda *a, **k: {"counts": {"v2_traindev_phash_le_8": 1}, "pass": False}
        try:
            P.seal(package_sha="test"); raise AssertionError("seal accepted a failed independence check")
        except RuntimeError as e:
            assert "independence" in str(e)
        finally:
            VD.pilot_independence = real_indep
        assert not os.path.exists(os.path.join(base, "config", "v3_pilot_exclusions.json")) and not os.path.exists(os.path.join(base, "day2_pilot_record.json"))
        rec = P.seal(package_sha="test")
        assert rec["independence"]["pass"] and rec["independence"]["v2_traindev_checked"], rec["independence"]
        assert rec["images"] == 360 and rec["counts"]["PA"]["authentic"] == 120, rec["counts"]
        S = VD._jsonl(P.src); chosen = {s["image_id"] for s in S}; rows = list(P.store.rows.values())
        assert "te00003" not in chosen, "V2 sealed Open Images source selected"
        assert not (chosen & set(near)), "V2 training near-duplicate selected"
        rej = {}
        for t in ("PP", "PA", "PF"):
            for k, n in json.load(open(os.path.join(P.out, f"selection_stats_{t}.json")))["rejected"].items():
                rej[k] = rej.get(k, 0) + n
        assert rej.get("phash_near_duplicate", 0) + rej.get("source_id_listed", 0) > 0, rej
        assert not any(r.get("row_id") in (banned_row, "ter00010") for r in rows), "V2 sealed OpenFake row used"
        assert not any(r["group"] == "cgl:syn5" for r in rows), "V2 sealed graphic used"
        for ed in ("sdxl", "kandinsky"):
            for st in ("medium", "large"):
                assert sum(r["cell"] == "PP" and r["subgroup"] == ed and r["stratum"] == st for r in rows) == 15
        for g in ("sdxl", "flux_schnell"):
            pts = [r["prompt_type"] for r in rows if r["cell"] == "PF_seen" and r["subgroup"] == g]
            assert len(pts) == 30 and pts.count("label") == 15, pts
        f = next(r for r in rows if r["cell"] == "PF_seen"); src = next(s for s in S if s["group"] == f["group"])
        A = Image.open(os.path.join(P.img_dir, src["orig_file"])); F = Image.open(os.path.join(P.store.root, f["orig_file"]))
        assert F.size == A.size and F.format == "JPEG" and [list(x) for x in F.quantization.values()] == [list(x) for x in A.quantization.values()]
        pp = next(r for r in rows if r["cell"] == "PP"); assert 0.05 <= pp["ai_area_512"] <= 0.36, pp["ai_area_512"]
        assert os.path.exists(os.path.join(base, VD.PILOT_DIR, "PILOT_SEALED.json"))
        assert v3guard.reason(os.path.join(base, VD.PILOT_DIR, "store", "manifest.jsonl"))
        try:
            VD.Pilot(base, v2_traindev=v2td, local_cache=cache, dry=True, log=QUIET, synth=synth); raise AssertionError("sealed pilot reopened")
        except PermissionError:
            pass
        t_pilot = round(time.time() - t0, 1)
        # ---------------- development
        ov = {"pairs": 60, "partial": 40, "openfake": 40}
        D = VD.Dev(base, v2_traindev=v2td, local_cache=cache, dry=True, overrides=ov, log=QUIET, synth=synth)
        assert D.gate_counts["v3_pilot"]["sha256"] > 0
        plan = D.access(); assert plan["per_generator"] == 12 and len(plan["pair_generators"]) == 5
        D.sources(); c = D.prompts(); assert c["assignments"] == 60 and c["A_reenc"] == 40, c
        st = D.openfake(); assert st["reals"] == 40 and st["fakes"] == 40, st
        sm = D.smoke(n=2, cu_per_hour=5.0)
        for k in ("generation_gpu_hours_remaining", "storage_gb_projected_total", "compute_units_projected", "within_1_5x_plan"):
            assert k in sm, k
        try:
            D.full(confirm=False); raise AssertionError("full run without confirmation")
        except PermissionError:
            pass
        D.full(confirm=True)
        rows = list(D.store.rows.values()); cnt = {}
        for r in rows:
            cnt[r["cell"]] = cnt.get(r["cell"], 0) + 1
        assert cnt.get("F") == 60 and cnt.get("P") == 40 and cnt.get("of_fake") == 40, cnt
        ph = [r["prompt_hash"] for r in rows if r["cell"] == "F"]
        cap = [r["prompt_hash"] for r in rows if r["cell"] == "F" and r["prompt_type"] == "caption"]; assert len(set(cap)) == len(cap), "duplicate captions"
        assert sum(r["prompt_type"] == "label" for r in rows if r["cell"] == "F") == 30, "label/caption balance"
        pilot_ex = v3guard.read_id_list(os.path.join(base, "config", "v3_pilot_exclusions.json"))
        assert not ({f"v3prompt:{h}" for h in ph} & set(pilot_ex["prompt_ids"])), "pilot prompt reused"
        assert all(r.get("role") in ("train", "calibration", "dev_eval") for r in rows), "row without role"
        of = next(r for r in rows if r["cell"] == "of_fake"); real = D.store.rows[of["history_pair"]]
        assert of["orig_size"] == real["orig_size"] and of["jpeg_quality"] == real["jpeg_quality"]
        with _PendingCriteria():
            try:
                D.gates(); raise AssertionError("gates ran with PENDING criteria")
            except PermissionError:
                pass
        before = json.dumps(D.store.rows, sort_keys=True, default=str)
        assert D.gates() == {"G1": True, "G2": True} and os.path.exists(os.path.join(D.out, "gates", "G2.json"))
        g1 = VD.gate_g1(D); g2 = VD.gate_g2(D)
        assert json.dumps(D.store.rows, sort_keys=True, default=str) == before, "a gate changed stored rows"
        assert not any(c in before for c in ("positive_control", "planted")), "control value leaked into data rows"
        assert g1["pass"], g1["failures"]
        assert g2["pass"], {k: (v["auc"], v.get("positive_control")) for k, v in g2["probe"].items()}
        bad = dict(next(r for r in rows if r["cell"] == "F")); bad.update({"key": "F/planted", "group": "oi:planted", "orig_sha256": pilot_ex["sha256"][0]})
        D.store.rows["F/planted"] = bad; D.v2reg = {**(D.v2reg or {}), "generators": {"kandinsky-2.2": 3}}
        assert all(g1["checks"][k] == 0 for k in g1["checks"] if k.startswith("pilot_vs_")) and len([k for k in g1["checks"] if k.startswith("pilot_vs_")]) == 8
        # G2: a planted file-property shortcut (all F saved at one JPEG quality, all A at another) must fail
        saved = {k: dict(r) for k, r in D.store.rows.items()}
        for r in D.store.rows.values():
            if r["cell"] in ("A", "F"):
                r["jpeg_quality"] = 95 if r["cell"] == "F" else 70
        g2s = VD.gate_g2(D); assert not g2s["probe"]["oi_pairs"]["pass"] and not g2s["pass"], g2s["probe"]["oi_pairs"]
        D.store.rows.clear(); D.store.rows.update(saved)
        g1b = VD.gate_g1(D); assert not g1b["pass"] and g1b["checks"]["pilot_sha256"] >= 1 and g1b["checks"]["unseen_family_rows_v2_traindev"] == 3, g1b["checks"]
        del D.store.rows["F/planted"]
        s = D.summary(package_sha="test"); assert s["images"] == len(D.store.rows)
        return f"pilot 360 sealed ({t_pilot} s); dev {cnt}; G1 pass, planted overlaps detected; planted file-property shortcut fails G2; G2 (AUC, control) " +                str({k: (v["auc"], v["positive_control"]) for k, v in g2["probe"].items()})
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def t_criteria_clarifications():
    """Owner clarifications of 2026-12-14 (criteria draft 4): G2 direction, G6 interval / allowance / ECE, G1 part B, criteria text."""
    from scipy.stats import binom
    # G2: direction-independent
    assert VD.g2_decision(0.125) == (0.875, False) and VD.g2_decision(0.5) == (0.5, True) and VD.g2_decision(0.41)[1] and not VD.g2_decision(0.39)[1]
    assert VD.g2_decision(0.61)[1] is False and VD.g2_decision(None) == (None, False)
    r = np.random.default_rng(0); y = np.r_[np.zeros(20), np.ones(20)]; X = r.normal(size=(40, 7)); X[:, 5] = np.where(y == 1, 95, 70)
    assert VD._grouped_auc(X, y, np.arange(40)) == 0.5          # documents the insensitivity the positive control guards against
    # G6: Clopper-Pearson upper bound solves P(X <= k | n, u) = 0.025; allowances from sample sizes
    for k, n in [(0, 36), (5, 120), (23, 470), (7, 149)]:
        u = VD.cp_upper(k, n); assert abs(binom.cdf(k, n, u) - 0.025) < 1e-6, (k, n, u)
    assert VD.cp_upper(5, 5) == 1.0
    allow = {n: VD.g6_allowed_fp(n) for n in (35, 36, 60, 120, 127, 149, 470)}
    assert allow == {35: None, 36: 0, 60: 1, 120: 5, 127: 6, 149: 7, 470: 23}, allow
    # ECE: 10 equal-width bins, right-closed, p = 0 in the first bin
    assert VD.ece([0.3] * 10, [1] * 3 + [0] * 7) < 1e-12
    assert abs(VD.ece([0.9] * 4, [0] * 4) - 0.9) < 1e-12
    assert abs(VD.ece([0.1, 0.1, 0.10001, 0.10001], [0, 0, 1, 1]) - (0.5 * 0.1 + 0.5 * (1 - 0.10001))) < 1e-9      # 0.1 -> bin 0, 0.10001 -> bin 1
    assert abs(VD.ece([0.0, 1.0], [0, 1])) < 1e-12
    # G1 part B: pilot vs V1 / V2 development / V2 sealed, each kind of overlap detected
    tmp = tempfile.mkdtemp(prefix="v3crit_")
    try:
        os.makedirs(os.path.join(tmp, "config"))
        json.dump({"ids": {"sha256": ["c" * 64], "group": ["oit_sealed1"]}}, open(os.path.join(tmp, "config", "v2_sealed_exclusions.json"), "w"))
        t = json.load(open(os.path.join(VD.CFG, "v2_test_exclusions.json")))
        v1sha = next(iter(t["excluded_sha256"])); v1id = next(iter(t["excluded_source_ids"]))
        ph0 = "0" * 64; ph_near = "1" * 5 + "0" * 59; ph_far = "1" * 32 + "0" * 32
        clean = {"sha256": ["a" * 64], "source_ids": ["openimages:fresh1"], "prompt_ids": ["v3prompt:x"], "phash": [ph_far]}
        reg = {"ids": ["openimages:v2dev1"], "sha256": ["b" * 64], "phash": [ph0]}
        r = VD.pilot_independence(clean, tmp, reg); assert r["pass"], r["counts"]
        cases = {"v1_and_external_sha256": {"sha256": [v1sha]}, "v1_and_external_ids": {"source_ids": [v1id]},
                 "v2_traindev_sha256": {"sha256": ["b" * 64]}, "v2_traindev_ids": {"source_ids": ["openimages:v2dev1"]},
                 "v2_traindev_phash_le_8": {"phash": [ph_near]}, "v2_sealed_sha256": {"sha256": ["c" * 64]}, "v2_sealed_ids": {"source_ids": ["openimages:sealed1"]}}
        for key, patch in cases.items():
            r = VD.pilot_independence({**clean, **patch}, tmp, reg); assert not r["pass"] and r["counts"][key] >= 1, (key, r["counts"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    # criteria text carries every clarification
    C = json.load(open(os.path.join(VD.CFG, "v3_dev_criteria.json"), encoding="utf-8")); G = {g["id"]: g for g in C["gates"]}
    assert "max(AUC, 1 - AUC)" in G["G2"]["criterion"] and "positive control" in G["G2"]["criterion"] and "does NOT establish" in G["G2"]["limitation"]
    assert "e_v2_original_operating_point" in G["G3"]["calculation"] and "never modified" in G["G3"]["calculation"]["d_improvement"]
    assert "CLEAN inner-validation" in G["G4"]["threshold_note"]
    assert "Clopper-Pearson" in G["G6"]["calculation"] and "10 equal-width bins" in G["G6"]["calculation"] and "DEV_EVAL" in G["G6"]["calculation"]
    assert set(C["mandatory_sources"]) >= {"G1", "G2", "G3", "G4", "G5", "G6"} and "never removes it from evaluation" in C["community_forensics_rule"]
    return "G2 inverted 0.125 fails; CP bound exact; allowed fp 36->0, 120->5, 127->6, 149->7, 470->23 (n<36 not evaluable); ECE bins; G1 part B detects 7 overlap kinds; criteria text complete"


def t_overrides_refused():
    try:
        VD.Dev("/nonexistent", dry=False, overrides={"pairs": 5}); raise AssertionError("override accepted")
    except PermissionError:
        return "refused outside dry mode"


def t_notebooks():
    nbs = {n: os.path.join(HERE, "colab", n) for n in ("V3_Day2_Pilot.ipynb", "V3_Day2_DevData.ipynb")}
    if not all(os.path.exists(p) for p in nbs.values()):
        return "SKIPPED (notebooks not built yet)"
    # since Day 3 the Day-2 notebooks stay pinned to the package that ran Day 2 (colab/dist/frozen_day2_25cb5b3d/), not the current one
    fz = os.path.join(HERE, "colab", "dist", "frozen_day2_25cb5b3d", "PACKAGE_SHA256.json")
    pk = json.load(open(fz if os.path.exists(fz) else os.path.join(HERE, "colab", "dist", "PACKAGE_SHA256.json")))["package_sha256"]
    for n, p in nbs.items():
        src = "".join("".join(c["source"]) for c in json.load(open(p, encoding="utf-8"))["cells"])
        assert pk in src, f"{n} not pinned to the package"
    dev = "".join("".join(c["source"]) for c in json.load(open(nbs["V3_Day2_DevData.ipynb"], encoding="utf-8"))["cells"] if c["cell_type"] == "code")
    assert "CONFIRM_FULL_RUN = False" in dev and "D.full(confirm=CONFIRM_FULL_RUN)" in dev
    assert "v3_pilot_sealed" not in dev, "development notebook names the pilot folder"
    return f"both pinned to {pk[:12]}; CONFIRM_FULL_RUN guard present; dev notebook never names the pilot folder"


TESTS = [t_approvals, t_guard_id_lists, t_criteria_clarifications, t_pilot_and_dev, t_overrides_refused, t_notebooks]

if __name__ == "__main__":
    ok = True
    for t in TESTS:
        t0 = time.time()
        try:
            msg = t(); RESULTS[t.__name__] = {"pass": True, "detail": msg, "s": round(time.time() - t0, 1)}; print(f"PASS {t.__name__}: {msg}")
        except Exception as e:  # noqa: BLE001
            ok = False; RESULTS[t.__name__] = {"pass": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}")
    os.makedirs(os.path.join(HERE, "eval"), exist_ok=True)
    json.dump({"run": time.strftime("%Y-%m-%dT%H:%M:%S"), "results": RESULTS}, open(os.path.join(HERE, "eval", "tests_v3_day2_results.json"), "w"), indent=1)
    print(f"{sum(r['pass'] for r in RESULTS.values())}/{len(RESULTS)} passed")
    sys.exit(0 if ok else 1)
