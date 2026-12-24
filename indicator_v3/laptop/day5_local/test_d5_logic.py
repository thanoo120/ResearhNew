"""Synthetic test of fuse / g6 / report / zip on the REAL row structure with SYNTHETIC global and local scores (no real dev_eval
score is computed or read). Runs in a temporary local folder that is deleted afterwards."""
import os, shutil, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d5local as D
real = D.Cfg(); tmp = os.path.join(real.local, "tmp", "logic_test")
shutil.rmtree(tmp, ignore_errors=True); cfg = D.Cfg(local=tmp, threads=4)
for k in ("eval", "models", "logs"): os.makedirs(cfg.P[k], exist_ok=True)
shutil.copy(os.path.join(real.P["eval"], "rows.npz"), cfg.P["eval"]); shutil.copy(os.path.join(real.P["models"], "global_head.pkl"), cfg.P["models"]); shutil.copy(os.path.join(real.P["models"], "global_head.json"), cfg.P["models"])
R = D.rows(cfg); rng = np.random.default_rng(1); y = R["y"].astype(float); n = len(y)
g = rng.normal(0, 1, n) + 2.2 * y - 0.6 * (R["kind"] == "partial"); np.savez(os.path.join(cfg.P["eval"], "global_scores.npz"), row=R["row"], g=g)
a, b = D.local_mask(R); t0 = time.time()
for i in np.where(a | b)[0]:
    part = R["kind"][i] == "partial"; sc = float(np.clip(rng.beta(2, 5) + 0.35 * part + 0.1 * y[i], 0, 1))
    arr = {"score": np.float64(sc), "side": np.int32(512), "n": np.int32(18)}
    if R["clean"][i]: arr["probs"] = np.clip(rng.random(324) * (0.4 + 0.5 * part), 0, 1).astype(np.float16)
    p = D.unit_path(cfg, R["pipe"][i], R["sha"][i], R["cond"][i])
    if not os.path.exists(p): D.save_unit(cfg, R["pipe"][i], R["sha"][i], R["cond"][i], arr)
print("synthetic units written", round(time.time() - t0), "s"); print(D.status(cfg))
D.jdump({"pass": True, "conditions": {}}, os.path.join(cfg.P["logs"], "parity_precheck.json"))
open(os.path.join(cfg.P["logs"], "score_runs.jsonl"), "w").write('{"stage": "A", "saved": 1, "seconds": 1}\n')
f = D.fuse(cfg); assert f["checks"]["pass"] and f["t_not"] < f["t_detect"]
G = D.g6(cfg); assert set(G["clean_fpr_per_source"]) == set(D.NEG_SOURCES) and G["ece_n"] > 0 and len(G["fpr_source_x_family"]) >= 3 * 8
fams = sorted({k.split("|")[1] for k in G["fpr_source_x_family"]}); print("families", fams)
assert all(v["n"] > 0 for v in G["fpr_source_x_family"].values())
D.report(cfg); D.make_zip(cfg)
print("PASS fuse/g6/report/zip on synthetic scores; chosen", f["chosen"], "G6", G["met"], "pixel F1 n", G["descriptive"]["local_pixel_f1_dev_eval"]["n"],
      "v2", "error" not in G["descriptive"]["v2_bundle_original_operating_point"])
shutil.rmtree(tmp); print("temporary folder removed")
