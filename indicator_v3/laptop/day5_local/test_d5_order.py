"""D5-001 regression test: execution order and row filtering, on the REAL row structure and image sizes with SYNTHETIC scores (no real score
is read). The earlier test_d5_logic.py wrote stage A and stage B before calling fuse, so it could not see that fuse needed stage B.
Here the stages arrive in the order of the real run. Works in its own temporary folder, removed at the end."""
import os, shutil, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import d5local as D

real = D.Cfg(); os.makedirs(real.P["tmp"], exist_ok=True); tmp = tempfile.mkdtemp(prefix="order_test_", dir=real.P["tmp"]); cfg = D.Cfg(local=tmp, threads=4)
quiet = lambda *a: None  # noqa: E731


def refused(f, text):
    try:
        f()
    except RuntimeError as e:
        assert text in str(e), f"wrong refusal: {e}"; print("  refused as required:", str(e)[:150]); return
    raise AssertionError(f"not refused (expected '{text}')")


try:
    for k in ("eval", "models", "logs"):
        os.makedirs(cfg.P[k], exist_ok=True)
    shutil.copy(os.path.join(real.P["eval"], "rows.npz"), cfg.P["eval"])
    for n in ("global_head.pkl", "global_head.json"):
        shutil.copy(os.path.join(real.P["models"], n), cfg.P["models"])
    R = D.rows(cfg); rng = np.random.default_rng(1); y = R["y"].astype(float); N = len(y); S = D.jload(os.path.join(real.P["logs"], "sizes.json"))
    g = rng.normal(0, 1, N) + 2.2 * y - 0.6 * (R["kind"] == "partial"); gp = os.path.join(cfg.P["eval"], "global_scores.npz"); np.savez(gp, row=R["row"], g=g)
    a, b = D.local_mask(R); part = R["kind"] == "partial"; sc = np.clip(rng.beta(2, 5, N) + 0.35 * part + 0.1 * y, 0, 1)

    def write(i, value=None):
        s = S[f"{R['pipe'][i]}|{R['sha'][i]}"]; n = D.D4.n_cells_side(s); v = sc[i] if value is None else value
        arr = {"score": np.float64(v), "side": np.int32(s), "n": np.int32(n)}
        if R["clean"][i]:
            arr["probs"] = np.full(n * n, 0.6 if part[i] else 0.2, np.float16)
        D.save_unit(cfg, R["pipe"][i], R["sha"][i], R["cond"][i], arr)

    def write_all(idx):
        u = {(R["pipe"][i], R["sha"][i], R["cond"][i]): i for i in idx}
        with ThreadPoolExecutor(6) as ex:
            list(ex.map(write, u.values()))
    path = lambda i: D.unit_path(cfg, R["pipe"][i], R["sha"][i], R["cond"][i])  # noqa: E731
    t0 = time.time(); A, B = np.where(a)[0], np.where(b)[0]; m = D.fusion_mask(R)

    print("1. nothing scored: fuse refuses"); refused(lambda: D.fuse(cfg, quiet), "incomplete")
    print("2. ONLY stage A on disk: fuse works (the D5-001 failure) and reads calibration clean rows only")
    write_all(A); assert D.status(cfg)["B"]["verified"] == 0
    read = []; orig = D.local_scores
    D.local_scores = lambda c, r, mask: (read.append(np.asarray(mask).copy()), orig(c, r, mask))[1]
    F1 = D.fuse(cfg); D.local_scores = orig
    assert len(read) == 1 and np.array_equal(read[0], m) and set(R["role"][read[0]]) == {"calibration"} and set(R["cond"][read[0]]) == {"clean"}
    l = D.local_scores(cfg, R, m); assert np.isfinite(l[m]).all() and np.isnan(l[~m]).all() and np.array_equal(l[m], sc[m])
    assert F1["rows"] == int(m.sum())
    print("3. dev_eval global scores changed completely: fusion is identical")
    g2 = g.copy(); g2[R["role"] == "dev_eval"] = 1e3; np.savez(gp, row=R["row"], g=g2); F2 = D.fuse(cfg, quiet); np.savez(gp, row=R["row"], g=g)
    assert all(F1[k] == F2[k] for k in ("chosen", "t_detect", "t_not", "t_partial", "t_full", "candidates")); D.fuse(cfg, quiet)
    D.jdump({"pass": True, "conditions": {}}, os.path.join(cfg.P["logs"], "parity_precheck.json"))
    G6 = os.path.join(cfg.P["eval"], "G6.json"); no = lambda: not os.path.exists(G6)  # noqa: E731
    print("4. G6 refuses: stage B absent / one unit missing / one NaN / one truncated / one foreign identity")
    refused(lambda: D.g6(cfg, quiet), "incomplete"); assert no()
    write_all(B); j = B[len(B) // 2]
    os.remove(path(j)); refused(lambda: D.g6(cfg, quiet), "incomplete"); assert no()
    refused(lambda: write(j, np.nan), "does not verify"); refused(lambda: D.g6(cfg, quiet), "incomplete"); assert no()
    open(path(j), "wb").write(b"PK"); refused(lambda: D.g6(cfg, quiet), "incomplete")
    dv = (R["role"] == "dev_eval") & (a | b); refused(lambda: D.local_scores(cfg, R, dv), "nothing loaded")
    shutil.copy(path(B[0]), path(j)); refused(lambda: D.g6(cfg, quiet), "incomplete"); assert no(); os.remove(path(j)); write(j)
    print("5. rows table without one condition of one image: refused")
    keep = np.ones(N, bool); keep[j] = False; refused(lambda: D.require_g6_coverage({k: v[keep] for k, v in R.items()}), "G6 rows incomplete")
    refused(lambda: D.local_scores(cfg, R, ~(a | b)), "no local score in the approved spec")
    print("6. parity / fusion gates")
    pp = os.path.join(cfg.P["logs"], "parity_precheck.json"); D.jdump({"pass": False, "failing": ["x"]}, pp); refused(lambda: D.g6(cfg, quiet), "parity")
    D.jdump({"pass": True, "conditions": {}}, pp); fp = os.path.join(cfg.P["models"], "fusion.pkl"); os.rename(fp, fp + ".x")
    refused(lambda: D.g6(cfg, quiet), "not fitted"); os.rename(fp + ".x", fp); assert no()
    print("7. everything verified: G6, report, zip"); open(os.path.join(cfg.P["logs"], "score_runs.jsonl"), "w").write('{"stage": "A", "saved": 1, "seconds": 1}\n')
    G = D.g6(cfg); fam = G["fpr_source_x_family"]
    neg = b & ~R["dup"]; assert sum(v["n"] for k, v in fam.items() if not k.endswith("|clean")) == int(neg.sum())
    assert set(G["clean_fpr_per_source"]) == set(D.NEG_SOURCES) and G["ece_n"] == int(((R["role"] == "dev_eval") & a & ~R["dup"]).sum())
    assert G["descriptive"]["local_pixel_f1_dev_eval"]["n"] > 0 and "error" not in G["descriptive"]["v2_bundle_original_operating_point"]
    D.report(cfg); D.make_zip(cfg); print(f"PASS all D5-001 checks in {time.time() - t0:.0f} s ({int(m.sum())} fusion rows, {int(neg.sum())} degraded G6 rows)")
finally:
    shutil.rmtree(tmp)
