"""Synthetic end-to-end test of the local Windows runner (no real data, no GPU), ~5-8 min.

A fake 'My Drive' holds synthetic feature folders, a 'GPU' stage-1 grid computed by the shipped trainer and a partly finished
'Colab CPU' candidate (some units saved). Then: Colab-side transfer zip + manifest -> import (sha256) -> verify -> parity
(GPU + Colab units) -> benchmark -> run (remaining + final + consolidate + zip) -> resume after a lost unit.
Reference: the shipped trainer's own in-process VT.run on the same data; candidates, selection, G3, G4 must be identical.
    ..\\..\\..\\.venv\\Scripts\\python.exe -X utf8 test_d3local.py"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ["CUDA_VISIBLE_DEVICES"] = ""


def main():
    import d3local as D
    import colab_make_transfer as TM
    root = os.path.join(tempfile.gettempdir(), "aawf_d3local_test"); shutil.rmtree(root, ignore_errors=True); os.makedirs(root)
    real_pkg = D.Cfg().P["pkg"]
    cfg = D.Cfg(local=os.path.join(root, "local"), production=False, eligibility=None, preflight_expected=None, v2_bundle=None, pkg=real_pkg)
    os.makedirs(cfg.local)
    VT, CR, G = D.activate(cfg)
    import numpy as np
    from threadpoolctl import threadpool_limits
    import torch
    sys.path.insert(0, real_pkg)
    import tests_v3_day3 as T3
    _tp = threadpool_limits(1); torch.set_num_threads(1)
    q = lambda *a: None  # noqa: E731
    t0 = time.time()
    # --- synthetic 'My Drive'
    drive = os.path.join(root, "My Drive"); v2 = os.path.join(drive, "AAWF_indicator_v2"); v3 = os.path.join(drive, "AAWF_indicator_v3")
    gen = os.path.join(root, "gen"); os.makedirs(gen)
    F = T3.synth_folders(gen, 0.6); b = T3.synth_bundle(gen); spec_path = T3.small_spec(gen)
    cfg.spec_path = spec_path; VT.SPEC_PATH = spec_path
    _, sha = VT.load_spec(spec_path)
    TM.FEATURES = [("v2_traindev_v1", "V2", "features/traindev_v1"), ("v2ext_traindev_v1", "V3", "day3/features/v2ext_traindev_v1"),
                   ("v3_dev", "V3", "day3/features/v3_dev")]
    for (name, base, rel), src in zip(TM.FEATURES, F):
        dst = os.path.join(v2 if base == "V2" else v3, *rel.split("/")); shutil.copytree(src, dst)
        if base == "V3":
            json.dump({"synthetic": True}, open(os.path.join(dst, "run_info.json"), "w"))
    shutil.copytree(b, os.path.join(v2, "models", "v2_bundle"))
    d3 = os.path.join(v3, "day3"); os.makedirs(os.path.join(d3, "preflight"))
    json.dump({"pass": True, "total_rows": 0}, open(os.path.join(d3, "preflight", "preflight.json"), "w"))
    json.dump({"confirmations": {"synthetic": True}}, open(os.path.join(d3, "preflight", "e1_prefit_confirmations.json"), "w"))
    json.dump({"spec_sha256": sha, "approved": True, "at": "test"}, open(os.path.join(d3, "day3_spec_approval.json"), "w"))
    dF = [os.path.join(v2 if base == "V2" else v3, *rel.split("/")) for name, base, rel in TM.FEATURES]
    # staged names (the trainer derives identities from folder names): the 'Colab' runs use the staged copies, as cell 6
    stage = os.path.join(root, "stage"); SF = []
    for (name, _, _), src in zip(TM.FEATURES, dF):
        shutil.copytree(src, os.path.join(stage, name)); SF.append(os.path.join(stage, name))
    out_c = os.path.join(d3, "train")
    VT.run(SF, out_c, stages=("families", "stage1"), approval_base=d3, log=q, preflight_expected=None, eligibility=None)
    # the 'GPU' session computed only the 4-candidate grid: remove the combined candidates it also made (stage1 includes them)
    S = CR.spec(spec_path); grid = {VT.cand(f, "lr", C)["name"] for f in S["selection"]["stage1_features"] for C in S["selection"]["lr_C"]}
    for f in os.listdir(os.path.join(out_c, "candidates")):
        if json.load(open(os.path.join(out_c, "candidates", f)))["candidate"]["name"] not in grid:
            os.remove(os.path.join(out_c, "candidates", f))
    os.remove(os.path.join(out_c, "selection.json"))
    # 'Colab CPU': one candidate partly done (3 units kept)
    CR.run_remaining(SF, out_c, approval_base=d3, workers=2, threads=1, spec_path=spec_path, eligibility=None, log=q, max_candidates=1)
    made = [f for f in os.listdir(os.path.join(out_c, "candidates")) if json.load(open(os.path.join(out_c, "candidates", f))).get("compute")]
    assert len(made) == 1
    cname = json.load(open(os.path.join(out_c, "candidates", made[0])))["candidate"]["name"]; os.remove(os.path.join(out_c, "candidates", made[0]))
    ud = os.path.join(out_c, "cpu_units", CR.safe(cname)); keep = sorted(os.listdir(ud))[:3]
    for f in os.listdir(ud):
        if f not in keep:
            os.remove(os.path.join(ud, f))
    print(f"fixture ready ({time.time() - t0:.0f} s): 4 GPU grid candidates + {len(keep)} Colab units of {cname}")
    # --- Colab-side transfer, then local import
    argv = sys.argv; sys.argv = ["x", "--zip", "--drive", drive, "--pkg", real_pkg]
    try:
        TM.main()
    finally:
        sys.argv = argv
    z = os.path.join(v3, "local_transfer", "aawf_day3_local_transfer.zip")
    try:
        D._safe_rel("../evil.py"); raise AssertionError("path traversal accepted")
    except ValueError:
        pass
    rep = D.import_files(cfg, zip_path=z, log=q); assert rep["copied"] > 20 and not rep["errors"], rep
    assert os.path.exists(os.path.join(cfg.P["orig"], "colab_train_state.zip"))
    rep2 = D.import_files(cfg, zip_path=z, log=q); assert rep2["copied"] == 0, rep2              # idempotent
    print("PASS transfer + import (sha256)")
    # --- verify, parity, benchmark
    V = D.verify(cfg, print); assert V["pass"], V["checks"]
    assert V["info"]["saved_units"]["colab"] == 3
    P = D.parity(cfg, print); assert P["pass"] and P["colab_units_compared"] == 1, P
    assert all(r["verdict"] == "identical" for r in P["records"]), P
    B = D.benchmark(cfg, (1, 2), fits_per_worker=1, log=print); assert B["recommended_workers"] in (1, 2)
    print("PASS verify + parity + benchmark")
    # --- run everything locally, then compare with the trainer's own in-process run on the same staged data
    D.run(cfg, workers=2, log=print)
    out = cfg.P["out"]; assert os.path.exists(os.path.join(cfg.P["results"], "day3_results.zip"))
    outA = os.path.join(root, "A", "train"); os.makedirs(outA); shutil.copy(os.path.join(d3, "day3_spec_approval.json"), os.path.dirname(outA))
    VT.run(SF, outA, stages=("families", "stage1", "stage2", "final", "probes"), approval_base=os.path.dirname(outA), log=q,
           preflight_expected=None, eligibility=None)
    strip = lambda r: {k: v for k, v in r.items() if k not in ("seconds", "compute")}  # noqa: E731
    A = sorted(os.listdir(os.path.join(outA, "candidates"))); Bc = sorted(os.listdir(os.path.join(out, "candidates"))); assert A == Bc, (A, Bc)
    for f in A:
        assert strip(json.load(open(os.path.join(outA, "candidates", f)))) == strip(json.load(open(os.path.join(out, "candidates", f)))), f
    for f in ("selection.json", "gates/G3.json", "gates/G4.json", "probes.json"):
        assert json.load(open(os.path.join(outA, f))) == json.load(open(os.path.join(out, f))), f
    za, zb = np.load(os.path.join(outA, "chosen_outer_scores.npz")), np.load(os.path.join(out, "chosen_outer_scores.npz"))
    assert all(np.array_equal(za[k], zb[k]) for k in za.files)
    print("PASS local run == trainer in-process (candidates, selection, G3, G4, probes, outer scores)")
    up = json.load(open(os.path.join(cfg.P["results"], "day3_public", "local_run", "unit_provenance.json")))
    assert len(up["colab"]) == 3 and len(up["laptop"]) > 3
    # --- resume: lose one laptop unit and its candidate -> only that unit is recomputed
    lap = [p for p, s in D.unit_files(cfg).items() if s == "laptop" and os.path.basename(p) != "__main__.json" and not os.path.basename(p).startswith("__")]
    r = json.load(open(lap[0])); c = r["candidate"]; ref = strip(json.load(open(CR.cand_path(out, c))))
    os.remove(lap[0]); os.remove(CR.cand_path(out, c)); logs = []
    D.run(cfg, workers=1, phases=("remaining",), log=logs.append)
    assert sum("  unit " in x for x in logs) == 1, logs
    assert strip(json.load(open(CR.cand_path(out, c)))) == ref
    st = D.status(cfg, print); assert not st["runner_alive"]
    print(f"PASS resume after a lost unit; ALL PASSED ({time.time() - t0:.0f} s)")
    return True


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
