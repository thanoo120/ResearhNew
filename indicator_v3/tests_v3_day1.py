"""V3 Day 1 tests (CPU, synthetic data only; no real image or feature is read).

  python tests_v3_day1.py      -> results in eval/tests_v3_day1_results.json
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
RESULTS = {}


def test(fn):
    try:
        fn(); RESULTS[fn.__name__] = "PASS"
    except Exception:  # noqa: BLE001
        RESULTS[fn.__name__] = "FAIL: " + traceback.format_exc()[-800:]
    return fn


def make_v2base(root, rng):
    """Synthetic V2 base: two feature folders in the V2 run_extract format, global_oof, plus sealed/eval folders that must be refused."""
    from processing.conditions import K_TRAIN, K_UNK
    conds = list(K_TRAIN) + list(K_UNK)
    cells = [("cf_real", 0, "photo", None, "landscapeshq"), ("cf_real", 0, "photo", None, "ffhq"), ("cf_fake", 1, "photo", "stylegan2", None),
             ("cf_fake", 1, "photo", "sdxl", None), ("of_real", 0, "photo", None, "laion"), ("of_fake", 1, "photo", "flux.1-dev", None),
             ("v1_A", 0, "photo", None, None), ("v1_N", 0, "photo", None, None), ("v1_P", 1, "photo", "sd2-inpaint", None),
             ("v1_F", 1, "photo", "sdxl", None), ("H", 0, "graphic", None, None), ("G", 1, "graphic", "pixart_sigma", None)]
    allidx = []
    for fi, folder in enumerate(["traindev_v1", "v1_250src"]):
        d = os.path.join(root, "features", folder); os.makedirs(d)
        idx = []; n_img = 0
        for ci, (cell, y, dom, gen, rs) in enumerate(cells):
            for k in range(14 if cell != "v1_F" else 6):
                g = f"{folder}:{cell}:{k}"; sha = hashlib.sha256(g.encode()).hexdigest(); n_img += 1
                for c in conds:
                    idx.append({"file": f"{cell}/{k}.png", "sha256": sha, "group": g, "domain": dom, "cell": cell, "ai_involved": y,
                                "generator": gen, "real_source": rs, "condition": c, "family": c.split("+")[0][:4]})
        n = len(idx); y = np.array([r["ai_involved"] for r in idx])
        shift = y[:, None, None] * 0.6 + rng.normal(0, 1, (n, 6, 32))
        np.save(os.path.join(d, "clip_l14__multicrop__emb.npy"), shift.astype(np.float16))
        np.save(os.path.join(d, "clip_l14__single__emb.npy"), shift[:, :1].astype(np.float16))
        np.save(os.path.join(d, "forensic16.npy"), (y[:, None] * 0.3 + rng.normal(0, 1, (n, 16))).astype(np.float16))
        np.save(os.path.join(d, "context.npy"), rng.normal(0, 1, (n, 14)).astype(np.float32))
        open(os.path.join(d, "index.jsonl"), "w").writelines(json.dumps(r) + "\n" for r in idx)
        json.dump({"ok": True}, open(os.path.join(d, "run_info.json"), "w"))
        allidx += idx
    y = np.array([r["ai_involved"] for r in allidx]); oof = 1 / (1 + np.exp(-(y * 1.5 + rng.normal(0, 1, len(y)))))
    os.makedirs(os.path.join(root, "selection", "global_v1")); p = os.path.join(root, "selection", "global_v1", "global_oof.npy")
    np.save(p, oof.astype(np.float32))
    os.makedirs(os.path.join(root, "sealed_v2", "sealed")); json.dump({}, open(os.path.join(root, "sealed_v2", "sealed", "SEALED.json"), "w"))
    os.makedirs(os.path.join(root, "eval_v2")); open(os.path.join(root, "eval_v2", "v2_scores.jsonl"), "w").write("{}\n")
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


@test
def t_guard_refuses_sealed_and_restricted():
    import v3guard
    tmp = tempfile.mkdtemp()
    try:
        for bad in ["sealed_v2/sealed/manifest.jsonl", "eval_v2/run_info.json", "x/v2_scores.jsonl", "data/frozen_test_split/a.png",
                    "x/v3_pilot/a.png", "results/sealed_report.json"]:
            assert v3guard.reason(os.path.join(tmp, bad)), bad
        os.makedirs(os.path.join(tmp, "pilotX", "img")); json.dump({}, open(os.path.join(tmp, "pilotX", "PILOT_SEALED.json"), "w"))
        assert v3guard.reason(os.path.join(tmp, "pilotX", "img", "a.png"))
        assert v3guard.reason(os.path.join(tmp, "pilotX", "img", "a.png"), allow_pilot=True) is None
        assert v3guard.reason(os.path.join(tmp, "features", "traindev_v1", "index.jsonl")) is None
        os.makedirs(os.path.join(tmp, "ok")); os.makedirs(os.path.join(tmp, "sealed_v2"))
        walked = [r for r, _, _ in v3guard.safe_walk(tmp)]
        assert not any("sealed_v2" in r or "pilotX" in r for r in walked), walked
    finally:
        shutil.rmtree(tmp)


@test
def t_conditions_v3_phases_and_codecs():
    from processing import conditions_v3 as K
    rgb = np.random.default_rng(1).integers(0, 255, (96, 128, 3)).astype(np.uint8)
    ok = K.codec_support(); assert ok["WEBP"], ok
    for c in K.K_TRAIN_V3 + K.K_UNK_V3:
        if "avif" in c and not ok["AVIF"]:
            continue
        assert K.apply(c, rgb, "s", "dev_eval").shape == rgb.shape, c
    for c in K.PILOT_V3:
        try:
            K.apply(c, rgb, "s", "dev_eval"); raise AssertionError(f"pilot condition {c} allowed in development")
        except PermissionError:
            pass
        if "avif" in c and not ok["AVIF"]:
            continue
        assert K.apply(c, rgb, "s", "v3_pilot").shape == rgb.shape, c
    assert not set(K.PILOT_V3) & (set(K.K_TRAIN_V3) | set(K.K_UNK_V3))
    a1 = K.apply("crop0.8", rgb, "s", "dev"); a2 = K.apply("crop0.8", rgb, "s", "dev"); assert np.array_equal(a1, a2)
    from processing import conditions as V2
    assert np.array_equal(K.apply("jpeg60", rgb, "s", "dev"), V2.apply("jpeg60", rgb, "s", "dev"))   # V2 ops unchanged


@test
def t_day1_end_to_end_synthetic():
    from diag import day1
    tmp = tempfile.mkdtemp(); rng = np.random.default_rng(0)
    try:
        v2 = os.path.join(tmp, "AAWF_indicator_v2"); os.makedirs(v2); oof_sha = make_v2base(v2, rng)
        out = os.path.join(tmp, "AAWF_indicator_v3", "day1"); old = day1.GLOBAL_OOF_SHA; day1.GLOBAL_OOF_SHA = oof_sha
        try:
            day1.main(["--v2base", v2, "--out", out, "--hash"])
            for s in day1.STAGES:
                assert os.path.exists(os.path.join(out, s + ".json")), (s, os.listdir(out))
            inv = json.load(open(os.path.join(out, "inventory.json")))
            assert inv["reusable_for_v3_global"] and inv["global_oof"]["matches_v2_model_freeze"], inv["global_oof"]
            assert set(inv["refused_top_level"]) == {"sealed_v2", "eval_v2"}, inv["refused_top_level"]
            assert not any("sealed" in k or "eval_v2" in k for k in inv["folders"]), list(inv["folders"])
            th = json.load(open(os.path.join(out, "threshold.json")))
            assert set(th["thresholds"]) == {"v2_rule_fusion_set", "v2_rule_whole_photo_pool", "clean_only_whole_photo_pool"}
            assert th["fusion_set_positive_images"]["v1_F"] == 12, th["fusion_set_positive_images"]
            tr = json.load(open(os.path.join(out, "transfer.json"))); assert "CF->OF" in tr["pairs"] and "CF+OF->V1_A_vs_F" in tr["pairs"], list(tr["pairs"])
            rg = json.load(open(os.path.join(out, "regularisation.json"))); assert rg["logo"], rg
            # resume: a second run skips every finished stage and writes nothing new
            m0 = {f: os.path.getmtime(os.path.join(out, f)) for f in os.listdir(out) if f.endswith(".json")}
            day1.main(["--v2base", v2, "--out", out])
            assert all(os.path.getmtime(os.path.join(out, f)) == t for f, t in m0.items())
            assert os.path.exists(os.path.join(out, "DAY1_SUMMARY.md"))
            # wrong global_oof hash -> the threshold stage fails and is recorded, not silently used
            day1.GLOBAL_OOF_SHA = "0" * 64; day1.main(["--v2base", v2, "--out", out, "--stages", "threshold", "--redo", "threshold"])
            assert os.path.exists(os.path.join(out, "threshold.FAILED.json"))
            try:
                day1.main(["--v2base", v2, "--out", os.path.join(v2, "inside")]); raise AssertionError("output inside V2 allowed")
            except SystemExit:
                pass
        finally:
            day1.GLOBAL_OOF_SHA = old
    finally:
        shutil.rmtree(tmp)


@test
def t_safe_find_prunes_before_traversal():
    """AUD-V3-001/002 corrective action: protected directories are never passed to os.scandir and never content-searched."""
    from tools import safe_find
    tmp = tempfile.mkdtemp(); seen = []
    try:
        for d in ["ok/sub", "v2_final_results/sealed_v2/sealed", "v2_final_results/eval_v2", "data/frozen_test_split/x", "data/tgif/testing",
                  "x/v3_pilot", "y/heldout_run", "z/marked"]:
            os.makedirs(os.path.join(tmp, d))
            open(os.path.join(tmp, d, "a.py"), "w").write("blockchain\n")
        json.dump({}, open(os.path.join(tmp, "z", "marked", "SEALED.json"), "w"))
        real = os.scandir

        def spy(p):
            seen.append(os.path.abspath(p)); return real(p)
        safe_find.os.scandir = spy
        try:
            hits, pruned = safe_find.search(tmp, "*.py", contains="blockchain")
        finally:
            safe_find.os.scandir = real
        assert [os.path.relpath(h, tmp).replace("\\", "/") for h in hits] == ["ok/sub/a.py"], hits
        bad = [s for s in seen if any(k in s.replace("\\", "/") for k in ("sealed_v2", "eval_v2", "frozen_test_split", "tgif", "v3_pilot", "heldout", "z/marked", "z\\marked"))]
        assert not bad, bad
        assert len(pruned) == 7, pruned
        try:
            safe_find.search(os.path.join(tmp, "v2_final_results", "sealed_v2")); raise AssertionError("protected top allowed")
        except PermissionError:
            pass
    finally:
        shutil.rmtree(tmp)


@test
def t_v2_copies_byte_exact():
    from tools import vendor_v2
    assert vendor_v2.main(["--check"]) == [], "a copied V2 file differs from V2"


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "eval"), exist_ok=True)
    json.dump(RESULTS, open(os.path.join(HERE, "eval", "tests_v3_day1_results.json"), "w"), indent=1)
    for k, v in RESULTS.items():
        print(f"{k}: {v if v == 'PASS' else v}")
    print(f"{sum(v == 'PASS' for v in RESULTS.values())}/{len(RESULTS)} passed")
    sys.exit(0 if all(v == "PASS" for v in RESULTS.values()) else 1)
