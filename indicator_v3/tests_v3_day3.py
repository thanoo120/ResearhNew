"""Synthetic tests for V3 Day 3 (feature extraction runner + global-head trainer, G3/G4 logic). No download, no GPU, no real data:
images, feature folders, a V2-format bundle and an embedder are synthetic stand-ins.  ..\\.venv\\Scripts\\python.exe tests_v3_day3.py [--quick]"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import time
import traceback

import numpy as np

V3 = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, V3)
QUICK = "--quick" in sys.argv or "--fast" in sys.argv
FAST = "--fast" in sys.argv          # Colab self-test: skips the 5-minute end-to-end selection run (run in full on the laptop)
RESULTS = {}


def test(fn):
    def w():
        t = time.time()
        try:
            fn(); RESULTS[fn.__name__] = {"ok": True, "s": round(time.time() - t, 1)}; print(f"PASS {fn.__name__} ({time.time() - t:.1f} s)")
        except Exception as e:  # noqa: BLE001
            RESULTS[fn.__name__] = {"ok": False, "error": repr(e)}; print(f"FAIL {fn.__name__}: {e!r}"); traceback.print_exc()
    w.__name__ = fn.__name__
    return w


def tmpdir(name):
    d = os.path.join(tempfile.gettempdir(), "aawf_v3_day3_tests", name)
    shutil.rmtree(d, ignore_errors=True); os.makedirs(d); return d


# ------------------------------------------------------------------------------------------------------------ synthetic data
def synth_jpeg(seed, ai, w=640, h=520):
    from PIL import Image
    rng = np.random.default_rng(seed); base = rng.integers(0, 255, (h // 8, w // 8, 3)).astype(np.uint8)
    im = Image.fromarray(base).resize((w, h), Image.BICUBIC if ai else Image.NEAREST)
    b = io.BytesIO(); im.save(b, "JPEG", quality=88); return b.getvalue()


def fake_embedder(spec, d=8):
    """Deterministic stand-in for the GPU backbones: per image statistics projected to d dims (views differ slightly)."""
    P = np.random.default_rng(0).normal(size=(6, d))

    def emb(imgs, batch):
        out, secs = {}, {}
        for name, modes in spec.items():
            for mode in modes:
                nv = 6 if mode == "multicrop" else 1; arr = []
                for im in imgs:
                    a = np.asarray(im, np.float32) / 255.0; g = a.mean(-1)
                    st = np.array([a.mean(), a.std(), np.abs(np.diff(g, axis=0)).mean(), np.abs(np.diff(g, axis=1)).mean(), g[::2].std(), g[:, ::2].std()])
                    arr.append(np.stack([st @ P + 0.01 * v for v in range(nv)]))
                out[f"{name}__{mode}__emb"] = np.array(arr, np.float16)
                if name.startswith("dino"):
                    out[f"{name}__{mode}__patchmean"] = np.array(arr, np.float16) * 0.5
            secs[name] = 0.0
        return out, secs
    emb.load_s = {}
    return emb


SPEC_BB = {"clip_l14": ["single", "multicrop"], "clip_b32": ["single"], "dino_b": ["single"]}


def make_store(root, n=4):
    import v3data
    S = v3data.Store(root)
    for i in range(n):
        for cell, ai in (("A", 0), ("F", 1)):
            g = f"oi:{i:04d}"; b = synth_jpeg(i * 2 + ai, ai)
            S.put(f"{cell}/{g}", cell, b, "jpg", {"domain": "photo", "group": g, "role": v3data.role_of(g), "ai_involved": ai,
                                                   "generator": "sdxl" if ai else None, "source": "openimages_validation"})
    return S


# ------------------------------------------------------------------------------------------------------------ extraction tests
@test
def t_extract_v3_native_resume_merge():
    from features import run_extract_v3 as RX
    from processing.conditions_v3 import K_TRAIN_V3
    d = tmpdir("extract"); store = os.path.join(d, "store"); make_store(store, n=3 if QUICK else 4)
    loc = RX.stage_store(store, os.path.join(d, "local"), log=lambda *a: None)
    rows = RX.store_rows(store, loc); assert [r["key"] for r in rows] == sorted(r["key"] for r in rows)
    conds = K_TRAIN_V3 if not QUICK else ["clean", "jpeg60", "webp_q70", "avif_q40", "resize0.75+webp_q70"]
    out = os.path.join(d, "feat"); emb = fake_embedder(SPEC_BB)
    info = RX.run(rows, out, conds, "native", SPEC_BB, device="cpu", shard_images=3, workers=0, embedder=emb, log=lambda *a: None)
    assert info["n_rows"] == len(rows) * len(conds), info["n_rows"]
    idx = [json.loads(l) for l in open(os.path.join(out, "index.jsonl"))]
    assert {r["condition"] for r in idx} == set(conds) and all(r["origin"] == "v3_dev" and r["cond_path"] == "native" for r in idx)
    for k in ("clip_l14__multicrop__emb", "clip_l14__single__emb", "clip_b32__single__emb", "dino_b__single__emb", "dino_b__single__patchmean",
              "forensic16", "context"):
        a = np.load(os.path.join(out, k + ".npy")); assert len(a) == len(idx) and np.isfinite(a.astype(np.float32)).all(), k
    assert np.load(os.path.join(out, "clip_l14__multicrop__emb.npy")).shape[1:] == (6, 8)
    # resume: complete folder is not redone; changed arguments are refused
    RX.run(rows, out, conds, "native", SPEC_BB, device="cpu", workers=0, embedder=emb, log=lambda *a: None)
    shutil.rmtree(os.path.join(out, "shards", "0001")); os.remove(os.path.join(out, "run_info.json"))
    calls = []
    def emb2(imgs, batch):
        calls.append(len(imgs)); return emb(imgs, batch)
    emb2.load_s = {}
    RX.run(rows, out, conds, "native", SPEC_BB, device="cpu", shard_images=3, workers=0, embedder=emb2, log=lambda *a: None)
    assert sum(calls) == 3 * len(conds), calls          # only the deleted shard was redone
    try:
        os.remove(os.path.join(out, "run_info.json"))
        RX.run(rows, out, conds[:2], "native", SPEC_BB, device="cpu", shard_images=3, workers=0, embedder=emb, log=lambda *a: None); raise AssertionError("not refused")
    except SystemExit:
        pass


@test
def t_extract_integrity_and_guard():
    from features import run_extract_v3 as RX
    d = tmpdir("integrity"); store = os.path.join(d, "store"); make_store(store, n=2)
    rows = RX.store_rows(store); rows[1]["norm_sha256"] = "0" * 64
    try:
        RX.run(rows, os.path.join(d, "f1"), ["clean", "jpeg60"], "native", SPEC_BB, device="cpu", workers=0, embedder=fake_embedder(SPEC_BB),
               cpu_features=False, log=lambda *a: None); raise AssertionError("tampered clean image not detected")
    except RuntimeError as e:
        assert "integrity" in str(e)
    rows = RX.store_rows(store); p = os.path.join(d, "v3_pilot_sealed"); os.makedirs(p)
    rows[0]["_path"] = os.path.join(p, "x.jpg")
    try:
        RX.run(rows, os.path.join(d, "f2"), ["clean"], "native", SPEC_BB, device="cpu", workers=0, embedder=fake_embedder(SPEC_BB), log=lambda *a: None)
        raise AssertionError("pilot path not refused")
    except PermissionError:
        pass
    try:
        RX.run(RX.store_rows(store), os.path.join(d, "f3"), ["webp_q35"], "native", SPEC_BB, device="cpu", workers=0, embedder=fake_embedder(SPEC_BB),
               log=lambda *a: None); raise AssertionError("pilot-only condition not refused")
    except PermissionError:
        pass


@test
def t_extract_v2_ext_stored_mode():
    from features import run_extract_v3 as RX
    from PIL import Image
    d = tmpdir("v2ext"); base = os.path.join(d, "traindev"); feat = os.path.join(d, "features", "traindev_v1"); os.makedirs(base); os.makedirs(feat)
    idx = []
    for i in range(3):
        rgb = np.random.default_rng(i).integers(0, 255, (512, 512, 3)).astype(np.uint8); b = io.BytesIO(); Image.fromarray(rgb).save(b, "PNG")
        f = f"cf_real/{i}.png"; os.makedirs(os.path.join(base, "cf_real"), exist_ok=True); open(os.path.join(base, f), "wb").write(b.getvalue())
        for c in ("clean", "jpeg60"):
            idx.append({"file": f, "sha256": hashlib.sha256(b.getvalue()).hexdigest(), "group": f"cf:{i}", "cell": "cf_real", "domain": "photo",
                        "ai_involved": 0, "condition": c, "family": c[:4]})
    open(os.path.join(feat, "index.jsonl"), "w").writelines(json.dumps(r) + "\n" for r in idx)
    rows = RX.v2_rows(feat, base); assert len(rows) == 3 and all(r["origin"] == "v2_ext" for r in rows)
    out = os.path.join(d, "ext"); info = RX.run(rows, out, RX.V2_NEW_CONDITIONS, "stored", SPEC_BB, device="cpu", workers=0,
                                                embedder=fake_embedder(SPEC_BB), log=lambda *a: None)
    assert info["n_rows"] == 18
    open(os.path.join(base, "cf_real/0.png"), "ab").write(b"x")                     # file changed after V2 extraction -> refused
    try:
        RX.run(RX.v2_rows(feat, base), os.path.join(d, "ext2"), ["webp_q90"], "stored", SPEC_BB, device="cpu", workers=0,
               embedder=fake_embedder(SPEC_BB), cpu_features=False, log=lambda *a: None); raise AssertionError("changed V2 file not detected")
    except RuntimeError:
        pass


# ------------------------------------------------------------------------------------------------------------ trainer: synthetic folders
def synth_folders(d, n_scale=1.0, dim=8):
    """Three feature folders (V2 traindev-like, its codec extension, V3 dev) with informative synthetic features."""
    import v3data
    from processing.conditions_v3 import K_TRAIN_V3, family as cfam
    from processing.conditions import K_TRAIN
    R = v3data.rules(); rng = np.random.default_rng(1); imgs = []
    def add(n, cell, ai, gen=None, origin=None, dom="photo", grp=None, **kw):
        for i in range(int(n * n_scale)):
            g = grp(i) if grp else f"{cell}:{gen}:{i}"
            sh = hashlib.sha256(f"{cell}|{gen}|{i}".encode()).hexdigest()
            imgs.append({"cell": cell, "ai_involved": ai, "generator": gen, "origin": origin, "domain": dom, "group": g,
                         "sha256": sh, "file": f"{cell}/{sh[:16]}.png", **kw})
    add(120, "cf_real", 0, real_source="LandscapesHQ"); add(60, "cf_fake", 1, "biggan", architecture="GAN")
    add(70, "cf_fake", 1, "org/some-dreambooth", architecture="LDM"); add(40, "of_real", 0); add(30, "of_fake", 1, "flux")
    add(80, "v1_A", 0, grp=lambda i: f"oi_v1_{i}"); add(40, "v1_N", 0, grp=lambda i: f"oi_v1_{i}"); add(30, "v1_F", 1, "stabilityai/stable-diffusion-xl-base-1.0", grp=lambda i: f"oi_v1_{i}")
    add(30, "v1_P", 1, "sd2"); add(60, "G", 1, "pixart", dom="graphic"); add(60, "H", 0, dom="graphic")
    for gname in ("sdxl", "flux_schnell", "pixart_sigma", "playground_v25", "sd35_medium"):
        for i in range(80):                       # fixed size: each planned family must reach >= 30 train-role images (A1)
            g = f"oi:{gname}:{i}"
            for cell, ai, gen in (("A", 0, None), ("F", 1, gname)):
                imgs.append({"cell": cell, "ai_involved": ai, "generator": gen, "origin": "v3_dev", "domain": "photo", "group": g, "key": f"{cell}/{g}",
                             "sha256": hashlib.sha256(f"{cell}|{g}".encode()).hexdigest(), "role": v3data.role_of(g, R)})
    for i in range(int(60 * n_scale)):
        g = f"ofprompt:{i}"; gen = "chroma" if i < 36 else "grok-2-image-1212"
        for cell, ai in (("of_real", 0), ("of_fake", 1)):
            imgs.append({"cell": cell, "ai_involved": ai, "generator": gen if ai else None, "origin": "v3_dev", "domain": "photo", "group": g,
                         "key": f"{cell}/{i}", "sha256": hashlib.sha256(f"{cell}|{g}".encode()).hexdigest(), "role": v3data.role_of(g, R)})
    famidx = {}
    def feats(r, c):
        s = int(r["sha256"][:8], 16); rr = np.random.default_rng(s); v = rr.normal(0, 1, dim)
        if r["ai_involved"]:
            v[0] += 1.6; f = famidx.setdefault(r.get("generator") or "", len(famidx)); v[1 + f % 3] += 0.8
        if r["cell"] == "cf_real":
            v[5] += 1.0
        cr = np.random.default_rng(s + int(hashlib.sha256(c.encode()).hexdigest()[:6], 16)); v += 0.15 * cr.normal(0, 1, dim) * (c != "clean")
        return v
    folders = {"v2_traindev_v1": [], "v2ext_traindev_v1": [], "v3_dev": []}      # real staged folder names (notebook cell 9)
    for r in imgs:
        if r["origin"] == "v3_dev":
            for c in K_TRAIN_V3:
                folders["v3_dev"].append((r, c))
        else:
            for c in list(K_TRAIN) + ["jpeg70+blur0.4"]:
                folders["v2_traindev_v1"].append((r, c))
            for c in K_TRAIN_V3[len(K_TRAIN):]:
                folders["v2ext_traindev_v1"].append((dict(r, origin="v2_ext", v2_folder="traindev_v1"), c))
    out = []
    for name, rows in folders.items():
        f = os.path.join(d, name); os.makedirs(f)
        with open(os.path.join(f, "index.jsonl"), "w") as fh:
            for r, c in rows:
                fh.write(json.dumps({k: v for k, v in r.items() if v is not None} | {"condition": c, "family": cfam(c)}) + "\n")
        V = np.array([feats(r, c) for r, c in rows], np.float32)
        np.save(os.path.join(f, "clip_l14__multicrop__emb.npy"), np.repeat(V[:, None], 6, 1).astype(np.float16) + np.float16(0.01))
        np.save(os.path.join(f, "clip_l14__single__emb.npy"), V[:, None].astype(np.float16))
        np.save(os.path.join(f, "clip_b32__single__emb.npy"), (V[:, None] * 0.9).astype(np.float16))
        np.save(os.path.join(f, "dino_b__single__emb.npy"), (V[:, None] * 1.1).astype(np.float16))
        np.save(os.path.join(f, "dino_b__single__patchmean.npy"), (V[:, None] * 0.5).astype(np.float16))
        np.save(os.path.join(f, "forensic16.npy"), np.concatenate([V, V], 1).astype(np.float16)); np.save(os.path.join(f, "context.npy"), V[:, :7].repeat(2, 1))
        out.append(f)
    return out


def synth_bundle(d, dim=8):
    """A V2-format bundle with synthetic parameters (format check only; sha verification is off in tests)."""
    b = os.path.join(d, "v2_bundle"); os.makedirs(b)
    spec = {"format": "aawf_v2_bundle/1", "global": {"chosen": "clip_l14__multicrop__emb", "C": 0.01}, "linear": {"global": {"b": -0.5, "dim": 2 * dim}},
            "fusion": {"photo": {"deployed": {"kind": "SingleDetector", "name": "single_global", "j": 0}, "t_detect": 1.0}}}
    json.dump(spec, open(os.path.join(b, "bundle.json"), "w"))
    w = np.zeros(2 * dim); w[0] = 0.8
    np.savez(os.path.join(b, "bundle.npz"), **{"global/w": w, "fusion/photo/std_mu": np.array([0.3, 0, 0, 0]), "fusion/photo/std_sd": np.array([0.2, 1, 1, 1])})
    return b


def small_spec(d):
    import global_head.v3_train as VT
    S = json.load(open(VT.SPEC_PATH, encoding="utf-8"))
    S["selection"]["lr_C"] = [0.01, 1.0]; S["selection"]["stage1_features"] = ["clip_l14_multi", "dino_b_single"]
    p = os.path.join(d, "spec.json"); json.dump(S, open(p, "w")); return p


class Recorder:
    """Records every classifier fit (wraps the classifier classes' fit; make_clf itself stays the shipped function)."""
    def __init__(self, VT):
        self.VT, self.fits = VT, []; self.orig = {k: getattr(VT, k).fit for k in ("LRClf", "MLPClf", "HGBClf")}

    def __enter__(self):
        rec = self
        for k, f0 in self.orig.items():
            def fit(self_, X, y, _f0=f0, _k=k):
                rec.fits.append((_k, X.shape[0])); return _f0(self_, X, y)
            setattr(getattr(self.VT, k), "fit", fit)
        return self

    def __exit__(self, *a):
        for k, f0 in self.orig.items():
            setattr(getattr(self.VT, k), "fit", f0)


@test
def t_trainer_rules():
    import global_head.v3_train as VT
    d = tmpdir("trainer_rules"); F = synth_folders(d, 0.6 if QUICK else 1.0)
    S, sha = VT.load_spec(); S["_sha"] = sha
    T = VT.Table(F, log=lambda *a: None); E = VT.Experiment(T, S, os.path.join(d, "out"), log=lambda *a: None)
    u = E.u
    assert set(T.role[E.U]) == {"train"} and set(u["kind"]) <= {"full", "neg", "g_pos", "g_neg"}
    fam = {f: bool(g) for f, g in zip(T.fam[T.kind == "full"], T.gan[T.kind == "full"])}
    assert fam["biggan"] is True and "sd1-finetunes" in fam and fam["sdxl"] is False and "flux" in fam and "sd3" in fam and "playground" in fam
    # augmentation: clean + 3 per image
    per = {}
    for im, a in zip(u["img"], E.aug):
        per[im] = per.get(im, 0) + int(a)
    assert set(per.values()) == {4}, set(per.values())
    # nested threshold == independent brute force (fold 0, LR, include)
    c = VT.cand("clip_l14_multi", "lr", 0.01)
    r = E.nested(c); X = E.X("clip_l14_multi"); base = E.fit_base(c); otr = u["ofold"] != 0; neg = (u["kind"] == "neg") & u["clean"]
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    inner = np.full(len(u["y"]), np.nan)
    for j in range(5):
        m = base & otr & (u["ifold"] != j); te = otr & neg & (u["ifold"] == j)
        inner[te] = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000)).fit(X[m], u["y"][m]).decision_function(X[te])
    t_ref = max(np.percentile(inner[otr & neg & (u["src"] == s)], 95, method="higher") for s in VT.NEG_SOURCES)
    assert abs(t_ref - r["t"][0]) < 1e-9, (t_ref, r["t"][0])
    # outer test rows: fold 0 only, photo, clean; groups disjoint from the fitting groups
    te = r["rows"][r["fold"] == 0]
    assert set(u["ofold"][te]) == {0} and u["clean"][te].all() and not (set(u["group"][te]) & set(u["group"][base & otr]))
    # LOGO: family f never fitted (inner and outer); its positives are the only positives tested
    fitted = []
    orig = VT.make_clf
    def mk(cc):
        m = orig(cc); f0 = m.fit
        def fit(Xf, yf):
            fitted.append({tuple(np.round(x[:3], 4)) for x in Xf[yf == 1]}); return f0(Xf, yf)
        m.fit = fit; return m
    VT.make_clf = mk
    try:
        rl = E.nested(c, fam="flux")
    finally:
        VT.make_clf = orig
    flux_keys = {tuple(np.round(x[:3], 4)) for x in X[(u["fam"] == "flux") & (u["kind"] == "full")]}
    assert all(not (fk & flux_keys) for fk in fitted) and len(fitted) == 30
    pos = rl["rows"][u["kind"][rl["rows"]] == "full"]; assert set(u["fam"][pos]) == {"flux"}
    # CF exclude: CF never fitted but CF negatives still scored for the threshold
    ce = VT.cand("clip_l14_multi", "lr", 0.01, cf="exclude"); be = E.fit_base(ce); assert not u["cf"][be].any()
    re_ = E.nested(ce); assert all(p["community_forensics"]["n"] > 0 for p in re_["per_source"])
    # cap25: CF negatives <= 25 % of photo negative images in the fitting pool
    cc = VT.cand("clip_l14_multi", "lr", 0.01, cf="cap25"); bc = E.fit_base(cc)
    cfneg = len(set(u["img"][bc & u["cf"] & (u["kind"] == "neg")])); allneg = len(set(u["img"][bc & (u["kind"] == "neg")]))
    assert 0 < cfneg <= 0.25 * allneg + 1e-9, (cfneg, allneg)
    # shared head adds graphic rows to fitting only
    sh = VT.cand("clip_l14_multi", "lr", 0.01, head="shared"); assert (u["dom"][E.fit_base(sh)] == "graphic").any()
    assert (u["dom"][E.nested(sh)["rows"]] == "photo").all()


def _v2_base(d, n, conds, name="traindev_v1"):
    """A V2-format base feature folder (real index schema; synthetic arrays) with real PNG files for the stored-path codec extension."""
    from PIL import Image
    from processing.conditions_v3 import family as cfam
    base = os.path.join(d, "v2img"); feat = os.path.join(d, "stage", f"v2_{name}"); os.makedirs(feat); idx = []
    for i in range(n):
        rgb = np.random.default_rng(100 + i).integers(0, 255, (512, 512, 3)).astype(np.uint8); b = io.BytesIO(); Image.fromarray(rgb).save(b, "PNG")
        cell, ai = ("cf_fake", 1) if i % 2 else ("cf_real", 0); f = f"{cell}/{i}.png"
        os.makedirs(os.path.join(base, cell), exist_ok=True); open(os.path.join(base, f), "wb").write(b.getvalue())
        for c in conds:
            idx.append({"file": f, "sha256": hashlib.sha256(b.getvalue()).hexdigest(), "group": f"cf:{i}", "cell": cell, "domain": "photo",
                        "ai_involved": ai, "generator": "org/model-xl" if ai else None, "condition": c, "family": cfam(c)})
    open(os.path.join(feat, "index.jsonl"), "w").writelines(json.dumps({k: v for k, v in r.items() if v is not None}) + "\n" for r in idx)
    for k in ("clip_l14__multicrop__emb", "clip_l14__single__emb", "clip_b32__single__emb", "dino_b__single__emb", "dino_b__single__patchmean"):
        np.save(os.path.join(feat, k + ".npy"), np.zeros((len(idx), 6 if "multi" in k else 1, 8), np.float16))
    np.save(os.path.join(feat, "forensic16.npy"), np.zeros((len(idx), 16), np.float16)); np.save(os.path.join(feat, "context.npy"), np.zeros((len(idx), 14), np.float32))
    return base, feat


@test
def t_preflight_real_schema_missing_rows_recovery():
    """Incident D3-001 regression on the REAL extraction schema: V3 store rows extracted with run_extract_v3 (native), a V2-format base
    folder and its codec extension (stored). One V2 image is left out of the extension: the preflight names it and its missing
    conditions, recover_missing extracts only those rows into a supplementary folder, and the preflight then passes; a duplicated
    supplementary folder is refused; the Table built on the real schema gives the right kinds, roles, families and bool masks."""
    from features import run_extract_v3 as RX
    from global_head import v3_preflight as PF
    import global_head.v3_train as VT
    from processing.conditions import K_TRAIN
    from processing.conditions_v3 import K_TRAIN_V3
    d = tmpdir("preflight"); store = os.path.join(d, "store"); make_store(store, n=2); loc = RX.stage_store(store, os.path.join(d, "local"), log=lambda *a: None)
    if QUICK:
        c2, cnew = ["clean", "jpeg60"], ["webp_q70"]
    else:
        c2, cnew = list(K_TRAIN), list(RX.V2_NEW_CONDITIONS)
    req = c2 + cnew; q = dict(device="cpu", workers=0, log=lambda *a: None)
    v3 = os.path.join(d, "stage", "v3_dev"); os.makedirs(os.path.dirname(v3), exist_ok=True)
    RX.run(RX.store_rows(store, loc), v3, req, "native", SPEC_BB, embedder=fake_embedder(SPEC_BB), shard_images=2, **q)
    base, feat = _v2_base(d, 4, c2 + ["jpeg70+blur0.4"]); rows2 = RX.v2_rows(feat, base)
    ext = os.path.join(d, "stage", "v2ext_traindev_v1")
    RX.run(rows2[:-1], ext, cnew, "stored", SPEC_BB, embedder=fake_embedder(SPEC_BB), **q)      # the last V2 image is missing (simulated)
    F = [feat, ext, v3]; kw = dict(conditions=req, expected_rows=None, family_checks=False, log=lambda *a: None)
    r = PF.run(F, os.path.join(d, "out"), **kw)
    assert not r["pass"] and len(r["incomplete_images"]) == 1, r["problems"]
    x = r["incomplete_images"][0]; assert x["image"] == f"v2|traindev_v1|{rows2[-1]['file']}" and x["missing"] == cnew and x["folders"] == ["v2_traindev_v1"]
    assert json.load(open(os.path.join(d, "out", "preflight.json")))["incomplete_summary"]["missing_rows"] == len(cnew)
    sup = PF.recover_missing(r, RX.store_rows(store, loc), rows2, os.path.join(d, "stage"), SPEC_BB, embedder=fake_embedder(SPEC_BB), **q)
    assert len(sup) == 1 and json.load(open(os.path.join(sup[0], "run_info.json")))["n_rows"] == len(cnew)
    again = PF.recover_missing(r, RX.store_rows(store, loc), rows2, os.path.join(d, "stage"), SPEC_BB, embedder=fake_embedder(SPEC_BB), **q)
    assert again == sup                                                    # resumable: the same folder, nothing redone
    r2 = PF.run(F + sup, None, **kw); assert r2["pass"], r2["problems"]
    # an image with NO row anywhere is found from the expected identities and recovered the same way
    v2b = os.path.join(d, "stage", "v2ext_b"); RX.run(rows2[1:], v2b, cnew, "stored", SPEC_BB, embedder=fake_embedder(SPEC_BB), **q)
    ids = PF.expected_ids(RX.store_rows(store, loc), rows2)
    rb = PF.run([feat, v2b, v3], None, expected=ids, **kw); assert rb["pass"] is False and rb["absent_images"] == 0
    st = os.path.join(d, "stage2"); os.makedirs(st)
    v3b = os.path.join(st, "v3_dev"); RX.run(RX.store_rows(store, loc)[1:], v3b, req, "native", SPEC_BB, embedder=fake_embedder(SPEC_BB), **q)
    ra = PF.run([feat, ext] + sup + [v3b], None, expected=ids, **kw)
    assert ra["absent_images"] == 1 and ra["incomplete_images"][0]["image"] == ids[0] and ra["incomplete_images"][0]["missing"] == req
    sa = PF.recover_missing(ra, RX.store_rows(store, loc), rows2, st, SPEC_BB, embedder=fake_embedder(SPEC_BB), **q)
    assert PF.run([feat, ext] + sup + [v3b] + sa, None, expected=ids, **kw)["pass"]
    dup = os.path.join(d, "stage", "dup"); shutil.copytree(sup[0], dup)
    r3 = PF.run(F + sup + [dup], None, **kw); assert not r3["pass"] and any("duplicate" in p for p in r3["problems"])
    # misaligned array is caught
    mis = os.path.join(d, "stage", "mis"); shutil.copytree(sup[0], mis); np.save(os.path.join(mis, "context.npy"), np.zeros((len(cnew) + 2, 14), np.float32))
    shutil.rmtree(dup)
    assert any("misaligned" in p for p in PF.run([feat, ext, v3, mis], None, **kw)["problems"])
    # label disagreement between a V2 row and its codec rows is caught
    bad = os.path.join(d, "stage", "badlab"); shutil.copytree(sup[0], bad)
    L = [json.loads(l) for l in open(os.path.join(bad, "index.jsonl"))]; [l.update(cell="cf_fake" if l["cell"] == "cf_real" else "cf_real") for l in L]
    open(os.path.join(bad, "index.jsonl"), "w").writelines(json.dumps(l) + "\n" for l in L)
    assert any("disagree" in p for p in PF.run([feat, ext, v3, bad], None, **kw)["problems"])
    # Table on the real schema: kinds, roles, families, bool dtypes
    T = VT.Table(F + sup, log=lambda *a: None)
    v3rows = T.origin == "v3_dev"
    assert set(T.kind[v3rows]) == {"neg", "full"} and set(T.fam[v3rows & (T.kind == "full")]) == {"sdxl"} and (T.y[v3rows & (T.kind == "full")] == 1).all()
    assert set(T.kind[T.cell == "cf_real"]) == {"neg"} and set(T.src[T.cell == "cf_real"]) == {"community_forensics"}
    assert set(T.fam[T.cell == "cf_fake"]) == {"sdxl"} and T.role.dtype.kind == "U" and T.clean.dtype == bool and T.v3F.dtype == bool and T.gan.dtype == bool


@test
def t_protected_source_guard_and_e1():
    """Incident D3-002 regression: V2-reused V1 rows whose source lies under devgen/images/heldout/ (the files do not even exist here, so
    any read would fail loudly). The guard classifies them from the path only; recover_missing extracts the eligible missing rows, never
    passes a refused source to the extractor and stops with OwnerDecisionRequired; nothing is excluded without an approved amendment;
    with an approved E1 (simulated in a temporary config) the preflight passes on the exact post-exclusion counts and the table masks
    every excluded row; a wrong E1 count is refused; the audit reports counts and how the codec folder was built."""
    from features import run_extract_v3 as RX
    from global_head import v3_preflight as PF
    import global_head.v3_train as VT
    from PIL import Image
    from processing.conditions_v3 import family as cfam
    d = tmpdir("d3002"); dev = os.path.join(d, "AAWF_indicator_v1", "devgen"); feat = os.path.join(d, "stage", "v2_v1_250src"); os.makedirs(feat)
    c2, cnew = ["clean", "jpeg60"], ["webp_q70", "avif_q40"]; idx = []
    spec5 = [("train", "v1_A", 0), ("train", "v1_F", 1), ("dev", "v1_A", 0), ("heldout", "v1_A", 0), ("heldout", "v1_F", 1)]
    for i, (split, cell, ai) in enumerate(spec5):
        f = f"images/{split}/{i}.png"; rgb = np.random.default_rng(300 + i).integers(0, 255, (512, 512, 3)).astype(np.uint8)
        b = io.BytesIO(); Image.fromarray(rgb).save(b, "PNG")
        if split != "heldout":                                  # protected sources are NOT created: a read attempt would fail
            os.makedirs(os.path.join(dev, "images", split), exist_ok=True); open(os.path.join(dev, f), "wb").write(b.getvalue())
        for c in c2:
            idx.append({"file": f, "sha256": hashlib.sha256(b.getvalue()).hexdigest(), "group": f"v1:{i}", "cell": cell, "domain": "photo",
                        "ai_involved": ai, "generator": "sdxl" if ai else "none", "v1_split": split, "condition": c, "family": cfam(c)})
    open(os.path.join(feat, "index.jsonl"), "w").writelines(json.dumps(r) + "\n" for r in idx)
    for k in ("clip_l14__multicrop__emb", "clip_l14__single__emb", "clip_b32__single__emb", "dino_b__single__emb", "dino_b__single__patchmean"):
        np.save(os.path.join(feat, k + ".npy"), np.zeros((len(idx), 6 if "multi" in k else 1, 8), np.float16))
    np.save(os.path.join(feat, "forensic16.npy"), np.zeros((len(idx), 16), np.float16)); np.save(os.path.join(feat, "context.npy"), np.zeros((len(idx), 14), np.float32))
    rows2 = RX.v2_rows(feat, dev); ok, bad = PF.partition_by_guard(rows2)
    assert len(ok) == 3 and len(bad) == 2 and all(r["v1_split"] == "heldout" for r in bad)
    try:
        v3guard_check = __import__("v3guard").check(bad[0]["_path"]); raise AssertionError("guard accepted a held-out source")
    except PermissionError:
        pass
    q = dict(device="cpu", workers=0, log=lambda *a: None, embedder=fake_embedder(SPEC_BB))
    ext = os.path.join(d, "stage", "v2ext_v1_250src"); RX.run(ok[:-1], ext, cnew, "stored", SPEC_BB, **q)      # one eligible image also missing
    F = [feat, ext]; kw = dict(conditions=c2 + cnew, family_checks=False, log=lambda *a: None)
    spec_rows = {"v2": 5 * len(c2), "v2_ext": 5 * len(cnew)}
    r = PF.run(F, os.path.join(d, "pf"), expected_rows=spec_rows, **kw)
    assert not r["pass"] and len(r["incomplete_images"]) == 3
    a = PF.protected_source_audit(rows2, r, F, out=os.path.join(d, "pf"), log=lambda *a: None)
    assert a["protected_images"] == 2 and a["eligible_images"] == 3 and a["protected_equals_v1_split_heldout"]
    assert a["incomplete"]["protected"] == 2 and a["incomplete"]["eligible"] == 1 and a["protected_rows_in_staged_folders"] == {"v2_v1_250src": 2 * len(c2)}
    assert a["codec_extension_folders"]["v2ext_v1_250src"]["rows_sha256_matches"] == "neither"
    assert a["sha256_reconciliation"]["v2_image_rows"] == 5 and a["sha256_reconciliation"]["duplicated_sha256"] == 0
    assert "images/" not in json.dumps(a)                                         # counts only: no file name in the audit
    seen = []; orig = RX.run
    def spy(rows, *x, **k):
        seen.extend(rr["_path"] for rr in rows); return orig(rows, *x, **k)
    RX.run = spy
    try:
        try:
            PF.recover_missing(r, [], rows2, os.path.join(d, "stage"), SPEC_BB, **q); raise AssertionError("refused sources not stopped")
        except PF.OwnerDecisionRequired as e:
            assert "2 incomplete images" in str(e) and "1 eligible recovery folder" in str(e) and "images/" not in str(e)
    finally:
        RX.run = orig
    assert seen and not any("heldout" in p for p in seen), seen
    sup = sorted(os.path.join(d, "stage", x) for x in os.listdir(os.path.join(d, "stage")) if x.startswith("supp_"))
    assert len(sup) == 1 and json.load(open(os.path.join(sup[0], "run_info.json")))["n_rows"] == len(cnew)
    r2 = PF.run(F + sup, None, expected_rows=spec_rows, **kw)                      # no amendment: nothing excluded, still failing
    assert not r2["pass"] and len(r2["incomplete_images"]) == 2
    # amendment E1, simulated in a temporary config (the real one is PROPOSED, not approved)
    real = PF.eligibility_amendment()                                              # approved by the owner 2026-12-18
    assert real and real["_sha256"].startswith("915fd9e75a7b") and real["expected_excluded_images"] == 127 and real["excluded_rows_present"] == {"v2": 1905}
    assert sum(real["expected_rows_after"].values()) == 184047
    A = json.load(open(PF.E1_PATH, encoding="utf-8"))
    A.update(expected_excluded_images=2, excluded_rows_present={"v2": 2 * len(c2)}, spec_rows=spec_rows,
             expected_rows_after={"v2": 3 * len(c2), "v2_ext": 3 * len(cnew)})
    cfg = os.path.join(d, "cfg"); os.makedirs(cfg); ap = os.path.join(cfg, "approvals_v3.json"); e1p = os.path.join(cfg, "e1.json")
    json.dump(A, open(e1p, "w")); h = hashlib.sha256(open(e1p, "rb").read()).hexdigest()
    json.dump({"items": {"eligibility_amendment_E1": {"status": "PROPOSED", "sha256": h}}}, open(ap, "w"))
    assert PF.eligibility_amendment(e1p, ap) is None
    json.dump({"items": {"eligibility_amendment_E1": {"status": "APPROVED", "sha256": h}}}, open(ap, "w"))
    E1 = PF.eligibility_amendment(e1p, ap); assert E1 and E1["_sha256"] == h
    r3 = PF.run(F + sup, None, expected_rows=spec_rows, amendment=E1, **kw)
    assert r3["pass"], r3["problems"]
    assert r3["amendment_E1"]["excluded_images"] == 2 and r3["rows_by_origin"] == {"v2": 3 * len(c2), "v2_ext": 3 * len(cnew)}
    assert r3["heldout_split_rows_remaining"] == 0 and r3["excluded_related_remaining"]["remaining_images_same_sha256"] == 0
    assert r3["excluded_related_remaining"]["remaining_images_same_group"] == 0 and r3["total_rows"] == 3 * len(c2) + 3 * len(cnew)
    assert PF.recover_missing(r3, [], rows2, os.path.join(d, "stage"), SPEC_BB, amendment=E1, **q) == []
    bad_A = dict(E1, expected_excluded_images=3)
    assert any("E1 rule matches 2 images" in p for p in PF.run(F + sup, None, expected_rows=spec_rows, amendment=bad_A, **kw)["problems"])
    nb = os.path.join(d, "nb"); os.makedirs(nb)                                   # notebook approval path (APPROVE_E1 = True)
    json.dump({"items": {}}, open(ap, "w"))
    assert PF.eligibility_amendment(e1p, ap, approval_base=nb) is None
    json.dump({"approved": True, "e1_sha256": h, "at": "t"}, open(os.path.join(nb, "e1_approval.json"), "w"))
    assert PF.eligibility_amendment(e1p, ap, approval_base=nb)["_sha256"] == h
    json.dump({"items": {"eligibility_amendment_E1": {"status": "APPROVED", "sha256": h}}}, open(ap, "w"))
    open(e1p, "a").write(" ")                                                     # changed after approval -> refused
    try:
        PF.eligibility_amendment(e1p, ap); raise AssertionError("changed E1 accepted")
    except PermissionError:
        pass
    json.dump({"items": {}}, open(ap, "w"))
    try:
        PF.eligibility_amendment(e1p, ap, approval_base=nb); raise AssertionError("notebook approval of another E1 version accepted")
    except PermissionError:
        pass
    T = VT.Table(F + sup, log=lambda *a: None, amendment=E1)
    assert T.excluded.dtype == bool and int(T.excluded.sum()) == 2 * len(c2) and set(T.img[T.excluded]) == {rr["sha256"] for rr in bad}
    assert not VT.Table(F + sup, log=lambda *a: None).excluded.any()
    full = os.path.join(d, "stage_b", "v2ext_v1_250src"); os.makedirs(os.path.dirname(full)); RX.run(ok, full, cnew, "stored", SPEC_BB, **q)
    assert PF.protected_source_audit(rows2, r, [feat, full], log=lambda *a: None)["codec_extension_folders"]["v2ext_v1_250src"]["rows_sha256_matches"] == "eligible_rows_only"


@test
def t_duplicate_sha256_conflict_and_weight():
    """A sha256 under two identities: same group -> no conflict, the table keeps both rows but the second identity is outside the
    training universe (weighted once); different outer fold -> preflight stops (split leakage); differing labels -> stops."""
    from global_head import v3_preflight as PF
    import global_head.v3_train as VT
    from processing.conditions_v3 import family as cfam
    c2 = ["clean", "jpeg60"]
    def build(name, g2, ai2):
        d = tmpdir(name); feat = os.path.join(d, "v2_traindev_v1"); os.makedirs(feat); idx = []
        for f, g, sh, ai in (("a.png", "cf:0", "s0", 0), ("b.png", g2, "s0", ai2), ("c.png", "cf:2", "s2", 1)):
            for c in c2:
                idx.append({"file": f, "sha256": sh, "group": g, "cell": "cf_fake" if ai else "cf_real", "domain": "photo", "ai_involved": ai,
                            "generator": "org/model-xl" if ai else None, "condition": c, "family": cfam(c)})
        open(os.path.join(feat, "index.jsonl"), "w").writelines(json.dumps({k: v for k, v in r.items() if v is not None}) + "\n" for r in idx)
        for k in ("clip_l14__multicrop__emb", "clip_l14__single__emb", "clip_b32__single__emb", "dino_b__single__emb", "dino_b__single__patchmean"):
            np.save(os.path.join(feat, k + ".npy"), np.zeros((len(idx), 6 if "multi" in k else 1, 8), np.float16))
        np.save(os.path.join(feat, "forensic16.npy"), np.zeros((len(idx), 16), np.float16)); np.save(os.path.join(feat, "context.npy"), np.zeros((len(idx), 14), np.float32))
        return feat
    kw = dict(conditions=c2, expected_rows=None, family_checks=False, log=lambda *a: None)
    f = build("dup_same", "cf:0", 0); r = PF.run([f], None, **kw)
    assert r["pass"], r["problems"]
    assert len(r["duplicate_sha256"]) == 1 and r["duplicate_sha256"][0]["conflict"] == [] and r["distinct_sha256"] == 2 and r["images"] == 3
    T = VT.Table([f], log=lambda *a: None)
    assert T.dup_drop.dtype == bool and int(T.dup_drop.sum()) == len(c2) and T.n == 3 * len(c2)
    assert {T.rows[j]["file"] for j in np.where(T.dup_drop)[0]} == {"b.png"}                  # the sorted-first identity is kept
    g = next(f"cf:x{i}" for i in range(200) if VT.outer_fold(f"cf:x{i}") != VT.outer_fold("cf:0"))
    r = PF.run([build("dup_leak", g, 0)], None, **kw)
    assert not r["pass"] and "outer_fold" in r["duplicate_sha256"][0]["conflict"]
    r = PF.run([build("dup_label", "cf:0", 1)], None, **kw)
    assert not r["pass"] and "labels" in r["duplicate_sha256"][0]["conflict"]


@test
def t_masks_empty_universe_quarantine_integrity():
    """Incident D3-001 regressions: the augmentation mask is bool even when empty; an empty training universe stops with a clear error
    (not a dtype error); broken generator metadata fails the preflight before any family list is written; an invalid persisted
    families.json is refused and preserved by quarantine_invalid; a session-side replacement of trainer code is refused."""
    import global_head.v3_train as VT
    from global_head import v3_preflight as PF
    class Fake:
        u = {"img": np.array([], "<U8"), "cond": np.array([], "<U8")}
    m = VT.Experiment._aug_rows(Fake(), 3, ["jpeg60", "webp_q70", "blur0.4", "noise2"]); assert m.dtype == bool and m.shape == (0,)
    d = tmpdir("masks"); F = synth_folders(d, 0.6)
    S, sha = VT.load_spec(); S["_sha"] = sha
    T = VT.Table(F, log=lambda *a: None)
    E = VT.Experiment(T, S, os.path.join(d, "o0"), log=lambda *a: None)
    for k in ("aug", "cfkeep"):
        assert getattr(E, k).dtype == bool and getattr(E, k).shape == (len(E.U),)
    for c in (VT.cand("clip_l14_multi", "lr", 0.01), VT.cand("clip_l14_multi", "lr", 0.01, cf="cap25", head="shared")):
        b = E.fit_base(c); assert b.dtype == bool and b.any()
    T.role = np.where(T.role == "train", "calibration", T.role)                       # nothing train-role -> empty universe
    try:
        VT.Experiment(T, S, os.path.join(d, "o1"), log=lambda *a: None); raise AssertionError("empty universe accepted")
    except RuntimeError as e:
        assert "training universe" in str(e)
    # broken generator metadata (all F rows lose their generator): the preflight fails, naming the planned families
    bad = os.path.join(d, "badgen"); shutil.copytree(F[2], bad)
    L = [json.loads(l) for l in open(os.path.join(bad, "index.jsonl"))]
    for l in L:
        if l.get("cell") == "F":
            l.pop("generator", None)
    open(os.path.join(bad, "index.jsonl"), "w").writelines(json.dumps(l) + "\n" for l in L)
    r = PF.run([F[0], F[1], bad], None, expected_rows=None, log=lambda *a: None)
    assert not r["pass"] and any("planned generator families" in p for p in r["problems"]) and r["planned_five"]["playground"] == 0
    # invalid persisted families.json (the incident's empty lists) -> refused; quarantine preserves it with hashes; valid one never moved
    out = os.path.join(d, "train"); os.makedirs(os.path.join(out, "candidates"))
    inv = {"modern": [], "gan": [], "amendment_A1": {"primary_g3b_families": [], "planned_five_distinct_images": {f: 0 for f in VT.PLANNED_FIVE}}}
    json.dump(inv, open(os.path.join(out, "families.json"), "w")); open(os.path.join(out, "candidates", "x.json"), "w").write("{}")
    b = synth_bundle(d); old = VT.SPEC_PATH; VT.SPEC_PATH = small_spec(d)
    _, sha2 = VT.load_spec(VT.SPEC_PATH); json.dump({"spec_sha256": sha2, "approved": True, "at": "test"}, open(os.path.join(d, "day3_spec_approval.json"), "w"))
    try:
        try:
            VT.run(F, out, b, stages=("families",), log=lambda *a: None, preflight_expected=None, eligibility=None); raise AssertionError("invalid families.json accepted")
        except RuntimeError as e:
            assert "INVALID" in str(e) and "quarantine_invalid" in str(e)
        rec = VT.quarantine_invalid(out, "D3-001", "test", log=lambda *a: None)
        q = os.path.join(out, "incidents", "D3-001")
        assert set(rec["files_sha256"]) == {"families.json", "candidates/x.json"} and os.path.exists(os.path.join(q, "families.json"))
        assert json.load(open(os.path.join(q, "families.json"))) == inv and not os.path.exists(os.path.join(out, "families.json"))
        fr = VT.run(F, out, None, stages=("families",), log=lambda *a: None, preflight_expected=None, eligibility=None)
        assert VT.families_valid(fr)[0] and fr["preflight"]["pass"]
        try:
            VT.quarantine_invalid(out, "D3-002", "test", log=lambda *a: None); raise AssertionError("valid record quarantined")
        except PermissionError:
            pass
        # session-side patch of the trainer is refused
        orig = VT.Experiment._check_conditions
        VT.Experiment._check_conditions = lambda self, conds: None
        try:
            VT.run(F, out, None, stages=("families",), log=lambda *a: None, preflight_expected=None, eligibility=None); raise AssertionError("patched trainer ran")
        except RuntimeError as e:
            assert "replaced" in str(e)
        finally:
            VT.Experiment._check_conditions = orig
        VT.run(F, out, None, stages=("families",), log=lambda *a: None, preflight_expected=None, eligibility=None)        # restored -> runs
    finally:
        VT.SPEC_PATH = old


@test
def t_threshold_and_decisions():
    import global_head.v3_train as VT
    s = np.arange(100, dtype=float); src = np.array(["open_images"] * 40 + ["openfake_real"] * 30 + ["community_forensics"] * 30)
    t, per = VT.threshold(s, src)
    assert per["open_images"]["p95"] == np.percentile(np.arange(40.), 95, method="higher")
    assert t == max(np.percentile(np.arange(40.), 95, method="higher"), np.percentile(np.arange(40., 70.), 95, method="higher"),
                    np.percentile(np.arange(70., 100.), 95, method="higher"))
    try:
        VT.threshold(s[:70], src[:70]); raise AssertionError("missing CF not refused")
    except ValueError:
        pass
    assert VT.rate([1] * 10 + [0] * 19)["evaluable"] is False and VT.rate([1] * 30)["evaluable"] is True
    mk = lambda M, f: {"M": M, "main": {"a_fpr_per_source": {s_: {"rate": f.get(s_, 0.03)} for s_ in VT.NEG_SOURCES}}}
    rule = {"m_tol": 0.01, "fpr_tol": 0.01, "tie": 0.01, "tie_order": ["exclude", "cap25", "include"]}
    assert VT.cf_decision({"exclude": mk(0.5, {}), "cap25": mk(0.55, {}), "include": mk(0.6, {})}, rule)[0] == "include"
    assert VT.cf_decision({"exclude": mk(0.5, {}), "cap25": mk(0.55, {}), "include": mk(0.6, {"open_images": 0.06})}, rule)[0] == "cap25"
    assert VT.cf_decision({"exclude": mk(0.5, {}), "cap25": mk(0.505, {}), "include": mk(0.509, {})}, rule)[0] == "exclude"
    reps = [{"M": 0.60, "cost": [304 * 6, 0], "candidate": {"name": "a"}}, {"M": 0.595, "cost": [86, 0], "candidate": {"name": "b"}},
            {"M": 0.50, "cost": [10, 0], "candidate": {"name": "c"}}]
    assert VT.pick(reps)[0]["candidate"]["name"] == "b"


@test
def t_families_v3():
    from eval.families_v3 import family_v3, v2_family
    from global_head.select import family as v2sel
    for n in ("stable-diffusion-xl-base-1.0", "sdxl", "sd2-inpaint", "pixart_sigma", "flux.1-dev", "stable-diffusion-3-medium"):
        from eval.families import norm
        assert v2_family(norm(n)) == v2sel(norm(n)), n
    cases = {"sd35_medium": "sd3", "sd-3.5": "sd3", "playground_v25": "playground", "playground-v2.5-1024px-aesthetic": "playground",
             "flux_schnell": "flux", "sd-1.5-dreamshaper": "sd1-finetunes", "stable-diffusion-v1-4": "sd1-finetunes", "sd-2.1": "sd-2-1",
             "chroma": "chroma", "sdxl-turbo": "sdxl", "sdxl-inpaint": "sdxl", "dit": "dit"}
    for n, f in cases.items():
        assert family_v3(n)[0] == f, (n, family_v3(n))
    assert family_v3("stylegan2-ada") == ("stylegan2-ada", True) and family_v3("biggan")[1]
    assert family_v3("momik/mikmoai", cf=True)[0] == "sd1-finetunes" and family_v3("stablediffusionapi/zavychromaxl", cf=True)[0] == "sdxl"
    assert family_v3("x/y", cf=True, architecture="GAN")[1] is True


@test
def t_run_end_to_end_approval_resume():
    import global_head.v3_train as VT
    d = tmpdir("e2e"); F = synth_folders(d, 0.6 if QUICK else 0.8); out = os.path.join(d, "train"); b = synth_bundle(d)
    old = VT.SPEC_PATH; VT.SPEC_PATH = small_spec(d)
    import eval.v2_comparator as VC
    vinit = VC.V2Photo.__init__
    VC.V2Photo.__init__ = lambda self, folder, verify=True: vinit(self, folder, verify=False)
    try:
        try:
            VT.run(F, out, b, log=lambda *a: None, preflight_expected=None, eligibility=None); raise AssertionError("ran without spec approval")
        except PermissionError:
            pass
        _, sha = VT.load_spec(VT.SPEC_PATH)
        json.dump({"spec_sha256": sha, "approved": True, "at": "test"}, open(os.path.join(d, "day3_spec_approval.json"), "w"))
        sel = VT.run(F, out, b, log=lambda *a: None, preflight_expected=None, eligibility=None)
        assert sel["chosen"]["name"] and os.path.exists(os.path.join(out, "gates", "G3.json")) and os.path.exists(os.path.join(out, "gates", "G4.json"))
        g3 = json.load(open(os.path.join(out, "gates", "G3.json"))); g4 = json.load(open(os.path.join(out, "gates", "G4.json")))
        fam = json.load(open(os.path.join(out, "families.json")))
        assert "chroma" in fam["modern"] and "chroma" in fam["not_evaluable_modern_families_n_lt_30"]
        assert g3["b_original_rule"]["met"] is False and "chroma" in g3["b_original_rule"]["not_evaluable_families"]     # original rule kept
        A1 = fam["amendment_A1"]; assert "chroma" in A1["descriptive_small_families"] and "chroma" not in A1["primary_g3b_families"]
        assert set(A1["primary_g3b_families"]) >= {"sdxl", "flux", "pixart", "playground", "sd3"} and A1["planned_five_each_ge_30"]
        assert g3["b_amended_A1"]["families"] == A1["primary_g3b_families"] and "chroma" in g3["b_amended_A1"]["descriptive_small_families"]
        assert g3["b_met"] == g3["b_amended_A1"]["met"] and "pass_original_rule" in g3
        assert all(fam["families"][f]["train_role_images"] >= 30 for f in A1["primary_g3b_families"])
        assert "biggan" in fam["gan"] and "biggan" not in fam["modern"] and "biggan" in g3["gan_families_logo_reported"]
        assert {"a_fpr_per_source", "c_oi_pairs_tpr", "d_v2_same_procedure", "e_v2_original_operating_point"} <= set(g3)
        assert set(g4["per_condition"]) and "median_drop" in g4 and set(g4["fpr_source_x_family"]) == set(VT.NEG_SOURCES)
        assert sel["stage2"]["cf"]["chosen"] in ("include", "exclude", "cap25")
        assert os.path.exists(os.path.join(out, "probes.json"))
        txt = VT.summary(out); assert "G3:" in txt and "amended A1" in txt and "original rule" in txt
        # eligibility is fixed: a run whose family lists differ is refused
        F0 = json.load(open(os.path.join(out, "families.json"))); F0["modern"] = F0["modern"][:-1]; json.dump(F0, open(os.path.join(out, "families.json"), "w"))
        try:
            VT.run(F, out, b, stages=("families",), log=lambda *a: None, preflight_expected=None, eligibility=None); raise AssertionError("changed eligibility not refused")
        except RuntimeError:
            pass
        F0["modern"] = fam["modern"]; json.dump(F0, open(os.path.join(out, "families.json"), "w"))
        # resume: nothing is refitted except the final degraded run, GAN LOGO and probes
        n_c = len(os.listdir(os.path.join(out, "candidates")))
        with Recorder(VT) as R:
            VT.run(F, out, b, stages=("families", "stage1", "stage2"), log=lambda *a: None, preflight_expected=None, eligibility=None)
        assert R.fits == [] and len(os.listdir(os.path.join(out, "candidates"))) == n_c
        # a changed spec is refused until approved again
        S = json.load(open(VT.SPEC_PATH)); S["selection"]["tie"] = 0.02; json.dump(S, open(VT.SPEC_PATH, "w"))
        try:
            VT.run(F, out, b, log=lambda *a: None, preflight_expected=None, eligibility=None); raise AssertionError("changed spec not refused")
        except PermissionError:
            pass
    finally:
        VT.SPEC_PATH = old; VC.V2Photo.__init__ = vinit


@test
def t_v2_threshold_check():
    """Synthetic V2 base: the check reads only the bundle, the development fusion report, global_oof and the feature indexes."""
    import eval.v2_threshold_check as TC
    import eval.v2_comparator as VC
    d = tmpdir("v2thr"); base = os.path.join(d, "AAWF_indicator_v2"); os.makedirs(os.path.join(base, "models")); os.makedirs(os.path.join(base, "selection", "global_v1"))
    b = synth_bundle(os.path.join(base, "models")); spec = json.load(open(os.path.join(b, "bundle.json"))); spec["fusion"]["photo"]["t_detect"] = 3.5
    json.dump(spec, open(os.path.join(b, "bundle.json"), "w"))
    json.dump({"photo": {"t_detect": 3.5, "dev_oof_tpr_k_train": 0.1}}, open(os.path.join(base, "models", "fusion_report.json"), "w"))
    rng = np.random.default_rng(0); idx = []; P = []
    for f in TC.FOLDERS:
        os.makedirs(os.path.join(base, f))
        rows = [{"group": f"g{i % 40}", "condition": "clean", "ai_involved": int(i % 2), "domain": "photo", "sha256": str(i)} for i in range(200)]
        open(os.path.join(base, f, "index.jsonl"), "w").writelines(json.dumps(r) + "\n" for r in rows); P += list(rng.uniform(0, 1, 200))
    gp = os.path.join(base, "selection", "global_v1", "global_oof.npy"); np.save(gp, np.array(P, np.float32))
    old_sha, vinit = TC.GLOBAL_OOF_SHA, VC.V2Photo.__init__
    TC.GLOBAL_OOF_SHA = hashlib.sha256(open(gp, "rb").read()).hexdigest()
    VC.V2Photo.__init__ = lambda self, folder, verify=True: vinit(self, folder, verify=False)
    try:
        r = TC.run(base)
    finally:
        TC.GLOBAL_OOF_SHA = old_sha; VC.V2Photo.__init__ = vinit
    # synthetic bundle: mu 0.3, sd 0.2, t 3.5 -> p needed 1.0 -> unreachable; no development row above it
    assert r["check1_same_threshold"] and not r["check2_deployed_scale"]["reachable"] and r["check3_dev_rows_deployed_scale"]["rows_s_gt_t"] == 0
    assert abs(r["check2_deployed_scale"]["p_needed"] - 1.0) < 1e-9 and len(r["check4_per_fold_scale_approx"]["folds"]) == 5


@test
def t_guard_on_trainer_and_v2_bundle():
    import global_head.v3_train as VT
    from eval.v2_comparator import V2Photo
    d = tmpdir("guard"); p = os.path.join(d, "v3_pilot_sealed", "features"); os.makedirs(p); open(os.path.join(p, "index.jsonl"), "w").close()
    try:
        VT.Table([p], log=lambda *a: None); raise AssertionError("pilot folder not refused")
    except PermissionError:
        pass
    b = synth_bundle(d)
    try:
        V2Photo(b); raise AssertionError("non-frozen bundle accepted")
    except ValueError:
        pass
    real = os.path.join(V3, "..", "indicator_v2", "app", "models", "v2_bundle")
    if os.path.exists(os.path.join(real, "bundle.npz")):
        v = V2Photo(real); X = np.zeros((2, 1536))
        assert v.info()["p_threshold_equivalent"] > 1.0 and not v.original_decision(X + 50).any()


if __name__ == "__main__":
    tests = [t_families_v3, t_threshold_and_decisions, t_extract_v3_native_resume_merge, t_extract_integrity_and_guard, t_extract_v2_ext_stored_mode,
             t_trainer_rules, t_preflight_real_schema_missing_rows_recovery, t_protected_source_guard_and_e1, t_duplicate_sha256_conflict_and_weight, t_masks_empty_universe_quarantine_integrity,
             t_v2_threshold_check, t_guard_on_trainer_and_v2_bundle] + ([] if FAST else [t_run_end_to_end_approval_resume])
    for t in tests:
        t()
    ok = sum(v["ok"] for v in RESULTS.values()); print(f"{ok}/{len(RESULTS)} passed")
    json.dump({"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "results": RESULTS}, open(os.path.join(V3, "eval", "tests_v3_day3_results.json" if not FAST else "tests_v3_day3_fast_results.json"), "w"), indent=1)
    sys.exit(0 if ok == len(RESULTS) else 1)
