"""V3 Day 5 on the laptop CPU (approved spec config/v3_day5_spec.json 1.1): global refit, local scoring (stage A clean, stage B degraded
dev_eval negatives), fixed-weight fusion, operating point, isotonic calibration, partial-vs-full rule, G6.

Reused unchanged: the Day-3 Table / Experiment / trainer (global_head.v3_train, v3_cpu_resume.build + attach, E1, families) and its
features; the Day-4 local model (local_day4/models/local_model.pkl, sha-verified) and its feature code (d4local.cell_features); V2
fusion classes (fusion.aawf.SingleDetector / FixedWeight) and the S8 rule (fusion.fit._s8_threshold); v3data.g6_allowed_fp / ece.
Every fit and every dev_eval number refuses to run until config/approvals_v3.json holds day5_spec APPROVED with the current sha256.

Identity (D4-001 lesson): a local score is keyed by (pipeline, image sha256, condition); pipeline says how the pixels were made:
  v3native  V3 store original, EXIF + alpha as Day 3 (_open_rgb), conditions_v3 at native resolution     (Day-3 folder v3_dev)
  v2stored  V2 / V1 stored file, conditions (V2 code, V2 seeds)                                         (v2_traindev_v1, v2_v1_250src)
  v3stored  V2 / V1 stored file, conditions_v3 (the 6 codec conditions added on Day 3)                  (v2ext_*)
One file per unit, written atomically, verified after writing, never overwritten by another identity."""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import pickle
import sys
import threading
import time
from dataclasses import dataclass

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); V3 = os.path.dirname(os.path.dirname(HERE))
PKG = os.path.join(V3, "local_day3", "pkg")
for p in (os.path.join(V3, "laptop", "day4_local"), os.path.join(V3, "laptop", "day3_local")):
    if p not in sys.path:
        sys.path.insert(0, p)
import d4local as D4  # noqa: E402

SPEC = os.path.join(V3, "config", "v3_day5_spec.json"); APPROVALS = os.path.join(V3, "config", "approvals_v3.json")
LOCAL_MODEL_SHA = "76b4dd6af75820c3bb232e5936f646c049063ebe2dada71d12bbc6e641a806c7"
ROLES = ("calibration", "dev_eval"); NEG_SOURCES = ("open_images", "openfake_real", "community_forensics")
PIPE_OF = {"v3_dev": "v3native", "v2_traindev_v1": "v2stored", "v2_v1_250src": "v2stored", "v2ext_traindev_v1": "v3stored",
           "v2ext_v1_250src": "v3stored"}
Q_DETECT, Q_NOT, TIE = 97.5, 5.0, 0.01
WATCH_LOW_GB, WATCH_CRIT_GB, WATCH_HOLD_S = 1.0, 0.6, 20
jload, jdump, sha_file, Lock, _keep_awake, now = D4.jload, D4.jdump, D4.sha_file, D4.Lock, D4._keep_awake, D4.now


def h8(s):
    """The criteria hash (global_head.v3_train.h8): first 8 hex digits of sha256 as an integer."""
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


@dataclass
class Cfg:
    local: str = os.path.join(V3, "local_day5")
    threads: int = 8
    approval_override: str | None = None
    d4local: str = os.path.join(V3, "local_day4")

    @property
    def P(self):
        L = self.local
        return {k: os.path.join(L, v) for k, v in {"data": "data", "scores": "scores", "models": "models", "logs": "logs", "results": "results",
                                                   "tmp": "tmp", "eval": "eval"}.items()}

    def d4(self):
        return D4.Cfg(local=self.d4local, threads=self.threads)


# ------------------------------------------------------------------------------------------------------------ approval
def spec_sha():
    return sha_file(SPEC)


def require_approval(cfg):
    A = jload(cfg.approval_override or APPROVALS)["items"].get("day5_spec"); cur = spec_sha()
    if not A or A.get("status") != "APPROVED":
        raise PermissionError("config/v3_day5_spec.json is not approved (approvals_v3.json day5_spec): this step waits")
    if A.get("sha256") != cur:
        raise PermissionError(f"approved Day-5 spec sha {str(A.get('sha256'))[:12]} differs from the current file {cur[:12]}: approve again")
    return cur


# ------------------------------------------------------------------------------------------------------------ Day-3 objects
_D3 = {}


def day3(log=print):
    """The Day-3 Table + Experiment exactly as the trainer builds them (approvals, code integrity, E1, families), the chosen candidate,
    the trainer module and the cached universe features."""
    if "E" not in _D3:
        import d3local as D3L
        c3 = D3L.Cfg(); VT, CR, _ = D3L.activate(c3)
        E = CR.build(D3L.folders(c3), c3.P["out"], log=log)
        c = jload(os.path.join(c3.P["out"], "selection.json"))["chosen"]
        _D3.update(E=E, VT=VT, CR=CR, c=c, c3=c3)
    return _D3


# ------------------------------------------------------------------------------------------------------------ rows
def rows(cfg, log=print):
    """Every calibration / dev_eval photo row of the Day-3 table under a K_TRAIN_V3 condition (E1-excluded rows dropped), as arrays."""
    p = os.path.join(cfg.P["eval"], "rows.npz")
    if os.path.exists(p):
        z = np.load(p, allow_pickle=False); return {k: z[k] for k in z.files}
    d = day3(log); E = d["E"]; T = E.T; K = set(E.S["training"]["conditions"])
    sel = np.where(np.isin(T.role, ROLES) & (T.dom == "photo") & np.isin(T.cond, list(K)) & ~T.excluded)[0]
    fold = np.array([os.path.basename(os.path.normpath(T.folders[T.folder_of(i)])) for i in sel])
    unknown = sorted(set(fold) - set(PIPE_OF))
    if unknown:
        raise RuntimeError(f"feature folders without a pixel pipeline: {unknown}: stop")
    ek = np.array([str(T.rows[i].get("v1_edit_kind") or "") for i in sel]); gen = np.array([str(T.rows[i].get("generator") or "") for i in sel])
    cf4 = np.array(["combined" if "+" in c else f for c, f in zip(T.cond[sel], T.cfam[sel])])
    R = {"row": sel, "folder": fold, "pipe": np.array([PIPE_OF[f] for f in fold]), "sha": T.img[sel], "cond": T.cond[sel], "cfam": cf4,
         "role": T.role[sel], "kind": T.kind[sel], "src": T.src[sel], "cell": T.cell[sel], "y": T.y[sel], "group": T.group[sel],
         "ofold": T.ofold[sel], "possrc": np.array([VTpos(T.rows[i]) if T.kind[i] == "full" else str(T.rows[i].get("cell", "")) for i in sel]), "fam": T.fam[sel], "dup": T.dup_drop[sel], "edit_kind": ek,
         "generator": gen, "relfile": np.array([str(T.rows[i]["file"]) for i in sel]), "clean": T.cond[sel] == "clean"}
    os.makedirs(cfg.P["eval"], exist_ok=True); np.savez(p, **R)
    log(f"[rows] {len(sel)} calibration / dev_eval photo rows; pipelines { {k: int((R['pipe'] == k).sum()) for k in sorted(set(R['pipe']))} }")
    return R


def VTpos(r):
    return _D3["VT"].pos_source(r) if "VT" in _D3 else ""


def local_mask(R):
    """Rows needing a local score (spec rows): clean rows of both roles; degraded dev_eval rows of the mandatory negative sources."""
    a = R["clean"]
    b = (~R["clean"]) & (R["role"] == "dev_eval") & (R["kind"] == "neg") & np.isin(R["src"], NEG_SOURCES)
    return a, b


def units(cfg, stage, R=None):
    """Unique (pipe, sha, condition) units of a stage ('A' clean, 'B' degraded), sorted by image so one image is decoded once."""
    R = R or rows(cfg); a, b = local_mask(R); m = a if stage == "A" else b
    u = sorted({(p, s, c) for p, s, c in zip(R["pipe"][m], R["sha"][m], R["cond"][m])}, key=lambda t: (t[1], t[0], t[2]))
    return u


# ------------------------------------------------------------------------------------------------------------ images
def import_zip(cfg, zpath, log=print):
    """Extract the Colab Day-5 zip into LOCAL/data with sha256 verification (idempotent); checks free space first."""
    import shutil
    import zipfile
    D = cfg.P["data"]; os.makedirs(D, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        man = json.loads(z.read("day5_transfer_manifest.json"))
        if man.get("index_sha_mismatch"):
            raise RuntimeError("the Colab manifest reports sha mismatches: do not use this zip")
        need = sum(m["size"] for rel, m in man["files"].items() if not os.path.exists(os.path.join(D, *rel.split("/"))))
        free = shutil.disk_usage(D).free
        if need > free - 2 * 2 ** 30:
            raise RuntimeError(f"not enough space on D: ({free / 2**30:.1f} GB free, {need / 2**30:.1f} GB needed + 2 GB reserve)")
        n_new = n_ok = 0
        for rel, m in sorted(man["files"].items()):
            if rel.startswith("/") or ".." in rel.split("/"):
                raise RuntimeError(f"unsafe path in zip: {rel}")
            dst = os.path.join(D, *rel.split("/"))
            if os.path.exists(dst) and os.path.getsize(dst) == m["size"] and sha_file(dst) == m["sha256"]:
                n_ok += 1; continue
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with z.open(rel) as fi, open(dst + ".part", "wb") as fo:
                shutil.copyfileobj(fi, fo, 1 << 22)
            if sha_file(dst + ".part") != m["sha256"]:
                os.remove(dst + ".part"); raise RuntimeError(f"{rel}: sha256 differs after extraction: stop")
            os.replace(dst + ".part", dst); n_new += 1
        jdump(man, os.path.join(D, "day5_transfer_manifest.json"))
    log(f"[import] {len(man['files'])} files verified ({n_new} new, {n_ok} already present) -> {D}")
    return {"files": len(man["files"]), "new": n_new, "present": n_ok}


def image_paths(cfg):
    """sha256 -> local file, from the Day-4 and Day-5 transfer manifests (files verified at import, re-verified when read)."""
    out = {}
    for base, name in ((os.path.join(cfg.d4local, "data"), "day4_transfer_manifest.json"), (cfg.P["data"], "day5_transfer_manifest.json")):
        p = os.path.join(base, name)
        if os.path.exists(p):
            for rel, m in jload(p)["files"].items():
                out.setdefault(m["sha256"], os.path.join(base, *rel.split("/")))
    return out


def _open_rgb(b):
    """Day-3 v3native decoding (features/run_extract_v3._open_rgb, copied verbatim): EXIF orientation, alpha on white."""
    from PIL import Image, ImageOps
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(b)))
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA"); bg = Image.new("RGBA", img.size, (255, 255, 255, 255)); img = Image.alpha_composite(bg, img)
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _stored_rgb(b):
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))


def condition_image(pipe, cond, b, sha):
    """The condition image at native (v3native) or stored resolution, made by the same code path as the Day-3 / V2 features."""
    D4.activate()
    if pipe == "v3native":
        from processing import conditions_v3 as K
        return K.apply(cond, _open_rgb(b), sha, "dev")
    if pipe == "v2stored":
        from processing import conditions as K
        return K.apply(cond, _stored_rgb(b), sha, "dev")
    from processing import conditions_v3 as K
    return K.apply(cond, _stored_rgb(b), sha, "dev")


def global_input(pipe, img):
    """What the Day-3 global features saw: v3native = normalise(condition image); stored pipelines = the condition image itself."""
    if pipe == "v3native":
        D4.activate()
        from processing.normalise import normalise
        return normalise(img)
    return img


# ------------------------------------------------------------------------------------------------------------ parity precheck
def parity(cfg, log=print, n_deg=3, n_clean=51, require_all=True):
    """Spec condition_parity_precheck: dino_b single embedding recomputed from re-created pixels vs the stored Day-3 feature.
    Degraded: n_deg dev_eval negative images per (pipeline, condition); clean: n_clean rows spread over the pipelines.
    Pass per (pipeline, condition): p95 of max|difference| <= 2 x p95 of the clean rows of the same pipeline."""
    require_approval(cfg); D4.activate()
    from features.extract import load, views, embed
    R = rows(cfg); E = day3(log)["E"]; paths = image_paths(cfg); m, _ = load("dino_b"); import torch; torch.set_num_threads(cfg.threads)
    order = lambda i: h8(f"aawf_v3|d5parity|{R['sha'][i]}|{R['cond'][i]}")  # noqa: E731
    have = np.array([s in paths for s in R["sha"]])
    pick = {}
    for pipe in sorted(set(R["pipe"])):
        for c in sorted(set(R["cond"][R["pipe"] == pipe])):
            if c == "clean":
                continue
            ii = np.where((R["pipe"] == pipe) & (R["cond"] == c) & (R["role"] == "dev_eval") & (R["kind"] == "neg") & have & ~R["dup"])[0]
            pick[(pipe, c)] = sorted(ii, key=order)[:n_deg]
    # the v2ext folders hold no clean row: their clean image is the stored file itself, i.e. the v2stored clean row (same file, same
    # decoding), so v3stored uses the v2stored clean rows as its reference
    REF = {"v3native": "v3native", "v2stored": "v2stored", "v3stored": "v2stored"}
    pipes = sorted({REF[p] for p, _ in pick}); per = max(1, n_clean // max(1, len(pipes)))
    for pipe in pipes:
        ii = np.where((R["pipe"] == pipe) & R["clean"] & have & ~R["dup"])[0]; pick[(pipe, "clean")] = sorted(ii, key=order)[:per]
    res = {}; t0 = time.time()
    for (pipe, c), ii in sorted(pick.items()):
        d = []
        for i in ii:
            b = open(paths[R["sha"][i]], "rb").read()
            if hashlib.sha256(b).hexdigest() != R["sha"][i]:
                raise RuntimeError("image sha256 mismatch: stop")
            x = global_input(pipe, condition_image(pipe, c, b, R["sha"][i]))
            e = np.asarray(embed(m, "dino", views(x, "single", "dino"), "cpu")["emb"], np.float64).ravel()
            s = np.asarray(E.T.array("dino_b__single__emb", np.array([R["row"][i]])), np.float64).ravel()
            d.append(float(np.abs(e - s).max()))
        res[f"{pipe}|{c}"] = {"n": len(d), "max_abs_diff": d, "p95": float(np.percentile(d, 95)) if d else None}
    out = {"at": now(), "spec_sha256": spec_sha(), "seconds": round(time.time() - t0, 1), "conditions": {}, "complete": True}
    for (pipe, c), ii in sorted(pick.items()):
        if c == "clean":
            continue
        ref = res[f"{REF[pipe]}|clean"]["p95"]; r = res[f"{pipe}|{c}"]
        ok = r["n"] == n_deg and ref is not None and r["p95"] <= 2 * ref
        out["conditions"][f"{pipe}|{c}"] = {**r, "clean_reference": REF[pipe], "clean_p95": ref, "limit": None if ref is None else 2 * ref, "pass": bool(ok)}
        out["complete"] &= r["n"] == n_deg
    out["clean"] = {k: v for k, v in res.items() if k.endswith("|clean")}
    out["pass"] = bool(out["complete"] and all(v["pass"] for v in out["conditions"].values())) if require_all else None
    out["failing"] = [k for k, v in out["conditions"].items() if not v["pass"]]
    jdump(out, os.path.join(cfg.P["logs"], "parity_precheck.json"))
    log(f"[parity] {len(out['conditions'])} (pipeline, condition) pairs; complete {out['complete']}; failing {out['failing']}; "
        f"clean p95 { {k.split('|')[0]: round(v['p95'], 5) for k, v in out['clean'].items() if v['p95'] is not None} }")
    return out


# ------------------------------------------------------------------------------------------------------------ local scoring
def local_model(cfg):
    p = os.path.join(cfg.d4local, "models", "local_model.pkl")
    if sha_file(p) != LOCAL_MODEL_SHA:
        raise RuntimeError("Day-4 local model sha256 differs from the approved spec: stop")
    m = pickle.load(open(p, "rb"))
    if m.get("feature_set") != "b224":
        raise RuntimeError("local model is not b224: stop")
    return m


def unit_path(cfg, pipe, sha, cond):
    return os.path.join(cfg.P["scores"], pipe, sha[:2], sha, cond.replace("+", "_plus_") + ".npz")


def unit_ok(cfg, pipe, sha, cond):
    p = unit_path(cfg, pipe, sha, cond)
    if not os.path.exists(p):
        return False
    try:
        with np.load(p) as z:
            return bool(z["ident"].item() == f"{pipe}|{sha}|{cond}" and np.isfinite(z["score"].item()))
    except Exception:  # noqa: BLE001
        return False


def save_unit(cfg, pipe, sha, cond, arr):
    p = unit_path(cfg, pipe, sha, cond); ident = f"{pipe}|{sha}|{cond}"; os.makedirs(os.path.dirname(p), exist_ok=True)
    if os.path.exists(p):
        try:
            with np.load(p) as z:
                other = z["ident"].item()
        except Exception:  # noqa: BLE001
            other = None
        if other is not None and other != ident:
            raise RuntimeError(f"{p} holds another unit ({other}): refusing to overwrite")
    with open(p + ".part", "wb") as f:
        np.savez(f, ident=np.array(ident), **arr)
    os.replace(p + ".part", p)
    if not unit_ok(cfg, pipe, sha, cond):
        raise RuntimeError(f"{ident}: saved score does not verify: stop")


def score_image(cfg, M, pipe, sha, conds, b):
    """Local b224 scores of one image under `conds` (Day-4 features and model, unchanged)."""
    out = {}
    for c in conds:
        img = condition_image(pipe, c, b, sha); sq = D4.centre_square(img); s = sq.shape[0]
        X = D4.cell_features(cfg.d4(), "b224", sq); p = M["model"].predict_proba(X.astype(np.float16).astype(np.float32))[:, 1]
        arr = {"score": np.float64(D4.image_score(p, "b224")), "side": np.int32(s), "n": np.int32(D4.n_cells_side(s))}
        if c == "clean":
            arr["probs"] = p.astype(np.float16)
        out[c] = arr
    return out


def _side(path, pipe):
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        w, h = (ImageOps.exif_transpose(im).size if pipe == "v3native" else im.size)
    return min(w, h)


def sizes(cfg, U, paths, log=print):
    p = os.path.join(cfg.P["logs"], "sizes.json"); S = jload(p) if os.path.exists(p) else {}; new = 0
    for pipe, sha, _ in U:
        k = f"{pipe}|{sha}"
        if k not in S and sha in paths:
            S[k] = _side(paths[sha], pipe); new += 1
    if new:
        jdump(S, p)
    return S


def cost(side):
    return D4.cost_units({"square_side": max(224, int(side))}, "b224")


def status(cfg, stages=("A", "B")):
    R = rows(cfg); out = {}
    for st in stages:
        U = units(cfg, st, R); done = sum(unit_ok(cfg, *u) for u in U)
        out[st] = {"units": len(U), "verified": done, "complete": done == len(U), "percent": round(100 * done / max(1, len(U)), 1)}
    return out


def require_complete(cfg, stages):
    s = status(cfg, stages)
    bad = {k: v for k, v in s.items() if not v["complete"]}
    if bad:
        raise RuntimeError(f"local scores incomplete {bad}: run score (fits / measurements refused)")
    return s


def require_parity(cfg):
    p = os.path.join(cfg.P["logs"], "parity_precheck.json"); P = jload(p) if os.path.exists(p) else {}
    if not P.get("pass"):
        raise RuntimeError(f"condition parity precheck has not passed (failing {P.get('failing')}): stop")


def require_fusion(cfg):
    """Fusion must exist, match its record and the approved spec BEFORE stage B starts and before G6."""
    p, r = os.path.join(cfg.P["models"], "fusion.pkl"), os.path.join(cfg.P["eval"], "fusion.json")
    if not (os.path.exists(p) and os.path.exists(r)):
        raise RuntimeError("fusion is not fitted yet: run fuse (stage A) first")
    F = jload(r)
    if F.get("model_sha256") != sha_file(p) or F.get("spec_sha256") != spec_sha() or not F["checks"]["pass"]:
        raise RuntimeError("the fusion model does not match its record, the approved spec or its checks: rerun fuse")


def score(cfg, stage, log=print, max_images=None, roles=None, only_available=False):
    """Resumable at (image, condition) level. Progress = VERIFIED units on disk; ETA from per-unit cost (image side) and measured rate."""
    require_approval(cfg); import torch; torch.set_num_threads(cfg.threads)
    R = rows(cfg, log); U = units(cfg, stage, R)
    if roles:
        keep = {(p, s, c) for p, s, c, r in zip(R["pipe"], R["sha"], R["cond"], R["role"]) if r in roles}; U = [u for u in U if u in keep]
    paths = image_paths(cfg)
    if only_available:                                          # tests before the transfer only (never the full run)
        U = [u for u in U if u[1] in paths]
    miss = sorted({s for _, s, _ in U if s not in paths})
    if miss:
        raise RuntimeError(f"{len(miss)} images not on the laptop (import the Day-5 zip first)")
    S = sizes(cfg, U, paths, log); M = local_model(cfg)
    todo = {}
    for u in U:
        if not unit_ok(cfg, *u):
            todo.setdefault((u[0], u[1]), []).append(u[2])
    items = sorted(todo.items(), key=lambda kv: kv[0][1])[:max_images]
    W_all = sum(cost(S[f"{p}|{s}"]) for p, s, _ in U); W_left = sum(cost(S[f"{p}|{s}"]) * len(cs) for (p, s), cs in todo.items())
    W_run = sum(cost(S[f"{p}|{s}"]) * len(cs) for (p, s), cs in items); v0 = len(U) - sum(len(cs) for cs in todo.values())
    log(f"[score {stage}] {len(U)} units ({len({s for _, s, _ in U})} images); verified {v0}; {len(items)} images with work in this run")
    stop = threading.Event()

    def watch():
        low = None
        while not stop.wait(5):
            a = D4._avail_gb()
            if a < WATCH_CRIT_GB:
                low = low or time.time()
                if time.time() - low > WATCH_HOLD_S:
                    log(f"[score] RAM available {a:.2f} GB for {WATCH_HOLD_S} s: stopping safely (saved units are kept; rerun resumes)"); os._exit(3)
            else:
                low = None
    threading.Thread(target=watch, daemon=True).start(); _keep_awake(True); t0 = time.time(); w = 0.0; saved = 0
    try:
        with Lock(os.path.join(cfg.P["logs"], "score.lock")):
            for i, ((pipe, sha), cs) in enumerate(items):
                while D4._avail_gb() < WATCH_LOW_GB:
                    log(f"[score] RAM available {D4._avail_gb():.2f} GB < {WATCH_LOW_GB}: waiting"); time.sleep(15)
                b = open(paths[sha], "rb").read()
                if hashlib.sha256(b).hexdigest() != sha:
                    raise RuntimeError(f"image {sha[:12]} fails its sha256: re-import")
                for c, arr in score_image(cfg, M, pipe, sha, cs, b).items():
                    save_unit(cfg, pipe, sha, c, arr); saved += 1
                w += cost(S[f"{pipe}|{sha}"]) * len(cs); el = time.time() - t0
                if i % 10 == 0 or i == len(items) - 1:
                    eta = el / w * (W_run - w) if w else float("nan")
                    log(f"[score {stage}] {i + 1}/{len(items)} images | verified {v0 + saved}/{len(U)} units "
                        f"({100 * (v0 + saved) / max(1, len(U)):.1f} %, work {100 * (1 - (W_left - w) / max(W_all, 1)):.1f} %) | "
                        f"elapsed {el / 3600:.2f} h | remaining about {eta / 3600:.2f} h (finish {time.strftime('%a %H:%M', time.localtime(time.time() + eta))})")
    finally:
        stop.set(); _keep_awake(False)
    ver = int(sum(unit_ok(cfg, *u) for u in U))
    rep = {"at": now(), "stage": stage, "units": len(U), "verified_before": v0, "saved": saved, "verified_after": ver, "complete": ver == len(U),
           "seconds": round(time.time() - t0, 1), "images": len(items), "threads": cfg.threads}
    p = os.path.join(cfg.P["logs"], "score_runs.jsonl"); os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "a") as f:
        f.write(json.dumps(rep, default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n")
    log(f"[score {stage}] verified on disk {ver}/{len(U)} -> {'COMPLETE' if rep['complete'] else 'INCOMPLETE'}")
    if max_images is None and roles is None and not only_available and not rep["complete"]:
        raise RuntimeError(f"stage {stage} ended with {len(U) - ver} unverified units: stop")
    return rep


def bench(cfg, n=12, log=print):
    """Real-data rate: n images spread over pipelines and sizes, scored under the conditions each needs (nothing stored); hours per stage."""
    require_approval(cfg); import torch; torch.set_num_threads(cfg.threads)
    R = rows(cfg, log); paths = image_paths(cfg); M = local_model(cfg); out = {}
    UA, UB = units(cfg, "A", R), units(cfg, "B", R); S = sizes(cfg, UA + UB, paths, log)
    have = [(p, s) for p, s in sorted({(p, s) for p, s, _ in UB}) if s in paths]
    pick = []
    for pipe in sorted({p for p, _ in have}):
        cand = sorted([x for x in have if x[0] == pipe], key=lambda x: S[f"{x[0]}|{x[1]}"])
        pick += [cand[int(round(q * (len(cand) - 1)))] for q in np.linspace(0, 1, max(1, n // 3))] if cand else []
    conds = {}
    for p, s, c in UB:
        conds.setdefault((p, s), []).append(c)
    rate = []
    score_image(cfg, M, *pick[0], ["clean"], open(paths[pick[0][1]], "rb").read())          # warm-up / model load
    for p, s in pick:
        b = open(paths[s], "rb").read(); cs = ["clean"] + conds[(p, s)]; t = time.time(); score_image(cfg, M, p, s, cs, b); dt = time.time() - t
        rate.append({"pipe": p, "side": S[f"{p}|{s}"], "units": len(cs), "seconds": round(dt, 2), "per_cost": dt / (cost(S[f"{p}|{s}"]) * len(cs))})
    pc = float(np.median([r["per_cost"] for r in rate]))
    known = lambda U: [u for u in U if f"{u[0]}|{u[1]}" in S]  # noqa: E731
    hA = sum(cost(S[f"{p}|{s}"]) for p, s, _ in known(UA)) * pc / 3600; hB = sum(cost(S[f"{p}|{s}"]) for p, s, _ in known(UB)) * pc / 3600
    out = {"at": now(), "threads": cfg.threads, "images": rate, "per_cost_unit_s": pc, "units": {"A": len(UA), "B": len(UB)},
           "units_with_known_size": {"A": len(known(UA)), "B": len(known(UB))}, "hours": {"A": round(hA, 2), "B": round(hB, 2)},
           "complete_sizes": len(known(UA)) == len(UA) and len(known(UB)) == len(UB)}
    jdump(out, os.path.join(cfg.P["logs"], "bench_day5.json"))
    log(f"[bench] {len(rate)} images; stage A {out['hours']['A']} h ({len(UA)} units), stage B {out['hours']['B']} h ({len(UB)} units)"
        + ("" if out["complete_sizes"] else " [sizes known only for images on the laptop: import the Day-5 zip for the full estimate]"))
    return out


def fusion_mask(R):
    """The only rows any fusion / threshold / isotonic / partial-vs-full fit may use: clean calibration photo rows, weighted once."""
    return (R["role"] == "calibration") & R["clean"] & ~R["dup"]


def require_g6_coverage(R):
    """The rows table itself must hold every G6 row: each dev_eval negative image of each mandatory source, clean + all degraded K_TRAIN_V3
    conditions. Refuses if one is absent, so a filtered table can never shrink the evaluation silently."""
    D4.activate()
    from processing.conditions_v3 import K_TRAIN_V3
    neg = (R["role"] == "dev_eval") & (R["kind"] == "neg") & np.isin(R["src"], NEG_SOURCES); got = {}
    for s, k, c in zip(R["sha"][neg], R["src"][neg], R["cond"][neg]):
        got.setdefault((str(k), str(s)), set()).add(str(c))
    gaps = {k: sorted(set(K_TRAIN_V3) - v) for k, v in got.items() if set(K_TRAIN_V3) - v}
    if gaps or {k for k, _ in got} != set(NEG_SOURCES):
        raise RuntimeError(f"G6 rows incomplete: {len(gaps)} dev_eval negative images lack conditions (e.g. {list(gaps.items())[:2]}): stop")
    return {"images": len(got), "conditions": len(K_TRAIN_V3)}


def local_scores(cfg, R, mask):
    """Local image score of exactly the rows in `mask` (NaN elsewhere). The caller names its rows: fusion passes calibration clean rows,
    G6 its dev_eval rows (D5-001: loading 'every row of both stages' here made fusion read stage B scores that did not exist yet).
    Completeness is checked for ALL requested units before any score is loaded; nothing is filled in or skipped."""
    mask = np.asarray(mask, bool); a, b = local_mask(R)
    if (mask & ~(a | b)).any():
        raise RuntimeError(f"{int((mask & ~(a | b)).sum())} requested rows have no local score in the approved spec: stop")
    U = sorted({(str(p), str(s), str(c)) for p, s, c in zip(R["pipe"][mask], R["sha"][mask], R["cond"][mask])})
    miss = [u for u in U if not unit_ok(cfg, *u)]
    if miss:
        raise RuntimeError(f"local scores incomplete: {len(miss)} of {len(U)} required units missing or invalid (e.g. {'|'.join(miss[0])}): "
                           "nothing loaded; run the scoring stage")
    l = np.full(len(R["row"]), np.nan)
    for i in np.where(mask)[0]:
        p = unit_path(cfg, R["pipe"][i], R["sha"][i], R["cond"][i])
        with np.load(p) as z:
            if z["ident"].item() != f"{R['pipe'][i]}|{R['sha'][i]}|{R['cond'][i]}":
                raise RuntimeError("score identity mismatch: stop")
            l[i] = float(z["score"])
    return l


# ------------------------------------------------------------------------------------------------------------ global head
def global_fit(cfg, log=print):
    """Spec inputs.global_head: the Day-3 chosen candidate refitted on ALL train-role fitting rows (E.fit_base: augmentation rows, CF cap,
    photo head), with the Day-3 trainer, from the cached Day-3 features; then the logit of every calibration / dev_eval row."""
    require_approval(cfg); import torch; torch.set_num_threads(cfg.threads)
    mp = os.path.join(cfg.P["models"], "global_head.pkl"); sp = os.path.join(cfg.P["eval"], "global_scores.npz")
    d = day3(log); E, VT, CR, c, c3 = d["E"], d["VT"], d["CR"], d["c"], d["c3"]; R = rows(cfg, log)
    rec_p = os.path.join(cfg.P["models"], "global_head.json")
    if os.path.exists(rec_p) and os.path.exists(sp):
        rec = jload(rec_p)
        if rec.get("spec_sha256") == spec_sha() and sha_file(mp) == rec.get("model_sha256") and rec.get("candidate") == c["name"]:
            log(f"[global] refit found ({c['name']}): kept"); return rec
    t0 = time.time()
    if not CR.attach(E, c["feature"], c3.P["xcache"]):
        log("[global] no verified feature cache: computing the universe features (minutes)")
    X = E.X(c["feature"]); m = E.fit_base(c); y = E.u["y"]
    clf = VT.make_clf(c).fit(np.asarray(X[m], np.float32), y[m]); t_fit = time.time() - t0
    os.makedirs(cfg.P["models"], exist_ok=True)
    with open(mp + ".part", "wb") as f:
        pickle.dump(clf, f)
    os.replace(mp + ".part", mp)
    keys = CR.feature_keys(E.S, c["feature"]); g = np.zeros(len(R["row"]))
    for a in range(0, len(g), 8192):
        g[a:a + 8192] = clf.score(E.T.feature(keys, R["row"][a:a + 8192]))
    np.savez(sp, row=R["row"], g=g)
    clf2 = pickle.load(open(mp, "rb")); chk = R["row"][:256]
    if not np.allclose(clf2.score(E.T.feature(keys, chk)), g[:256], atol=1e-6):
        raise RuntimeError("reloaded global head scores differ: stop")
    rec = {"at": now(), "spec_sha256": spec_sha(), "candidate": c["name"], "candidate_spec": c, "fit_rows": int(m.sum()),
           "fit_images": int(len(set(E.u["img"][m]))), "positives": int(y[m].sum()), "trainer_sha256": VT.file_sha(VT.__file__),
           "day3_spec_sha256": E.S["_sha"], "threads": cfg.threads, "torch": torch.__version__, "fit_seconds": round(t_fit, 1),
           "model_sha256": sha_file(mp), "scores_sha256": sha_file(sp), "rows_scored": int(len(g)),
           "note": "MLP refits are not bit-reproducible across machines / thread counts (Day-3 one-image refit note); this laptop refit is the deployed head"}
    jdump(rec, rec_p); log(f"[global] {c['name']} refitted on {rec['fit_rows']} rows ({rec['fit_images']} images) in {t_fit:.0f} s; {len(g)} rows scored")
    return rec


def global_scores(cfg, R=None):
    R = R or rows(cfg); z = np.load(os.path.join(cfg.P["eval"], "global_scores.npz"))
    if not np.array_equal(z["row"], R["row"]):
        raise RuntimeError("global scores are not aligned with the rows table: stop")
    return z["g"]


# ------------------------------------------------------------------------------------------------------------ fusion + calibration (calibration role only)
def _aawf():
    D4.activate()
    from fusion.aawf import SingleDetector, FixedWeight
    from fusion.fit import _s8_threshold
    return SingleDetector, FixedWeight, _s8_threshold


def make(name):
    SingleDetector, FixedWeight, _ = _aawf()
    return SingleDetector(0, "global_only") if name == "global_only" else FixedWeight(1.0)


def t_detect_of(s, src, kind):
    per = {k: float(np.percentile(s[(kind == "neg") & (src == k)], Q_DETECT)) for k in NEG_SOURCES if ((kind == "neg") & (src == k)).any()}
    if set(per) != set(NEG_SOURCES):
        raise RuntimeError(f"calibration lacks clean negatives of {set(NEG_SOURCES) - set(per)}: stop")
    return max(per.values()), per


def fuse(cfg, log=print):
    """Spec fusion / operating_point / calibration / partial_vs_full, fitted on CALIBRATION clean photo rows only."""
    require_approval(cfg); require_complete(cfg, ("A",))
    from sklearn.isotonic import IsotonicRegression
    _, _, s8 = _aawf(); R = rows(cfg, log); m = fusion_mask(R); g = global_scores(cfg, R); l = local_scores(cfg, R, m)
    if set(R["role"][m]) != {"calibration"} or set(R["cond"][m]) != {"clean"}:
        raise RuntimeError("fusion rows are not clean calibration rows only: stop")
    Z = np.c_[g[m], l[m]]; y = R["y"][m].astype(int); kind, src, fold = R["kind"][m], R["src"][m], R["ofold"][m]
    if np.isnan(Z).any():
        raise RuntimeError("missing scores on calibration rows: stop")
    oof = {}; res = {}
    for name in ("global_only", "fixed_weight"):
        s = np.full(len(y), np.nan)
        for i in range(5):
            tr, te = fold != i, fold == i
            s[te] = make(name).fit(Z[tr], None, None, y[tr]).score(Z[te], None)
        td, per = t_detect_of(s, src, kind); oof[name] = s
        res[name] = {"t_detect": td, "per_source_97.5": per, "tpr_all_ai": float((s[y == 1] >= td).mean()),
                     "tpr_partial": float((s[kind == "partial"] >= td).mean()), "tpr_full": float((s[kind == "full"] >= td).mean())}
    chosen = "global_only" if res["global_only"]["tpr_all_ai"] > res["fixed_weight"]["tpr_all_ai"] + TIE else "fixed_weight"
    s = oof[chosen]; td = res[chosen]["t_detect"]; tn = float(np.percentile(s[y == 1], Q_NOT))
    final = make(chosen).fit(Z, None, None, y); sf = final.score(Z, None)
    iso = IsotonicRegression(increasing=True, out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(s, y)
    # partial vs full (S8 rule, V2 code) on calibration rows decided 'AI involved' by the out-of-fold fused score
    det = s >= td; part = (kind == "partial") & (R["edit_kind"][m] != "ai_regenerated"); full = kind == "full"
    lm = l[m]; tp = s8(lm, part, full, det & (part | full), higher=True); tf = s8(lm, full, part, det & (part | full), higher=False)
    # scale and reachability checks (owner safeguard 9)
    neg_rate_final = {k: float((sf[(kind == "neg") & (src == k)] >= td).mean()) for k in NEG_SOURCES}
    checks = {"score_scale": "fixed_weight: logistic-regression decision function on standardised [g, l]; global_only: standardised g; thresholds and "
                             "isotonic fitted on the SAME score type (out-of-fold), applied to the final refit's scores",
              "t_detect_inside_final_range": bool(sf.min() < td < sf.max()), "t_not_inside_final_range": bool(sf.min() < tn < sf.max()),
              "uncertain_band_nonempty": bool(tn < td), "oof_vs_final_quantiles": {q: [float(np.percentile(s, q)), float(np.percentile(sf, q))] for q in (5, 50, 95, 97.5)},
              "final_in_sample_fpr_at_t_detect": neg_rate_final, "isotonic_range": [float(iso.predict([sf.min()])[0]), float(iso.predict([sf.max()])[0])],
              "partial_rule_enabled": tp is not None, "full_rule_enabled": tf is not None}
    checks["pass"] = bool(checks["t_detect_inside_final_range"] and checks["t_not_inside_final_range"] and max(neg_rate_final.values()) <= 0.10)
    obj = {"chosen": chosen, "model": final, "isotonic": iso, "t_detect": td, "t_not": tn, "t_partial": tp, "t_full": tf}
    os.makedirs(cfg.P["models"], exist_ok=True); mp = os.path.join(cfg.P["models"], "fusion.pkl")
    with open(mp + ".part", "wb") as f:
        pickle.dump(obj, f)
    os.replace(mp + ".part", mp)
    rep = {"at": now(), "spec_sha256": spec_sha(), "rows": int(m.sum()), "positives": int(y.sum()), "negatives_by_source": {k: int(((kind == "neg") & (src == k)).sum()) for k in NEG_SOURCES},
           "candidates": res, "chosen": chosen, "rule": f"fixed_weight unless global_only TPR > fixed_weight TPR + {TIE}",
           "weights": getattr(final, "weights", None), "t_detect": td, "t_not": tn, "t_partial": tp, "t_full": tf, "checks": checks,
           "model_sha256": sha_file(mp), "local_model_sha256": LOCAL_MODEL_SHA, "global_head_sha256": sha_file(os.path.join(cfg.P["models"], "global_head.pkl"))}
    jdump(rep, os.path.join(cfg.P["eval"], "fusion.json"))
    log(f"[fuse] chosen {chosen} (TPR all AI: global {res['global_only']['tpr_all_ai']:.3f}, fixed {res['fixed_weight']['tpr_all_ai']:.3f}); "
        f"t_detect {td:.4f}, t_not {tn:.4f}; partial rule {'on' if tp else 'off'}, full rule {'on' if tf else 'off'}; checks {'PASS' if checks['pass'] else 'FAIL'}")
    if not checks["pass"]:
        raise RuntimeError("threshold reachability / scale check failed: stop and ask the owner (no dev_eval number computed)")
    return rep


def apply_fusion(obj, g, l):
    s = obj["model"].score(np.c_[g, l], None); p = obj["isotonic"].predict(s)
    dec = np.where(s >= obj["t_detect"], "ai", np.where(s < obj["t_not"], "no_ai", "uncertain"))
    typ = np.full(len(s), "", object)
    ai = dec == "ai"; tp, tf = obj["t_partial"], obj["t_full"]
    typ[ai] = "undetermined"
    if tp:
        typ[ai & (l >= tp["threshold"])] = "partial"
    if tf:
        typ[ai & (typ == "undetermined") & (l <= tf["threshold"])] = "full"
    return s, p, dec, typ


# ------------------------------------------------------------------------------------------------------------ G6 (dev_eval)
def _cp(k, n):
    D4.activate()
    from eval.stats import cp
    return cp(k, n)


def g6(cfg, log=print):
    """Criteria G6 on dev_eval only, plus the descriptive report (owner safeguard 11)."""
    require_approval(cfg); require_g6_coverage(rows(cfg, log)); require_complete(cfg, ("A", "B")); require_parity(cfg); require_fusion(cfg)
    D4.activate()                                               # every gate above passes before any dev_eval score is loaded
    import v3data
    from sklearn.metrics import roc_auc_score
    obj = pickle.load(open(os.path.join(cfg.P["models"], "fusion.pkl"), "rb")); fr = jload(os.path.join(cfg.P["eval"], "fusion.json"))
    if sha_file(os.path.join(cfg.P["models"], "fusion.pkl")) != fr["model_sha256"]:
        raise RuntimeError("fusion model differs from its record: stop")
    R = rows(cfg, log); g = global_scores(cfg, R); a, b = local_mask(R); dv = (R["role"] == "dev_eval") & (a | b) & ~R["dup"]
    l = local_scores(cfg, R, dv)
    s, p, dec, typ = apply_fusion(obj, g[dv], l[dv]); r = {k: v[dv] for k, v in R.items()}; cl = r["clean"]; y = r["y"].astype(int)
    out = {"gate": "G6", "at": now(), "spec_sha256": spec_sha(), "fusion": fr["chosen"], "t_detect": obj["t_detect"], "t_not": obj["t_not"]}
    fp = {}
    for k in NEG_SOURCES:
        mm = cl & (r["kind"] == "neg") & (r["src"] == k); n = int(mm.sum()); kk = int((dec[mm] == "ai").sum()); al = v3data.g6_allowed_fp(n)
        lo, up = _cp(kk, n) if n else (None, None)
        fp[k] = {"n": n, "k": kk, "fpr": kk / n if n else None, "cp95": [lo, up], "allowed": al, "met": al is not None and kk <= al,
                 "uncertain": int((dec[mm] == "uncertain").sum())}
    fam = {}
    for k in NEG_SOURCES:
        for f in sorted(set(r["cfam"][(r["kind"] == "neg") & (r["src"] == k)])):
            mm = (r["kind"] == "neg") & (r["src"] == k) & (r["cfam"] == f); n = int(mm.sum()); kk = int((dec[mm] == "ai").sum())
            fam[f"{k}|{f}"] = {"n": n, "k": kk, "fpr": kk / n if n else None, "cp95": list(_cp(kk, n)) if n else None, "met": n > 0 and kk / n <= 0.10}
    e = float(v3data.ece(p[cl], y[cl]))
    out.update({"clean_fpr_per_source": fp, "fpr_source_x_family": fam, "ece": e, "ece_n": int(cl.sum()), "ece_met": e <= 0.05})
    out["met"] = bool(all(v["met"] for v in fp.values()) and all(v["met"] for v in fam.values()) and out["ece_met"])
    # descriptive
    flag = dec == "ai"
    def prf(mask):
        t, f_ = y[mask] == 1, flag[mask]; tp_, fp_, fn_ = int((t & f_).sum()), int((~t & f_).sum()), int((t & ~f_).sum())
        pr = tp_ / (tp_ + fp_) if tp_ + fp_ else None; rc = tp_ / (tp_ + fn_) if tp_ + fn_ else None
        return {"precision": pr, "recall": rc, "f1": (2 * pr * rc / (pr + rc)) if pr and rc else None, "tp": tp_, "fp": fp_, "fn": fn_,
                "tn": int((~t & ~f_).sum())}
    conf = {t: {d: int(((y[cl] == (1 if t == "ai_involved" else 0)) & (dec[cl] == d)).sum()) for d in ("ai", "uncertain", "no_ai")}
            for t in ("ai_involved", "not_ai")}
    sure = cl & (dec != "uncertain")
    auc = lambda sc, mm: float(roc_auc_score(y[mm], sc[mm])) if len(set(y[mm])) == 2 else None  # noqa: E731
    gl = g[dv]; lo_ = l[dv]
    pos_tab = {}
    for key in sorted(set(r["possrc"][cl & (y == 1)]) | set(r["kind"][cl & (y == 1)])):
        mm = cl & (y == 1) & ((r["possrc"] == key) | (r["kind"] == key))
        pos_tab[key] = {"n": int(mm.sum()), "tpr": float(flag[mm].mean()), "uncertain": float((dec[mm] == "uncertain").mean()),
                        "tpr_ci95": list(_cp(int(flag[mm].sum()), int(mm.sum())))}
    typ_tab = {}
    for k in ("partial", "full"):
        mm = cl & (r["kind"] == k) & flag
        typ_tab[k] = {t: int((typ[mm] == t).sum()) for t in ("partial", "full", "undetermined")}
    out["descriptive"] = {
        "roc_auc_clean": {"fused": auc(s, cl), "global_only_score": auc(gl, cl), "local_only_score": auc(lo_, cl)},
        "confusion_clean_3way": conf, "prf_clean_uncertain_as_not_flagged": prf(cl), "prf_clean_excluding_uncertain": prf(sure),
        "uncertain_rate_clean": float((dec[cl] == "uncertain").mean()), "tpr_per_positive_source": pos_tab,
        "partial_vs_full_among_detected": typ_tab,
        "fpr_A_reenc_clean": float(flag[cl & (r["cell"] == "A_reenc")].mean()) if (cl & (r["cell"] == "A_reenc")).any() else None,
        "v1_P_ai_regenerated_tpr": float(flag[cl & (r["edit_kind"] == "ai_regenerated")].mean()) if (cl & (r["edit_kind"] == "ai_regenerated")).any() else None}
    out["descriptive"]["global_only_at_own_threshold"] = _global_only_descr(cfg, R, g, dv)
    out["descriptive"]["v2_bundle_original_operating_point"] = _v2_descr(cfg, R, dv, log)
    out["descriptive"]["local_pixel_f1_dev_eval"] = _pixel_f1(cfg, R, dv, log)
    jdump(out, os.path.join(cfg.P["eval"], "G6.json"))
    np.savez_compressed(os.path.join(cfg.P["eval"], "dev_eval_decisions.npz"), row=R["row"][dv], s=s, p=p, dec=dec.astype(str), typ=typ.astype(str))
    log(f"[G6] {'MET' if out['met'] else 'NOT MET'}: clean FPR " + ", ".join(f"{k} {v['k']}/{v['n']} (allowed {v['allowed']})" for k, v in fp.items())
        + f"; families failing {[k for k, v in fam.items() if not v['met']]}; ECE {e:.4f}")
    return out


def _global_only_descr(cfg, R, g, dv):
    """Descriptive: the global head alone with the same calibration rule (97.5th percentile max over sources), on dev_eval clean rows."""
    m = (R["role"] == "calibration") & R["clean"] & ~R["dup"]; y = R["y"][m].astype(int); fold = R["ofold"][m]; Z = g[m][:, None]
    s = np.full(len(y), np.nan)
    for i in range(5):
        s[fold == i] = make("global_only").fit(Z[fold != i], None, None, y[fold != i]).score(Z[fold == i], None)
    td, _ = t_detect_of(s, R["src"][m], R["kind"][m]); fin = make("global_only").fit(Z, None, None, y)
    c = dv & R["clean"]; sc = fin.score(g[c][:, None], None); f = sc >= td
    return {"t_detect": td, "fpr_per_source": {k: float(f[(R["kind"][c] == "neg") & (R["src"][c] == k)].mean()) for k in NEG_SOURCES},
            "tpr_all_ai": float(f[R["y"][c] == 1].mean()), "tpr_partial": float(f[R["kind"][c] == "partial"].mean()),
            "tpr_full": float(f[R["kind"][c] == "full"].mean())}


def _v2_descr(cfg, R, dv, log):
    """Descriptive: the frozen V2 bundle at its own operating point on the dev_eval clean rows (V2 negatives may be in-sample for V2)."""
    try:
        D4.activate()
        from eval.v2_comparator import V2Photo
        d = day3(log); E = d["E"]; v2 = V2Photo(os.path.join(V3, "local_day3", "v2_bundle"))
        c = dv & R["clean"]; X = E.T.feature(["clip_l14__multicrop__emb"], R["row"][c]); f = np.asarray(v2.original_decision(X), bool)
        return {"fpr_per_source": {k: float(f[(R["kind"][c] == "neg") & (R["src"][c] == k)].mean()) for k in NEG_SOURCES},
                "tpr_all_ai": float(f[R["y"][c] == 1].mean()), "tpr_partial": float(f[R["kind"][c] == "partial"].mean()),
                "tpr_full": float(f[R["kind"][c] == "full"].mean()), "note": "V2-reused negatives may be in V2's own training data"}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def _pixel_f1(cfg, R, dv, log):
    """Descriptive: Day-4 local heatmap pixel F1 at its frozen threshold on dev_eval P rows (region >= 0.05) whose masks are on the laptop."""
    c4 = cfg.d4(); M = local_model(cfg); thr = M["pixel_threshold"]
    recs = {r["orig_sha256"]: r for r in D4.census(c4)["images"] if r["cell"] in ("P", "v1_P") and r.get("edit_kind") != "ai_regenerated"}
    f1 = []
    for i in np.where(dv & R["clean"] & (R["kind"] == "partial"))[0]:
        rc = recs.get(R["sha"][i])
        if rc is None:
            continue
        m512 = D4.mask_sq(c4, rc)[0] >= 128
        if m512.mean() < D4.REGION_G5:
            continue
        with np.load(unit_path(cfg, R["pipe"][i], R["sha"][i], "clean")) as z:
            p = z["probs"].astype(np.float32); h = D4.heat512(p, {"s": int(z["side"]), "side": int(z["n"])}, "b224") >= thr
        f1.append(2 * float((m512 & h).sum()) / max(1.0, m512.sum() + h.sum()))
    return {"n": len(f1), "mean_f1": float(np.mean(f1)) if f1 else None, "pixel_threshold": thr}


# ------------------------------------------------------------------------------------------------------------ report
def report(cfg, log=print):
    G = jload(os.path.join(cfg.P["eval"], "G6.json")); F = jload(os.path.join(cfg.P["eval"], "fusion.json"))
    GH = jload(os.path.join(cfg.P["models"], "global_head.json")); PA = jload(os.path.join(cfg.P["logs"], "parity_precheck.json"))
    runs = [json.loads(x) for x in open(os.path.join(cfg.P["logs"], "score_runs.jsonl"))]
    f3 = lambda x: "-" if x is None else f"{x:.3f}"  # noqa: E731
    L = ["# V3 Day 5: fusion, operating point, calibration, G6 (dev_eval)", "",
         f"Spec sha256 `{G['spec_sha256']}`. **G6 {'MET' if G['met'] else 'NOT MET'}.** Fusion: **{F['chosen']}**; t_detect {F['t_detect']:.4f}, "
         f"t_not {F['t_not']:.4f}. Laptop CPU only.", "",
         "## G6 clean FPR per mandatory negative source (dev_eval)", "", "| source | k / n | FPR | 95 % CI | allowed k | uncertain | met |", "|---|---|---|---|---|---|---|"]
    for k, v in G["clean_fpr_per_source"].items():
        L.append(f"| {k} | {v['k']} / {v['n']} | {f3(v['fpr'])} | {f3(v['cp95'][0])}-{f3(v['cp95'][1])} | {v['allowed']} | {v['uncertain']} | {v['met']} |")
    L += ["", "## Source x condition family FPR (<= 0.10)", "", "| source / family | k / n | FPR | 95 % CI | met |", "|---|---|---|---|---|"]
    for k, v in G["fpr_source_x_family"].items():
        L.append(f"| {k} | {v['k']} / {v['n']} | {f3(v['fpr'])} | {f3(v['cp95'][0]) if v['cp95'] else '-'}-{f3(v['cp95'][1]) if v['cp95'] else '-'} | {v['met']} |")
    D = G["descriptive"]
    L += ["", f"ECE (10 bins, {G['ece_n']} dev_eval clean photo rows): **{G['ece']:.4f}** (<= 0.05: {G['ece_met']})", "",
          "## Descriptive (dev_eval clean)", "", f"ROC-AUC: {json.dumps(D['roc_auc_clean'])}", "",
          f"Confusion (truth x decision): {json.dumps(D['confusion_clean_3way'])}", "",
          f"Precision / recall / F1, uncertain counted as not flagged: {json.dumps(D['prf_clean_uncertain_as_not_flagged'])}", "",
          f"Precision / recall / F1, uncertain rows excluded: {json.dumps(D['prf_clean_excluding_uncertain'])}", "",
          f"Uncertain rate: {D['uncertain_rate_clean']:.3f}; A_reenc FPR: {D['fpr_A_reenc_clean']}; V1 P ai_regenerated TPR: {D['v1_P_ai_regenerated_tpr']}", "",
          "| positive source | n | TPR | 95 % CI | uncertain |", "|---|---|---|---|---|"]
    for k, v in D["tpr_per_positive_source"].items():
        L.append(f"| {k} | {v['n']} | {v['tpr']:.3f} | {v['tpr_ci95'][0]:.3f}-{v['tpr_ci95'][1]:.3f} | {v['uncertain']:.3f} |")
    L += ["", f"Partial vs full among detected: {json.dumps(D['partial_vs_full_among_detected'])}", "",
          f"Global head alone (same rule): {json.dumps(D['global_only_at_own_threshold'])}", "",
          f"V2 bundle at its own operating point: {json.dumps(D['v2_bundle_original_operating_point'])}", "",
          f"Local heatmap pixel F1 on dev_eval P (frozen threshold): {json.dumps(D['local_pixel_f1_dev_eval'])}", "",
          "## Calibration-role fitting", "", f"Candidates: {json.dumps(F['candidates'])}", "", f"Weights: {json.dumps(F['weights'])}", "",
          f"Partial rule: {json.dumps(F['t_partial'])}; full rule: {json.dumps(F['t_full'])}", "", f"Scale / reachability checks: {json.dumps(F['checks'])}", "",
          "## Inputs, parity and runtime", "", f"Global head: {GH['candidate']} refitted on {GH['fit_rows']} rows in {GH['fit_seconds']} s (model {GH['model_sha256'][:12]}).",
          f"Local model: Day-4 b224 `{LOCAL_MODEL_SHA[:12]}`. Condition parity: {'PASS' if PA['pass'] else 'NOT PASSED'} ({len(PA['conditions'])} pairs).", "",
          "Local scoring runs: " + "; ".join(f"stage {x['stage']} {x['saved']} units in {x['seconds'] / 3600:.2f} h" for x in runs if x["saved"]), ""]
    os.makedirs(cfg.P["results"], exist_ok=True); p = os.path.join(cfg.P["results"], "DAY5_RESULTS.md"); open(p, "w", encoding="utf-8").write("\n".join(L))
    log(f"[report] {p}"); return p


def make_zip(cfg, log=print):
    import zipfile
    z = os.path.join(cfg.P["results"], "day5_results.zip"); os.makedirs(cfg.P["results"], exist_ok=True)
    with zipfile.ZipFile(z + ".part", "w", zipfile.ZIP_DEFLATED) as zf:
        for sub, names in (("eval", ("G6.json", "fusion.json")), ("models", ("global_head.json", "fusion.pkl", "global_head.pkl")),
                           ("logs", ("parity_precheck.json", "bench_day5.json", "score_runs.jsonl")), ("results", ("DAY5_RESULTS.md",))):
            for n in names:
                p = os.path.join(cfg.P[sub], n)
                if os.path.exists(p):
                    zf.write(p, f"{sub}/{n}")
        zf.write(SPEC, "v3_day5_spec.json")
    os.replace(z + ".part", z); log(f"[zip] {z} sha256 {sha_file(z)[:12]}"); return z
