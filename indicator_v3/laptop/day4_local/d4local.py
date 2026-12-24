"""V3 Day 4 on the laptop (Windows, CPU): local AI-edit detector and G5, as config/v3_day4_spec.json defines them.

Reused unchanged: the r2 package's features.extract (revision-pinned DINOv2 loading, normalisation constants), local_det.hires_grid and
local_det.train (V2 local method: box geometry, box labels, top-3, box -> pixel map) for the comparator, global_head.v3_train
outer_fold / inner_fold (criteria folds) and v3data.role_of. Nothing of V1, V2, Day 3 or the pilot is written.

Steps (run_day4_local.py): import -> census -> bench -> [owner approves the spec] -> extract -> evaluate -> select -> final -> heatmaps
-> report -> zip. import / census / bench never fit a model and never store features; extract and later refuse to start until
config/approvals_v3.json holds day4_spec APPROVED with the current sha256 of config/v3_day4_spec.json."""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import sys
import threading
import time
import zipfile
from dataclasses import dataclass, field

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.dirname(os.path.dirname(HERE))
PKG = os.path.join(V3, "local_day3", "pkg")
SPEC = os.path.join(V3, "config", "v3_day4_spec.json")
APPROVALS = os.path.join(V3, "config", "approvals_v3.json")

CANDS = {"s224": ("dino_s", 224), "s448": ("dino_s", 448), "b224": ("dino_b", 224), "b448": ("dino_b", 448)}
COMP = "v2cmp"                     # V2 local feature method: dino_b at 896 px on the 512 normalised image, 225 boxes
TOK, CELL = 14, 28
C_GRID = (1e-3, 1e-2, 1e-1, 1.0)   # spec: candidate LR C grid
T_GRID = tuple(round(0.05 * i, 2) for i in range(1, 20))   # spec: pixel thresholds 0.05 ... 0.95
NEG_RATIO, SEED = 3, 0
REGION_G5, REGION_SMALL = 0.05, 0.01
MAX_LOCAL_S = 10.0                 # spec: runtime rejection (local branch alone, laptop CPU, s / image)
GPU_DECISION_H = 16.0              # spec: above this measured CPU estimate the owner chooses CPU or Colab GPU
WATCH_LOW_GB, WATCH_CRIT_GB, WATCH_HOLD_S = 1.0, 0.6, 20


@dataclass
class Cfg:
    local: str = field(default_factory=lambda: os.environ.get("AAWF_D4_LOCAL") or os.path.join(V3, "local_day4"))
    threads: int = 4
    fake_backbone: bool = False          # synthetic self-test only: a fixed random projection instead of DINOv2
    approval_override: str | None = None  # synthetic self-test only: path of a test approvals file

    @property
    def P(self):
        L = self.local
        return {k: os.path.join(L, v) for k, v in {"data": "data", "feat": "features", "logs": "logs", "res": "results", "models": "models",
                                                    "hf": "hf", "tmp": "tmp", "eval": "eval"}.items()}


# ------------------------------------------------------------------------------------------------------------ helpers
def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def jdump(o, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".part", "w", encoding="utf-8") as f:
        json.dump(o, f, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    os.replace(p + ".part", p)


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def safe(key):
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in key)


class Log:
    def __init__(self, path=None):
        self.path = path

    def __call__(self, *a):
        s = f"{time.strftime('%H:%M:%S')} " + " ".join(str(x) for x in a); print(s, flush=True)
        if self.path:
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(s + "\n")


def activate():
    if PKG not in sys.path:
        sys.path.insert(0, PKG)
    import v3guard
    return v3guard


def guard(cfg, p):
    activate().check(p)
    return p


def spec_sha():
    return sha_file(SPEC)


def require_approval(cfg):
    """Feature storage and every fit need the owner's approval of THIS spec file (sha256 in config/approvals_v3.json)."""
    A = jload(cfg.approval_override or APPROVALS)["items"].get("day4_spec")
    cur = spec_sha()
    if not A or A.get("status") != "APPROVED":
        raise PermissionError("config/v3_day4_spec.json is not approved yet (config/approvals_v3.json day4_spec): this step waits")
    if A.get("sha256") != cur:
        raise PermissionError(f"approved Day-4 spec sha {str(A.get('sha256'))[:12]} differs from the current file {cur[:12]}: approve again")
    return cur


def v1_variant(r):
    """V1 P file stem, P_<editor>_<fr|sp> (v1_datagen: _fr = ai_regenerated, raw inpainting output, every pixel through the VAE;
    _sp = ai_spliced, generated region composited back)."""
    return os.path.basename(r["files"]["orig"]).rsplit(".", 1)[0]


def edit_kind(r):
    if r["cell"] != "v1_P":
        return None
    v = v1_variant(r)
    if v.endswith("_sp"):
        return "ai_spliced"
    if v.endswith("_fr"):
        return "ai_regenerated"
    raise RuntimeError(f"unknown V1 P variant '{v}': stop")


_CENSUS = {}


def census(cfg):
    """The imported census, with (D4-001) one UNIQUE key per image: V1 P keys carry the file variant (the Colab census keyed V1 by
    cell/group, and one V1 source has up to 4 P variants). Refuses to return if two images would share a feature file name
    (case-insensitive, as on Windows)."""
    p = os.path.join(cfg.P["data"], "day4_census.json")
    if not os.path.exists(p):
        raise RuntimeError("no imported census: run `import` first")
    ck = (p, os.stat(p).st_mtime_ns)
    if ck not in _CENSUS:
        c = jload(p)
        for r in c["images"]:
            r["key_census"] = r["key"]
            if r["cell"] == "v1_P":
                r["edit_kind"] = edit_kind(r); r["key"] = f"{r['key']}/{v1_variant(r)}"
        n = {}
        for r in c["images"]:
            n[safe(r["key"]).lower()] = n.get(safe(r["key"]).lower(), 0) + 1
        dup = sum(v > 1 for v in n.values())
        if dup:
            raise RuntimeError(f"{dup} feature file names would be shared by different images: stop (no extraction, no evaluation)")
        _CENSUS.clear(); _CENSUS[ck] = c
    return _CENSUS[ck]


def excluded(cfg, roles=("train",)):
    """Images outside the Day-4 set by the approved spec/criteria: V1 P that are ai_regenerated (criteria photo_partial_positives =
    V3 P + V1 P (ai_spliced); spec data: 'V1 P (ai_spliced, with mask)')."""
    return [r for r in census(cfg)["images"] if r["role"] in roles and r.get("edit_kind") == "ai_regenerated"]


def images(cfg, roles=("train",), cells=None):
    out = [r for r in census(cfg)["images"] if r["role"] in roles and (cells is None or r["cell"] in cells)
           and r.get("edit_kind") != "ai_regenerated"]
    return sorted(out, key=lambda r: (r["src"], r["key"]))


def is_pos(r):
    return r["cell"] in ("P", "v1_P")


# ------------------------------------------------------------------------------------------------------------ import
def import_zip(cfg, zpath, log=print):
    """Extract the Colab zip into LOCAL/data with sha256 verification against its manifest (idempotent; existing verified files are kept)."""
    D = cfg.P["data"]; os.makedirs(D, exist_ok=True); guard(cfg, D)
    with zipfile.ZipFile(zpath) as z:
        man = json.loads(z.read("day4_transfer_manifest.json")); cen = json.loads(z.read("day4_census.json"))
        if man.get("index_sha_mismatch"):
            raise RuntimeError(f"the Colab manifest reports sha mismatches vs the feature index: {man['index_sha_mismatch'][:3]}")
        n_new = n_ok = 0; t0 = time.time()
        for i, (rel, m) in enumerate(sorted(man["files"].items())):
            if rel.startswith("/") or ".." in rel.split("/"):
                raise RuntimeError(f"unsafe path in zip: {rel}")
            dst = os.path.join(D, *rel.split("/"))
            if os.path.exists(dst) and os.path.getsize(dst) == m["size"] and sha_file(dst) == m["sha256"]:
                n_ok += 1; continue
            os.makedirs(os.path.dirname(dst), exist_ok=True); h = hashlib.sha256()
            with z.open(rel) as fi, open(dst + ".part", "wb") as fo:
                for b in iter(lambda: fi.read(1 << 22), b""):
                    h.update(b); fo.write(b)
            if h.hexdigest() != m["sha256"]:
                os.remove(dst + ".part"); raise RuntimeError(f"sha256 differs for {rel}: stop (re-download the zip)")
            os.replace(dst + ".part", dst); n_new += 1
            if i % 300 == 0:
                log(f"[import] {i + 1}/{len(man['files'])} files ({time.time() - t0:.0f} s)")
    jdump(cen, os.path.join(D, "day4_census.json")); jdump(man, os.path.join(D, "day4_transfer_manifest.json"))
    rep = {"at": now(), "zip": zpath, "zip_sha256": sha_file(zpath), "files": len(man["files"]), "new": n_new, "already_verified": n_ok,
           "bytes": sum(m["size"] for m in man["files"].values())}
    jdump(rep, os.path.join(cfg.P["logs"], "import.json"))
    log(f"[import] {rep['files']} files verified ({n_new} new, {n_ok} already present), {rep['bytes'] / 2**30:.2f} GB")
    return rep


def verify_images(cfg, recs):
    """sha256 of each original against the manifest (the census key file) before it is used."""
    man = jload(os.path.join(cfg.P["data"], "day4_transfer_manifest.json"))["files"]; bad = []
    for r in recs:
        for kind, rel in r["files"].items():
            p = os.path.join(cfg.P["data"], *rel.split("/"))
            if not os.path.exists(p) or sha_file(p) != man[rel]["sha256"]:
                bad.append(rel)
    return bad


# ------------------------------------------------------------------------------------------------------------ geometry
def load_rgb(path):
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("RGB"))


def centre_square(a):
    h, w = a.shape[:2]; s = min(h, w); y, x = (h - s) // 2, (w - s) // 2
    return a[y:y + s, x:x + s]


def tile_pos(s, T):
    n = max(1, math.ceil(s / T))
    return [min(k * T, s - T) for k in range(n)] if s >= T else [0]


def n_tiles(s, T):
    return len(tile_pos(s, T)) ** 2


def n_cells_side(s):
    return max(1, s // CELL)


def cell_of(coord, s):
    return np.minimum(np.asarray(coord) // CELL, n_cells_side(s) - 1)


def pixel_cell_map(s):
    c = cell_of(np.arange(s), s); n = n_cells_side(s)
    return (c[:, None] * n + c[None, :]).ravel(), n


def cell_fraction(mask_sq, s):
    """AI-pixel fraction of every cell (mask >= 128 inside the analysed square)."""
    idx, n = pixel_cell_map(s); m = (np.asarray(mask_sq) >= 128).ravel().astype(np.float64)
    return (np.bincount(idx, m, n * n) / np.bincount(idx, None, n * n)).astype(np.float32)


def residual_stats(rgb_sq):
    """Per cell: std and mean |r| of 3 fixed high-pass residuals of luminance (Laplacian, horizontal and vertical second difference)."""
    y = rgb_sq.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32); s = y.shape[0]
    p = np.pad(y, 1, mode="reflect")
    lap = 4 * p[1:-1, 1:-1] - p[:-2, 1:-1] - p[2:, 1:-1] - p[1:-1, :-2] - p[1:-1, 2:]
    dh = 2 * p[1:-1, 1:-1] - p[1:-1, :-2] - p[1:-1, 2:]; dv = 2 * p[1:-1, 1:-1] - p[:-2, 1:-1] - p[2:, 1:-1]
    idx, n = pixel_cell_map(s); cnt = np.bincount(idx, None, n * n); out = []
    for r in (lap, dh, dv):
        r = r.ravel().astype(np.float64); m1 = np.bincount(idx, r, n * n) / cnt; m2 = np.bincount(idx, r * r, n * n) / cnt
        out += [np.sqrt(np.maximum(m2 - m1 * m1, 0)), np.bincount(idx, np.abs(r), n * n) / cnt]
    return np.stack(out, 1).astype(np.float32)


# ------------------------------------------------------------------------------------------------------------ backbones
class _FakeDino:
    """Self-test stand-in (fake_backbone): a fixed random projection of each 14 px token's pixels; same interface as the HF model."""
    def __init__(self, d, seed):
        import torch
        g = torch.Generator().manual_seed(seed); self.W = torch.randn(3 * TOK * TOK, d, generator=g) / 24.0; self.d = d

    def __call__(self, pixel_values):
        import torch
        x = pixel_values; b, c, H, W = x.shape
        t = x.unfold(2, TOK, TOK).unfold(3, TOK, TOK).permute(0, 2, 3, 1, 4, 5).reshape(b, -1, c * TOK * TOK)
        h = torch.tanh(t @ self.W); cls = h.mean(1, keepdim=True)

        class O:
            pass
        o = O(); o.last_hidden_state = torch.cat([cls, h], 1); return o

    def parameters(self):
        import torch
        yield torch.zeros(1)


_MODELS = {}


def model(cfg, name):
    if name not in _MODELS:
        import torch
        torch.set_num_threads(cfg.threads)
        if cfg.fake_backbone:
            _MODELS[name] = _FakeDino(384 if name == "dino_s" else 768, 1 if name == "dino_s" else 2)
        else:
            os.environ.setdefault("HF_HUB_CACHE", cfg.P["hf"]); activate()
            from features.extract import load
            _MODELS[name] = load(name)[0]
    return _MODELS[name]


def dino_norm(tile_u8):
    activate()
    from features.extract import MEAN, STD
    return (tile_u8.astype(np.float32) / 255.0 - np.array(MEAN["dino"], np.float32)) / np.array(STD["dino"], np.float32)


def cell_features(cfg, cand, rgb_sq, batch=None):
    """Spec features of one analysed square: DINOv2 patch tokens on native T px tiles (no resizing), averaged per 28 px cell,
    L2-normalised, + 6 residual statistics. Tiles go through the model in row-major order, `batch` at a time (fixed per T)."""
    import torch
    bb, T = CANDS[cand]; m = model(cfg, bb); s = rgb_sq.shape[0]; pos = tile_pos(s, T); n = n_cells_side(s)
    batch = batch or (8 if T == 224 else 2); tiles = [(y, x) for y in pos for x in pos]
    acc = None; cnt = np.zeros(n * n, np.float64); g = T // TOK; ctr = np.arange(g) * TOK + TOK // 2
    for i in range(0, len(tiles), batch):
        part = tiles[i:i + batch]
        xb = np.stack([dino_norm(rgb_sq[y:y + T, x:x + T]) for y, x in part]).transpose(0, 3, 1, 2)
        with torch.inference_mode():
            tok = m(pixel_values=torch.from_numpy(np.ascontiguousarray(xb))).last_hidden_state[:, 1:].float().numpy()
        if acc is None:
            acc = np.zeros((n * n, tok.shape[-1]), np.float64)
        for (y, x), t in zip(part, tok):
            cy, cx = cell_of(y + ctr, s), cell_of(x + ctr, s); idx = (cy[:, None] * n + cx[None, :]).ravel()
            np.add.at(acc, idx, t); np.add.at(cnt, idx, 1)
    f = acc / np.maximum(cnt, 1)[:, None]; f /= np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)
    return np.concatenate([f.astype(np.float32), residual_stats(rgb_sq)], 1)


def comparator_features(cfg, rgb512):
    activate()
    from local_det.hires_grid import grid_features
    return np.asarray(grid_features(model(cfg, "dino_b"), rgb512, res=896)[0], np.float32)


def _paths(cfg, r):
    return {k: os.path.join(cfg.P["data"], *v.split("/")) for k, v in r["files"].items()}


def mask_sq(cfg, r):
    """512 mask for G5 (V3 mask512 file; V1 512 mask) and the native-square mask for cell labels (V3 native mask; V1 = the same 512 mask)."""
    from PIL import Image
    if not is_pos(r):
        return None, None
    p = _paths(cfg, r)
    m512 = np.asarray(Image.open(p.get("mask512", p["mask"])).convert("L"))
    mn = centre_square(np.asarray(Image.open(p["mask"]).convert("L")))
    return m512, mn


# ------------------------------------------------------------------------------------------------------------ extraction
def feat_path(cfg, cand, r):
    return os.path.join(cfg.P["feat"], cand, safe(r["key"]) + ".npz")


def done(cfg, cand, r):
    p = feat_path(cfg, cand, r)
    if not os.path.exists(p):
        return False
    try:
        with np.load(p) as z:
            return z["sha"].item() == r["orig_sha256"] and z["X"].shape[0] == z["frac"].shape[0]
    except Exception:  # noqa: BLE001
        return False


def extract_image(cfg, r, cands):
    """All requested features of one image (spec), computed from the verified files; returns {cand: arrays}."""
    p = _paths(cfg, r); out = {}
    rgb = load_rgb(p["orig"]); sq = centre_square(rgb); s = sq.shape[0]
    m512, mn = mask_sq(cfg, r)
    if mn is not None and mn.shape[0] != s:
        raise RuntimeError(f"{r['key']}: native mask square {mn.shape} differs from the image square {s} (orientation / size): stop")
    for c in cands:
        if c == COMP:
            from PIL import Image
            rgb512 = np.asarray(Image.open(p["norm"]).convert("RGB")); X = comparator_features(cfg, rgb512)
            activate()
            from local_det.train import box_labels
            frac = np.zeros(225, np.float32) if m512 is None else box_labels(m512 / 255.0).astype(np.float32)   # V2 box labels (1/0/-1)
            out[c] = {"X": X.astype(np.float16), "frac": frac, "s": np.int32(512), "n": np.int32(15)}
        else:
            X = cell_features(cfg, c, sq); frac = np.zeros(X.shape[0], np.float32) if mn is None else cell_fraction(mn, s)
            out[c] = {"X": X.astype(np.float16), "frac": frac, "s": np.int32(s), "n": np.int32(n_cells_side(s))}
    return out


def save_feat(cfg, cand, r, arr):
    p = feat_path(cfg, cand, r); os.makedirs(os.path.dirname(p), exist_ok=True)
    if os.path.exists(p):
        try:
            with np.load(p) as z:
                other = z["sha"].item()
        except Exception:  # noqa: BLE001
            other = None                                     # unreadable partial file: may be replaced
        if other is not None and other != r["orig_sha256"]:
            raise RuntimeError(f"{cand}/{os.path.basename(p)} holds the features of a DIFFERENT image: refusing to overwrite (name collision)")
    with open(p + ".part", "wb") as f:
        np.savez(f, sha=np.array(r["orig_sha256"]), **arr)
    os.replace(p + ".part", p)
    if not done(cfg, cand, r):
        raise RuntimeError(f"{cand}/{os.path.basename(p)}: saved file does not verify: stop")


def cost_units(r, cand):
    """Relative work of one image for one candidate (tiles x tokens^1.1 proxy), for the ETA only."""
    if cand == COMP:
        return 4096 ** 1.1
    bb, T = CANDS[cand]; s = r.get("square_side") or 512
    return n_tiles(s, T) * ((T // TOK) ** 2) ** 1.1 * (2.8 if bb == "dino_b" else 1.0)


def _avail_gb():
    import psutil
    return psutil.virtual_memory().available / 2 ** 30


def _keep_awake(on=True):
    try:
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (0x00000001 if on else 0))
    except Exception:  # noqa: BLE001
        pass


class Lock:
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        import psutil
        if os.path.exists(self.path):
            try:
                pid = jload(self.path)["pid"]
                if psutil.pid_exists(pid) and pid != os.getpid():
                    raise RuntimeError(f"another Day-4 run is active (pid {pid}); stop it first")
            except (ValueError, KeyError):
                pass
        jdump({"pid": os.getpid(), "started": now()}, self.path)
        return self

    def __exit__(self, *a):
        try:
            os.remove(self.path)
        except OSError:
            pass


def extract(cfg, roles=("train",), cands=tuple(CANDS) + (COMP,), log=print, limit=None, verify=True, max_images=None):
    """Resumable: one atomic .npz per image and candidate; a rerun skips verified files. Progress % and ETA by remaining work."""
    require_approval(cfg)
    recs = images(cfg, roles)[:limit]
    todo = [(r, [c for c in cands if not done(cfg, c, r)]) for r in recs]
    todo = [(r, cs) for r, cs in todo if cs]
    ver0 = {c: sum(done(cfg, c, r) for r in recs) for c in cands}; saved = {c: 0 for c in cands}
    W_all = sum(cost_units(r, c) for r in recs for c in cands); W_left = sum(cost_units(r, c) for r, cs in todo for c in cs)   # whole set
    todo = todo[:max_images]; W_run = sum(cost_units(r, c) for r, cs in todo for c in cs)                                      # this run
    log(f"[extract] {len(recs)} images x {len(cands)} feature sets; {len(todo)} images with work left ({100 * (1 - W_left / max(W_all, 1)):.1f} % done)")
    if verify:
        bad = verify_images(cfg, [r for r, _ in todo])
        if bad:
            raise RuntimeError(f"{len(bad)} files fail sha256 against the manifest (e.g. {bad[:2]}): re-import")
    stop = threading.Event()

    def watch():
        low = None
        while not stop.wait(5):
            a = _avail_gb()
            if a < WATCH_CRIT_GB:
                low = low or time.time()
                if time.time() - low > WATCH_HOLD_S:
                    log(f"[extract] RAM available {a:.2f} GB for {WATCH_HOLD_S} s: stopping safely (saved images are kept; rerun resumes)")
                    os._exit(3)
            else:
                low = None
    threading.Thread(target=watch, daemon=True).start(); _keep_awake(True)
    t0 = time.time(); w_done = 0.0
    try:
        with Lock(os.path.join(cfg.P["logs"], "extract.lock")):
            for i, (r, cs) in enumerate(todo):
                while _avail_gb() < WATCH_LOW_GB:
                    log(f"[extract] RAM available {_avail_gb():.2f} GB < {WATCH_LOW_GB}: waiting (close other programs)"); time.sleep(15)
                arrs = extract_image(cfg, r, cs)
                for c, a in arrs.items():
                    save_feat(cfg, c, r, a); saved[c] += 1                     # save_feat verifies the file it wrote
                w_done += sum(cost_units(r, c) for c in cs); el = time.time() - t0; left = W_left - w_done
                if i % 5 == 0 or i == len(todo) - 1:
                    eta = el / w_done * (W_run - w_done) if w_done else float("nan")
                    log(f"[extract] {i + 1}/{len(todo)} | verified saved {min(ver0[c] + saved[c] for c in cands)}/{len(recs)} per set | "
                        f"{100 * (1 - left / max(W_all, 1)):.1f} % | elapsed {el / 3600:.2f} h | "
                        f"remaining about {eta / 3600:.2f} h (finish {time.strftime('%a %H:%M', time.localtime(time.time() + eta))})")
    finally:
        stop.set(); _keep_awake(False)
    ver = {c: sum(done(cfg, c, r) for r in recs) for c in cands}                   # recount from disk: the only progress that counts
    rep = {"at": now(), "roles": roles, "cands": cands, "images": len(recs), "computed": len(todo), "seconds": round(time.time() - t0, 1),
           "verified_before": ver0, "verified_after": ver, "complete": all(v == len(recs) for v in ver.values())}
    jdump(rep, os.path.join(cfg.P["logs"], "extract.json"))
    log(f"[extract] verified on disk: {ver} of {len(recs)} -> {'COMPLETE' if rep['complete'] else 'INCOMPLETE'}")
    if max_images is None and not rep["complete"]:
        raise RuntimeError(f"extraction ended but verified features are incomplete: {ver} of {len(recs)}: stop")
    return rep


def migrate_keys(cfg, log=print):
    """D4-001 recovery, idempotent: a feature file saved under an OLD V1 key name (cell/group, shared by up to 4 V1 P variants) is
    moved, unchanged, to the unique name of the image whose sha256 it contains. Nothing is deleted or recomputed here; a file
    whose image is not in the census is left in place and counted. Writes logs/migration_D4-001.json."""
    C = census(cfg)["images"]; by_old = {}
    for r in C:
        if r["key_census"] != r["key"]:
            by_old.setdefault(safe(r["key_census"]) + ".npz", []).append(r)
    moved, kept, orphan = [], 0, []
    with Lock(os.path.join(cfg.P["logs"], "extract.lock")):
        for cand in list(CANDS) + [COMP]:
            d = os.path.join(cfg.P["feat"], cand)
            for fn, members in sorted(by_old.items()):
                old = os.path.join(d, fn)
                if not os.path.exists(old):
                    continue
                with np.load(old) as z:
                    sha = z["sha"].item()
                own = [r for r in members if r["orig_sha256"] == sha]
                if len(own) != 1:
                    orphan.append(f"{cand}/{fn}"); continue
                new = feat_path(cfg, cand, own[0])
                if os.path.exists(new) and done(cfg, cand, own[0]):
                    kept += 1; continue                        # already migrated (should not happen: old name would be gone)
                fsha = sha_file(old); os.replace(old, new)
                if sha_file(new) != fsha or not done(cfg, cand, own[0]):
                    raise RuntimeError(f"migration of {cand}/{fn} did not verify: stop")
                moved.append({"set": cand, "from": fn, "to": os.path.basename(new), "file_sha256": fsha, "edit_kind": own[0].get("edit_kind")})
    rep = {"at": now(), "incident": "D4-001", "moved": len(moved), "already_present": kept, "unresolved": len(orphan),
           "moved_by_set": {c: sum(m["set"] == c for m in moved) for c in list(CANDS) + [COMP]}, "files": moved, "unresolved_files": orphan}
    prev = os.path.join(cfg.P["logs"], "migration_D4-001.json")
    if os.path.exists(prev):
        old_rep = jload(prev); rep["files"] = old_rep.get("files", []) + moved; rep["moved_total"] = len(rep["files"])
    jdump(rep, prev)
    log(f"[migrate] moved {len(moved)} feature files to unique names (content unchanged), unresolved {len(orphan)}")
    return rep


def require_complete(cfg, cand, roles=("train",)):
    """Hard check before any fit or evaluation: every image of the set has a verified feature file of its own (sha256 of the image
    inside the file), and the folder holds no fewer files than images."""
    recs = images(cfg, roles); miss = sum(not done(cfg, cand, r) for r in recs)
    names = {safe(r["key"]).lower() for r in recs}
    if len(names) != len(recs):
        raise RuntimeError(f"{cand}: {len(recs) - len(names)} images share a feature file name: stop")
    if miss:
        raise RuntimeError(f"{cand}: {miss} of {len(recs)} images have no verified features: run extract (evaluation refused)")
    return len(recs)


def status(cfg, roles=("train",), cands=tuple(CANDS) + (COMP,)):
    recs = images(cfg, roles); W = sum(cost_units(r, c) for r in recs for c in cands)
    left = [(r, c) for r in recs for c in cands if not done(cfg, c, r)]; Wl = sum(cost_units(r, c) for r, c in left)
    per = {c: sum(done(cfg, c, r) for r in recs) for c in cands}
    return {"images": len(recs), "verified_per_feature_set": per, "complete": all(v == len(recs) for v in per.values()),
            "percent_verified_work": round(100 * (1 - Wl / max(W, 1)), 1), "excluded_v1_ai_regenerated": len(excluded(cfg, roles))}


# ------------------------------------------------------------------------------------------------------------ benchmark
def bench(cfg, n=8, log=print):
    """Real-data timing on n train-role images spread over the size range (+2 V1), each feature set end to end (decode, square,
    tiles, model, cells, residuals). Nothing is stored. Extrapolated with each image's exact tile count to the whole Day-4 set."""
    import psutil
    recs = images(cfg, ("train",)); v3 = sorted([r for r in recs if r["src"] == "v3"], key=lambda r: (r["square_side"], r["key"]))
    pick = [v3[int(round(q * (len(v3) - 1)))] for q in np.linspace(0, 1, n)] + [r for r in recs if r["src"] == "v1"][:2]
    bad = verify_images(cfg, pick)
    if bad:
        raise RuntimeError(f"sha256 mismatch: {bad[:2]}")
    res = {c: [] for c in list(CANDS) + [COMP]}; fitp = {}
    for c in res:
        extract_image(cfg, pick[0], [c])                                  # warm-up / model load
        Xs, Fs = [], []
        for r in pick:
            t = time.time(); a = extract_image(cfg, r, [c])[c]; dt = time.time() - t; Xs.append(a["X"]); Fs.append(a["frac"])
            res[c].append({"key": r["key"], "side": r["square_side"], "seconds": round(dt, 3),
                           "per_unit": dt / cost_units(r, c)})
        log(f"[bench] {c}: " + ", ".join(f"{x['side']}px {x['seconds']:.1f}s" for x in res[c]))
        X = np.concatenate(Xs).astype(np.float32); F = np.concatenate(Fs)          # fit-time probe on these real cells
        Y = F.astype(np.int8) if c == COMP else np.where(F >= 0.5, 1, np.where(F == 0, 0, -1)).astype(np.int8)
        if (Y == 1).any() and (Y == 0).any():
            rows = np.arange(len(Y)); t = time.time(); _fit(X, Y, rows, 0.1); tf = time.time() - t
            fitp[c] = {"seconds": round(tf, 2), "rows": int(min((Y == 0).sum(), NEG_RATIO * (Y == 1).sum()) + (Y == 1).sum())}
    rss = psutil.Process().memory_info().rss / 2 ** 30
    k = {c: float(np.median([x["per_unit"] for x in v])) for c, v in res.items()}
    est = {}
    for name, roles in (("day4_train_role", ("train",)), ("day5_calibration_dev_eval", ("calibration", "dev_eval"))):
        rr = images(cfg, roles); est[name] = {c: sum(cost_units(r, c) for r in rr) * k[c] / 3600 for c in k}
    med = float(np.median([r["square_side"] for r in images(cfg, ("train", "calibration", "dev_eval")) if r["src"] == "v3"]))
    per_img = {c: round(cost_units({"square_side": med}, c) * k[c], 2) for c in CANDS}
    d4 = sum(est["day4_train_role"].values())
    tr = images(cfg, ("train",)); fit_h = {}
    for c, fp in fitp.items():                                 # projected labelled rows per fit x fits per feature set
        pos_cells = sum((r.get("region_square") or r.get("ai_area_512") or 0.15) * (225 if c == COMP else n_cells_side(r["square_side"]) ** 2)
                        for r in tr if is_pos(r))
        n_fit = (1 + NEG_RATIO) * pos_cells * 0.8; n_fits = 5 * ((3 if c == COMP else 4) * 5 + 1) + (0 if c == COMP else 21)
        fit_h[c] = round(fp["seconds"] / max(fp["rows"], 1) * n_fit * n_fits / 3600, 2)
    rep = {"at": now(), "threads": cfg.threads, "images": [r["key"] for r in pick], "timings": res, "rss_gb": round(rss, 2),
           "seconds_per_image_at_median_side": per_img, "median_square_side": med,
           "rejected_runtime_gt_10s": [c for c, s in per_img.items() if s > MAX_LOCAL_S],
           "hours": est, "day4_cpu_hours_all_feature_sets": round(d4, 2), "fit_probe": fitp, "g5_fitting_hours": fit_h,
           "day4_total_hours": round(d4 + sum(fit_h.values()), 2), "exceeds_16h": d4 + sum(fit_h.values()) > GPU_DECISION_H,
           "day5_chosen_only_hours": {c: round(est["day5_calibration_dev_eval"][c], 2) for c in CANDS},
           "note": "estimates from real images; fitting is linear extrapolation of one real LR fit (lbfgs time grows about linearly with rows)"}
    jdump(rep, os.path.join(cfg.P["logs"], "bench_real.json"))
    log(f"[bench] median square side {med:.0f}px; local s/image at median: {per_img}; rejected (>10 s): {rep['rejected_runtime_gt_10s']}")
    log(f"[bench] Day-4 CPU: extraction {d4:.1f} h + G5 fitting {sum(fit_h.values()):.1f} h = {rep['day4_total_hours']:.1f} h -> "
        + ("EXCEEDS 16 h: owner chooses CPU or Colab GPU" if rep["exceeds_16h"] else "within 16 h: CPU"))
    return rep


# ------------------------------------------------------------------------------------------------------------ G5 evaluation
def _folds():
    activate()
    from global_head.v3_train import outer_fold, inner_fold
    return outer_fold, inner_fold


def region(cfg, r, m512=None):
    if not is_pos(r):
        return 0.0
    if r.get("ai_area_512") is not None:
        return float(r["ai_area_512"])
    if m512 is None:
        m512 = mask_sq(cfg, r)[0]
    return float((m512 >= 128).mean())


class Pack:
    """All train-role images of one feature set in one memory-mapped float16 matrix + per-image offsets (built once, reused)."""

    def __init__(self, cfg, cand, roles=("train",), log=print):
        recs = images(cfg, roles); d = os.path.join(cfg.P["eval"], "pack"); os.makedirs(d, exist_ok=True)
        tag = hashlib.sha256(("|".join(r["orig_sha256"] for r in recs) + cand + "|".join(roles)).encode()).hexdigest()[:12]
        npy, meta = os.path.join(d, f"{cand}_{tag}.npy"), os.path.join(d, f"{cand}_{tag}.json")
        if not os.path.exists(meta):
            miss = [r["key"] for r in recs if not done(cfg, cand, r)]
            if miss:
                raise RuntimeError(f"{cand}: {len(miss)} images not extracted yet (e.g. {miss[:2]}): run extract")
            n_rows = 0; dims = None; info = []
            for r in recs:
                with np.load(feat_path(cfg, cand, r)) as z:
                    info.append({"o": n_rows, "n": int(z["X"].shape[0]), "side": int(z["n"]), "s": int(z["s"])}); n_rows += int(z["X"].shape[0]); dims = int(z["X"].shape[1])
            X = np.lib.format.open_memmap(npy + ".part", "w+", np.float16, (n_rows, dims)); F = np.zeros(n_rows, np.float32)
            for j, (r, it) in enumerate(zip(recs, info)):
                with np.load(feat_path(cfg, cand, r)) as z:
                    X[it["o"]:it["o"] + it["n"]] = z["X"]; F[it["o"]:it["o"] + it["n"]] = z["frac"]
                if j % 100 == 99:
                    X.flush()                                   # bound dirty pages in RAM (values unchanged)
            X.flush(); del X; os.replace(npy + ".part", npy); np.save(npy[:-4] + "_frac.npy", F); jdump({"info": info, "keys": [r["key"] for r in recs]}, meta)
            log(f"[pack] {cand}: {len(recs)} images, {n_rows} rows x {dims}")
        self.X = np.load(npy, mmap_mode="r"); self.F = np.load(npy[:-4] + "_frac.npy"); M = jload(meta); self.info = M["info"]; self.recs = recs
        if cand == COMP:
            self.Y = self.F.astype(np.int8)                                # V2 box labels already 1 / 0 / -1
        else:
            self.Y = np.where(self.F >= 0.5, 1, np.where(self.F == 0, 0, -1)).astype(np.int8)


def _fit(X, Y, rows, C):
    """StandardScaler + L2 LR on the labelled rows of `rows`, negatives subsampled to <= 3 x positives (seed 0)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    y = Y[rows]; pos = rows[y == 1]; neg = rows[y == 0]
    if len(neg) > NEG_RATIO * max(1, len(pos)):
        neg = np.sort(np.random.default_rng(SEED).choice(neg, NEG_RATIO * max(1, len(pos)), replace=False))
    sel = np.sort(np.r_[pos, neg])
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(np.asarray(X[sel], np.float32), Y[sel])


def _rows(pk, img_idx):
    return np.concatenate([np.arange(pk.info[i]["o"], pk.info[i]["o"] + pk.info[i]["n"]) for i in img_idx]) if len(img_idx) else np.zeros(0, int)


def _score(pk, model_, img_idx):
    """{image index: cell / box probabilities}."""
    out = {}
    for i in img_idx:
        it = pk.info[i]; out[i] = model_.predict_proba(np.asarray(pk.X[it["o"]:it["o"] + it["n"]], np.float32))[:, 1]
    return out


def image_score(p, cand):
    k = 3 if cand == COMP else max(3, math.ceil(0.01 * len(p)))
    return float(np.sort(p)[-k:].mean())


def heat512(p, it, cand):
    if cand == COMP:
        activate()
        from local_det.train import box_to_pixels
        return box_to_pixels(p)
    s, n = it["s"], it["side"]; c = np.minimum(((np.arange(512) + 0.5) * s / 512).astype(int) // CELL, n - 1)
    return p.reshape(n, n)[c[:, None], c[None, :]]


def _auc(y, s):
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y); return float(roc_auc_score(y, s)) if len(set(y)) == 2 else float("nan")


def evaluate(cfg, cand, log=print):
    """Nested G5 evaluation (spec evaluation_G5) of one feature set on the train role; also the descriptive breakdowns."""
    require_approval(cfg); require_complete(cfg, cand)
    outer_fold, inner_fold = _folds(); pk = Pack(cfg, cand, log=log); R = pk.recs; N = len(R)
    done_p = os.path.join(cfg.P["eval"], f"G5_{cand}.json")
    if os.path.exists(done_p) and all(os.path.exists(os.path.join(cfg.P["eval"], f)) for f in (f"oof_{cand}.json", f"oof_probs_{cand}.npz")):
        prev = jload(done_p)
        if prev.get("spec_sha256") == spec_sha() and prev.get("n_images") == N:   # resume: a complete evaluation of the same inputs is kept
            log(f"[G5] {cand}: complete evaluation found (same spec, {N} images): kept, not recomputed"); return prev
    of = np.array([outer_fold(r["group"]) for r in R]); inf = np.array([inner_fold(r["group"]) for r in R])
    pos = np.array([is_pos(r) for r in R]); M512 = {}; reg = np.zeros(N)
    for i, r in enumerate(R):
        if pos[i]:
            M512[i] = mask_sq(cfg, r)[0] >= 128; reg[i] = region(cfg, r, M512[i] * 255)
    g5 = (~pos) | (reg >= REGION_G5)                                        # G5 image set
    Cs = (0.01, 0.1, 1.0) if cand == COMP else C_GRID                       # comparator: the V2 method's own C grid (global_head.select.CS)

    def f1s(probs, idx, thr_list):
        out = {}
        for t in thr_list:
            v = [2 * float((M512[i] & (h >= t)).sum()) / max(1.0, M512[i].sum() + (h >= t).sum())
                 for i in idx for h in [heat512(probs[i], pk.info[i], cand)]]
            out[t] = float(np.mean(v)) if v else float("nan")
        return out

    oof_p, oof_s, folds = {}, np.full(N, np.nan), []
    t_all = time.time()
    for o in range(5):
        tr = np.where(of != o)[0]; te = np.where(of == o)[0]; t0 = time.time(); inner = {}
        for C in Cs:
            probs = {}
            for k in range(5):
                a = tr[inf[tr] != k]; b = tr[inf[tr] == k]
                if not len(b):
                    continue
                probs.update(_score(pk, _fit(pk.X, pk.Y, _rows(pk, a), C), b))
            ii = [i for i in tr if g5[i]]
            inner[C] = (_auc(pos[ii], [image_score(probs[i], cand) for i in ii]), probs)
        Cb = max(Cs, key=lambda c: (np.nan_to_num(inner[c][0], nan=-1), -c))
        ip = [i for i in tr if pos[i] and reg[i] >= REGION_G5]; fs = f1s(inner[Cb][1], ip, T_GRID)
        tb = max(T_GRID, key=lambda t: (np.nan_to_num(fs[t], nan=-1), -t))
        P = _score(pk, _fit(pk.X, pk.Y, _rows(pk, tr), Cb), te); oof_p.update(P)
        for i in te:
            oof_s[i] = image_score(P[i], cand)
        te5 = [i for i in te if g5[i]]
        folds.append({"fold": o, "C": Cb, "inner_auc": inner[Cb][0], "pixel_threshold": tb, "inner_f1": fs[tb],
                      "auc": _auc(pos[te5], oof_s[te5]), "seconds": round(time.time() - t0, 1)})
        for i in te:
            oof_p[i] = (P[i], tb)
        log(f"[G5] {cand} fold {o}: C {Cb} t {tb} AUC {folds[-1]['auc']:.3f} ({folds[-1]['seconds']} s)")

    def f1_one(i):
        p, t = oof_p[i]; h = heat512(p, pk.info[i], cand) >= t
        return 2 * float((M512[i] & h).sum()) / max(1.0, M512[i].sum() + h.sum())
    ids5 = np.where(g5)[0]; posG5 = [i for i in ids5 if pos[i]]
    per_img = {R[i]["key"]: {"score": float(oof_s[i]), "pos": bool(pos[i]), "region": float(reg[i]), "fold": int(of[i]),
                             "f1": (f1_one(i) if pos[i] and reg[i] >= REGION_SMALL else None), "cell": R[i]["cell"],
                             "editor": R[i].get("editor"), "stratum": R[i].get("stratum"), "src": R[i]["src"]} for i in range(N)}
    auc_all = _auc(pos[ids5], oof_s[ids5]); f1_all = float(np.mean([per_img[R[i]["key"]]["f1"] for i in posG5]))

    def sub_auc(sel_pos, sel_neg):
        ii = [i for i in ids5 if (pos[i] and sel_pos(R[i])) or (not pos[i] and sel_neg(R[i]))]
        return {"auc": _auc(pos[ii], oof_s[ii]), "n_pos": int(sum(pos[ii])), "n_neg": int(len(ii) - sum(pos[ii]))}

    def sub_f1(sel):
        v = [per_img[R[i]["key"]]["f1"] for i in posG5 if sel(R[i])]
        return {"f1": float(np.mean(v)) if v else None, "n": len(v)}
    small = [per_img[R[i]["key"]]["f1"] for i in range(N) if pos[i] and REGION_SMALL <= reg[i] < REGION_G5]
    negs = [i for i in ids5 if not pos[i]]; t5 = float(np.quantile(oof_s[negs], 0.95, method="higher")) if negs else float("nan")
    rep = {"feature_set": cand, "spec_sha256": spec_sha(), "n_images": N, "n_g5_pos": len(posG5), "n_g5_neg": len(negs),
           "image_auc_pooled": auc_all, "image_auc_mean_folds": float(np.nanmean([f["auc"] for f in folds])), "pixel_f1_mean": f1_all,
           "score": float(np.nanmean([auc_all, f1_all])), "folds": folds,
           "g5_met": bool(auc_all >= 0.75 and f1_all >= 0.45),
           "descriptive": {
               "small_region_0.01_0.05_f1": {"f1": float(np.mean(small)) if small else None, "n": len(small)},
               "per_editor": {e: {**sub_auc(lambda r, e=e: r.get("editor") == e, lambda r: r["src"] == "v3"), **sub_f1(lambda r, e=e: r.get("editor") == e)}
                              for e in ("sd2-inpaint", "sdxl-inpaint")},
               "per_stratum_f1": {s: sub_f1(lambda r, s=s: r.get("stratum") == s) for s in ("small", "medium", "large")},
               "v3_only": {**sub_auc(lambda r: r["src"] == "v3", lambda r: r["src"] == "v3"), **sub_f1(lambda r: r["src"] == "v3")},
               "v1_only": {**sub_auc(lambda r: r["src"] == "v1", lambda r: r["src"] == "v1"), **sub_f1(lambda r: r["src"] == "v1")},
               "neg_flag_rate_at_pooled_5pct_fpr": {c: float(np.mean([oof_s[i] >= t5 for i in negs if R[i]["cell"] == c]))
                                                    for c in ("A", "A_reenc", "v1_A") if any(R[i]["cell"] == c for i in negs)},
               "note": "descriptive only; the 5 % FPR point is pooled over out-of-fold scores (not a deployed threshold)"},
           "seconds": round(time.time() - t_all, 1)}
    d = cfg.P["eval"]; jdump(per_img, os.path.join(d, f"oof_{cand}.json"))
    np.savez_compressed(os.path.join(d, f"oof_probs_{cand}.npz"), **{safe(R[i]["key"]): oof_p[i][0].astype(np.float16) for i in oof_p},
                        thr=np.array([oof_p[i][1] for i in range(N)]))
    jdump(rep, os.path.join(d, f"G5_{cand}.json"))                         # written LAST: its presence marks a complete evaluation
    log(f"[G5] {cand}: AUC {auc_all:.3f} pixel F1 {f1_all:.3f} -> {'MET' if rep['g5_met'] else 'NOT MET'} ({rep['seconds']} s)")
    return rep


def select(cfg, log=print):
    require_approval(cfg)
    b = jload(os.path.join(cfg.P["logs"], "bench_real.json")); per = b["seconds_per_image_at_median_side"]
    reps = {c: jload(os.path.join(cfg.P["eval"], f"G5_{c}.json")) for c in CANDS}
    ok = {c: r for c, r in reps.items() if per[c] <= MAX_LOCAL_S and not math.isnan(r["score"])}
    if not ok:
        raise RuntimeError("no candidate passes the runtime rule with a valid score: report to the owner")
    top = max(r["score"] for r in ok.values()); tied = [c for c, r in ok.items() if r["score"] >= top - 0.01]
    ch = min(tied, key=lambda c: per[c]); cmp_ = jload(os.path.join(cfg.P["eval"], f"G5_{COMP}.json"))
    sel = {"at": now(), "spec_sha256": spec_sha(), "chosen": ch, "backbone": CANDS[ch][0], "tile": CANDS[ch][1], "tied_within_0.01": tied,
           "scores": {c: r["score"] for c, r in reps.items()}, "seconds_per_image": per, "rejected_runtime": [c for c in CANDS if per[c] > MAX_LOCAL_S],
           "G5": {"gate": "G5", "candidate": ch, "image_auc": reps[ch]["image_auc_pooled"], "pixel_f1": reps[ch]["pixel_f1_mean"],
                  "met": reps[ch]["g5_met"], "criterion": "image-level AUC >= 0.75 AND mean pixel F1 >= 0.45 (region >= 0.05)",
                  "comparator_v2_method": {"image_auc": cmp_["image_auc_pooled"], "pixel_f1": cmp_["pixel_f1_mean"],
                                           "what": "V2 local FEATURE method (dino_b 896 px on the 512 image, 225 boxes, top-3) with its classifier REFITTED on the same folds; not the deployed V2 model"},
                  "on_fail": "criteria: the V2 local method is kept; partial detection reported as not improved",
                  "disclosure": "candidate selected on the same outer folds on which G5 is reported"}}
    jdump(sel, os.path.join(cfg.P["eval"], "local_selection.json")); jdump(sel["G5"], os.path.join(cfg.P["eval"], "G5.json"))
    log(f"[select] chosen {ch} (tied {tied}); G5 {'MET' if sel['G5']['met'] else 'NOT MET'}")
    return sel


def fit_final(cfg, log=print):
    """The deployed local model: chosen feature set refitted on ALL train-role rows (C and pixel threshold by the inner-fold rules)."""
    import pickle
    require_approval(cfg)
    sel = jload(os.path.join(cfg.P["eval"], "local_selection.json")); cand = sel["chosen"]; require_complete(cfg, cand)
    _, inner_fold = _folds(); pk = Pack(cfg, cand, log=log); R = pk.recs; N = len(R)
    inf = np.array([inner_fold(r["group"]) for r in R]); pos = np.array([is_pos(r) for r in R]); allr = np.arange(N)
    M512 = {i: mask_sq(cfg, R[i])[0] >= 128 for i in range(N) if pos[i]}; reg = np.array([region(cfg, r) for r in R])
    g5 = (~pos) | (reg >= REGION_G5); inner = {}
    for C in C_GRID:
        probs = {}
        for k in range(5):
            probs.update(_score(pk, _fit(pk.X, pk.Y, _rows(pk, allr[inf != k]), C), allr[inf == k]))
        ii = [i for i in allr if g5[i]]; inner[C] = (_auc(pos[ii], [image_score(probs[i], cand) for i in ii]), probs)
    Cb = max(C_GRID, key=lambda c: (np.nan_to_num(inner[c][0], nan=-1), -c)); ip = [i for i in allr if pos[i] and reg[i] >= REGION_G5]
    fs = {t: float(np.mean([2 * float((M512[i] & (heat512(inner[Cb][1][i], pk.info[i], cand) >= t)).sum())
                            / max(1.0, M512[i].sum() + (heat512(inner[Cb][1][i], pk.info[i], cand) >= t).sum()) for i in ip])) for t in T_GRID}
    tb = max(T_GRID, key=lambda t: (fs[t], -t)); m = _fit(pk.X, pk.Y, _rows(pk, allr), Cb)
    d = cfg.P["models"]; os.makedirs(d, exist_ok=True); mp = os.path.join(d, "local_model.pkl")
    with open(mp + ".part", "wb") as f:
        pickle.dump({"feature_set": cand, "backbone": CANDS[cand][0], "tile": CANDS[cand][1], "C": Cb, "pixel_threshold": tb,
                     "topk": "max(3, ceil(0.01 * cells))", "cell_px": CELL, "model": m}, f)
    os.replace(mp + ".part", mp)
    activate()
    from features.extract import BACKBONES
    info = {"at": now(), "spec_sha256": spec_sha(), "feature_set": cand, "backbone": CANDS[cand][0], "revision": BACKBONES[CANDS[cand][0]][1],
            "tile": CANDS[cand][1], "C": Cb, "pixel_threshold": tb, "inner_auc": inner[Cb][0], "inner_f1": fs[tb], "n_images": N,
            "model_sha256": sha_file(mp), "code_sha256": {f: sha_file(os.path.join(HERE, f)) for f in ("d4local.py", "run_day4_local.py")}}
    jdump(info, os.path.join(d, "local_model.json")); log(f"[final] {cand} C {Cb} t {tb} -> {mp}")
    return info


def heatmaps(cfg, n=24, log=print):
    """Review PNGs (512): image | mask | out-of-fold heatmap | binarised at the fold threshold, for a fixed sample of G5 positives
    (deterministic by key hash) and 6 negatives. Development images only."""
    from PIL import Image
    sel = jload(os.path.join(cfg.P["eval"], "local_selection.json")); cand = sel["chosen"]
    oof = jload(os.path.join(cfg.P["eval"], f"oof_{cand}.json")); z = np.load(os.path.join(cfg.P["eval"], f"oof_probs_{cand}.npz"))
    pk = Pack(cfg, cand, log=log); R = pk.recs; thr = z["thr"]
    pos = sorted([i for i, r in enumerate(R) if oof[r["key"]]["pos"] and oof[r["key"]]["region"] >= REGION_G5],
                 key=lambda i: hashlib.sha256(R[i]["key"].encode()).hexdigest())[:n]
    neg = sorted([i for i, r in enumerate(R) if not oof[r["key"]]["pos"]], key=lambda i: hashlib.sha256(R[i]["key"].encode()).hexdigest())[:6]
    d = os.path.join(cfg.P["res"], "heatmaps"); os.makedirs(d, exist_ok=True); rows = []
    for i in pos + neg:
        r = R[i]; p = z[safe(r["key"])].astype(np.float32); h = heat512(p, pk.info[i], cand)
        img = np.asarray(Image.open(_paths(cfg, r)["norm"]).convert("RGB"))
        m = mask_sq(cfg, r)[0] if is_pos(r) else np.zeros((512, 512), np.uint8)
        hm = (np.clip(h, 0, 1) * 255).astype(np.uint8); bi = ((h >= thr[i]) * 255).astype(np.uint8)
        panel = np.concatenate([img, np.dstack([m] * 3), np.dstack([hm, np.zeros_like(hm), 255 - hm]), np.dstack([bi] * 3)], 1)
        fn = f"{'pos' if is_pos(r) else 'neg'}_{safe(r['key'])}.png"; Image.fromarray(panel).save(os.path.join(d, fn))
        rows.append({"file": fn, **oof[r["key"]]})
    jdump(rows, os.path.join(d, "index.json")); log(f"[heatmaps] {len(rows)} panels -> {d}")
    return rows


# ------------------------------------------------------------------------------------------------------------ census / report / zip
DIMS = {"dino_s": 384, "dino_b": 768}


def census_report(cfg, log=print):
    """Exact sizes, download / storage needs and the centre-square quantification, from the imported census (no image is read)."""
    import shutil
    C = census(cfg); I = C["images"]; v3 = [r for r in I if r["src"] == "v3"]
    sides = np.array([r["square_side"] for r in v3]); P = [r for r in I if r["cell"] == "P"]
    feat = {}
    for roles, tag in ((("train",), "day4_train_role"), (("calibration", "dev_eval"), "day5_calibration_dev_eval")):
        rr = [r for r in I if r["role"] in roles]
        feat[tag] = {c: sum(n_cells_side(r["square_side"]) ** 2 for r in rr) * (DIMS[bb] + 6) * 2 / 2 ** 30 for c, (bb, T) in CANDS.items()}
        feat[tag][COMP] = len(rr) * 225 * 768 * 2 / 2 ** 30
    tot_px = sum(r.get("mask_px", 0) for r in P); out_px = sum(r.get("mask_px_outside_square", 0) for r in P)
    rep = {"at": now(), "images": len(I), "by_src_cell_role": C["by_src_cell_role"], "transfer_gb": C["transfer_bytes"] / 2 ** 30,
           "v3_square_side_percentiles": {str(q): float(np.percentile(sides, q)) for q in (0, 5, 25, 50, 75, 95, 100)},
           "v3_full_megapixels_percentiles": C.get("v3_megapixels_full"),
           "tiles_per_image_median": {c: n_tiles(int(np.median(sides)), T) for c, (bb, T) in CANDS.items()},
           "feature_storage_gb": {k: {c: round(v, 2) for c, v in d.items()} for k, d in feat.items()},
           "disk_free_gb_D": round(shutil.disk_usage(cfg.local if os.path.exists(cfg.local) else V3).free / 2 ** 30, 1),
           "centre_square": {
               "v3_P_images": len(P), "native_mask_px": tot_px, "native_mask_px_outside_square": out_px,
               "share_outside": out_px / tot_px if tot_px else None,
               "images_with_any_mask_outside": sum(r.get("mask_px_outside_square", 0) > 0 for r in P),
               "edited_px_outside_square": 0,
               "why": "v3data.inpaint_native edits ONLY the centre square and composites it back; outside it the stored pixels are the source's. "
                      "Native-mask pixels outside the square are therefore NOT AI-generated: they are excluded from labels (they would be false "
                      "positives), and no AI-edited pixel lies outside the analysed region. V1 images are 512 squares (nothing outside).",
               "g5_definition": "criteria G5: region = share of AI pixels in the 512 centre square; F1 against the 512 mask -> identical region",
               "region_lt_0.05_kept": {"train": sum(1 for r in P if r["role"] == "train" and (r.get("ai_area_512") or 0) < REGION_G5),
                                       "all_roles": sum(1 for r in P if (r.get("ai_area_512") or 0) < REGION_G5),
                                       "use": "kept in training (cells labelled by the mask) and reported descriptively (0.01-0.05); G5 itself counts region >= 0.05 as the criteria define"}},
           "exif_rotated_images": C.get("exif_rotated_images")}
    jdump(rep, os.path.join(cfg.P["logs"], "census_report.json"))
    log(f"[census] {len(I)} images; transfer {rep['transfer_gb']:.2f} GB; V3 square side median {rep['v3_square_side_percentiles']['50']:.0f} px "
        f"(5-95 %: {rep['v3_square_side_percentiles']['5']:.0f}-{rep['v3_square_side_percentiles']['95']:.0f}); native mask outside square "
        f"{100 * (rep['centre_square']['share_outside'] or 0):.1f} % of mask pixels in {rep['centre_square']['images_with_any_mask_outside']} images "
        f"(not edited); features Day 4 {sum(feat['day4_train_role'].values()):.1f} GB")
    return rep


def report(cfg, log=print):
    sel = jload(os.path.join(cfg.P["eval"], "local_selection.json")); cen = jload(os.path.join(cfg.P["logs"], "census_report.json"))
    b = jload(os.path.join(cfg.P["logs"], "bench_real.json")); G = {c: jload(os.path.join(cfg.P["eval"], f"G5_{c}.json")) for c in list(CANDS) + [COMP]}
    L = ["# V3 Day 4: local AI-edit detector (G5), development data, train role, nested out-of-fold", "",
         f"Spec sha256 `{spec_sha()}`. Chosen: **{sel['chosen']}** ({sel['backbone']}, {sel['tile']} px tiles). "
         f"**G5 {'MET' if sel['G5']['met'] else 'NOT MET'}** (image AUC {sel['G5']['image_auc']:.3f}, pixel F1 {sel['G5']['pixel_f1']:.3f}; targets 0.75 / 0.45).", "",
         "| feature set | image AUC (pooled) | AUC (mean of folds) | pixel F1 (region >= 0.05) | score | laptop s / image | G5 |", "|---|---|---|---|---|---|---|"]
    for c, r in G.items():
        L.append(f"| {c}{' (V2 method, refitted classifier)' if c == COMP else ''} | {r['image_auc_pooled']:.3f} | {r['image_auc_mean_folds']:.3f} | "
                 f"{r['pixel_f1_mean']:.3f} | {r['score']:.3f} | {b['seconds_per_image_at_median_side'].get(c, '-')} | {'MET' if r['g5_met'] else 'NOT MET'} |")
    d = G[sel["chosen"]]["descriptive"]
    L += ["", f"G5 images: {G[sel['chosen']]['n_g5_pos']} positives (region >= 0.05), {G[sel['chosen']]['n_g5_neg']} negatives.", "",
          "## Descriptive (chosen)", "", "| subset | AUC | F1 | n |", "|---|---|---|---|"]
    for k, v in list(d["per_editor"].items()) + [("V3 only", d["v3_only"]), ("V1 only", d["v1_only"])]:
        L.append(f"| {k} | {v.get('auc', float('nan')):.3f} | {v['f1'] if v['f1'] is None else round(v['f1'], 3)} | {v.get('n_pos', v['n'])} |")
    for k, v in d["per_stratum_f1"].items():
        L.append(f"| stratum {k} | - | {v['f1'] if v['f1'] is None else round(v['f1'], 3)} | {v['n']} |")
    L += [f"| small regions 0.01-0.05 | - | {d['small_region_0.01_0.05_f1']['f1']} | {d['small_region_0.01_0.05_f1']['n']} |", "",
          f"Negative flag rate at the pooled 5 % FPR point (descriptive): {d['neg_flag_rate_at_pooled_5pct_fpr']}", "",
          "## Centre square", "", cen["centre_square"]["why"], "",
          f"Native-mask pixels outside the square: {cen['centre_square']['native_mask_px_outside_square']} of {cen['centre_square']['native_mask_px']} "
          f"({100 * (cen['centre_square']['share_outside'] or 0):.1f} %), in {cen['centre_square']['images_with_any_mask_outside']} of {cen['centre_square']['v3_P_images']} P images; edited pixels outside: 0.", "",
          "## V2 local model as deployed (descriptive, not G5)", "",
          (lambda v: f"Image AUC {v['image_auc']:.3f}, pixel F1 at its frozen threshold 0.2: {v['pixel_f1_at_frozen_0.2']}. {v['note']}.")(
              jload(os.path.join(cfg.P["eval"], "v2_local_deployed_descriptive.json"))) if os.path.exists(os.path.join(cfg.P["eval"], "v2_local_deployed_descriptive.json")) else "not computed", "",
          "## Notes", "", "* The comparator is the V2 local FEATURE method with its classifier refitted on the same folds, not the deployed V2 model.",
          "* Selection uses the same outer folds on which G5 is reported (as on Day 3).", "* Heatmap panels: results/heatmaps/ (image | mask | heatmap | binarised)."]
    os.makedirs(cfg.P["res"], exist_ok=True); open(os.path.join(cfg.P["res"], "DAY4_RESULTS.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    log(f"[report] {os.path.join(cfg.P['res'], 'DAY4_RESULTS.md')}")


def make_zip(cfg, log=print):
    zp = os.path.join(cfg.P["res"], "day4_results.zip")
    with zipfile.ZipFile(zp + ".part", "w", zipfile.ZIP_DEFLATED) as z:
        for base, pats in ((cfg.P["eval"], ("G5*.json", "local_selection.json", "oof_*.json", "v2_local_deployed_descriptive.json")), (cfg.P["logs"], ("*.json",)),
                           (cfg.P["models"], ("local_model.json",)), (cfg.P["res"], ("DAY4_RESULTS.md", "heatmaps/*"))):
            for pat in pats:
                for p in glob.glob(os.path.join(base, pat)):
                    z.write(p, os.path.relpath(p, cfg.local).replace("\\", "/"))
        z.write(SPEC, "v3_day4_spec.json")
    os.replace(zp + ".part", zp); log(f"[zip] {zp} sha256 {sha_file(zp)[:12]}")
    return zp


V2_BUNDLE_SHA = {"bundle.json": "7c09d65b1632051684b496bfbb9f1ad326e1ccf43a98a8474410323194ecd65a",
                 "bundle.npz": "10bd30b367c666913e957079fa0eec7f51b07793556cdf6eb2797fce84a5ed64"}


def deployed_v2_local(cfg, log=print, bundle=None):
    """DESCRIPTIVE (like Day-3 G3 (e)): the deployed V2 local AI-edit model applied UNCHANGED (frozen weights, top-3, its own pixel
    threshold 0.2) to the comparator features of the train-role G5 images. No fit. Not a G5 verdict. V1 rows may be in V2's own
    training data (in-sample for V2, which can only favour V2)."""
    require_approval(cfg)
    bdir = bundle or os.path.join(V3, "local_day3", "v2_bundle")
    for f, h in V2_BUNDLE_SHA.items():
        if sha_file(os.path.join(bdir, f)) != h:
            raise RuntimeError(f"V2 bundle {f}: sha256 differs from the verified bundle: stop")
    spec = jload(os.path.join(bdir, "bundle.json")); z = np.load(os.path.join(bdir, "bundle.npz"))
    w = np.asarray(z["ai_edit/w"], np.float64); b = float(spec["linear"]["ai_edit"]["b"]); thr = float(spec["local"]["ai_edit"]["pixel_threshold"])
    pk = Pack(cfg, COMP, log=log); R = pk.recs; pos = np.array([is_pos(r) for r in R]); reg = np.array([region(cfg, r) for r in R])
    g5 = (~pos) | (reg >= REGION_G5); s = np.zeros(len(R)); f1 = []
    for i, r in enumerate(R):
        it = pk.info[i]; p = 1 / (1 + np.exp(-(np.asarray(pk.X[it["o"]:it["o"] + it["n"]], np.float64) @ w + b))); s[i] = image_score(p, COMP)
        if pos[i] and reg[i] >= REGION_G5:
            gt = mask_sq(cfg, r)[0] >= 128; h = heat512(p, it, COMP) >= thr; f1.append(2 * float((gt & h).sum()) / max(1.0, gt.sum() + h.sum()))
    ii = np.where(g5)[0]
    rep = {"what": "deployed V2 local AI-edit model, unchanged (frozen weights and pixel threshold 0.2); descriptive, not G5",
           "image_auc": _auc(pos[ii], s[ii]), "pixel_f1_at_frozen_0.2": float(np.mean(f1)) if f1 else None, "n_pos": int(pos[ii].sum()),
           "n_neg": int(len(ii) - pos[ii].sum()), "note": "V1 rows may be in V2's training data (in-sample for V2)"}
    jdump(rep, os.path.join(cfg.P["eval"], "v2_local_deployed_descriptive.json"))
    log(f"[v2-deployed] image AUC {rep['image_auc']:.3f}, pixel F1 at 0.2 {rep['pixel_f1_at_frozen_0.2']}")
    return rep
