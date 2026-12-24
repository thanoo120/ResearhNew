"""V3 Day-3 feature extraction (PROTOCOL_V3_DEV.md §6, §11; spec config/v3_day3_spec.json `extraction`). Colab GPU.

Two jobs, both written in the V2 feature-folder format (index.jsonl + <backbone>__<mode>__<emb>.npy + context.npy + forensic16.npy,
sharded and resumable, merged and verified by the byte-exact V2 features/run_extract.merge / verify_merged):

  v3_dev   the V3 development store (day2_dev/store): every image (A, A_reenc, F, P, of_real, of_fake) under every K_TRAIN_V3
           condition. The condition is applied to the STORED ORIGINAL at its own resolution (EXIF orientation applied first), then the
           result is normalised (V2 processing.normalise: centre square, 512). This is the upload-realistic path the pilot uses
           (PROTOCOL §6). The clean row is checked against the store's normalised file (norm_sha256): any difference stops the run.
  v2_ext   reuse of the V2 development features: only the six NEW V3 codec conditions (webp/avif) are extracted for the 3,749 V2
           development images, from the same stored files and in the same way as V2 extracted its 15 conditions (condition applied
           to the stored file; no re-normalisation). The 12 K_TRAIN rows (+3 K_UNK) are reused as they are. Each file's sha256 is
           checked against the V2 index before use.

CPU work (decode, condition, normalise, context statistics, forensic16) runs in a process pool, one task per image; the main process
embeds on the GPU. No condition image is stored. Every read passes v3guard (the V3 pilot, V2 sealed and restricted folders are
refused). Backbones and revisions: features/extract.py (V2 copy, unchanged).

Run (Colab):  see colab notebook V3_Day3; tests: tests_v3_day3.py (synthetic embedder)."""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import v3guard  # noqa: E402

V2_NEW_CONDITIONS = ["webp_q90", "webp_q70", "webp_q50", "avif_q60", "avif_q40", "resize0.75+webp_q70"]
KEEP = ("key", "cell", "group", "role", "domain", "ai_involved", "manipulation", "generator", "editor", "subgroup", "model", "source",
        "real_source", "tag", "stratum", "ai_area_512", "ai_area_native", "mask512_file", "mask_file", "norm_file", "norm_sha256",
        "orig_format", "orig_width", "orig_height", "history_pair", "pair_index", "prompt_type", "dry_run_fake")


def _jsonl(p):
    return [json.loads(l) for l in open(v3guard.check(p), encoding="utf-8") if l.strip()]


def _sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------------------------------------------------ row lists
def store_rows(store_root, image_root=None):
    """Index rows of the V3 development store, canonical order (sorted by key). image_root: a verified local copy of the store
    (stage_store) or the store itself."""
    from eval.families import assert_no_unseen
    v3guard.check(store_root); image_root = image_root or store_root; v3guard.check(image_root)
    rows = []
    for r in _jsonl(os.path.join(store_root, "manifest.jsonl")):
        x = {k: r[k] for k in KEEP if k in r}
        x.update({"file": r["orig_file"], "sha256": r["orig_sha256"], "origin": "v3_dev", "generator": r.get("generator") or r.get("editor"),
                  "_path": os.path.join(image_root, r["orig_file"])})
        rows.append(x)
    rows.sort(key=lambda r: r["key"])
    assert_no_unseen(rows, "V3 development store")
    if len({r["key"] for r in rows}) != len(rows):
        raise ValueError("duplicate keys in the store manifest")
    return rows


def v2_rows(feature_folder, base):
    """Clean rows (one per image) of a V2 development feature folder, with the image path under `base` (the folder V2 extracted from)."""
    from eval.families import assert_no_unseen
    v3guard.check(feature_folder); v3guard.check(base)
    rows = []
    for r in _jsonl(os.path.join(feature_folder, "index.jsonl")):
        if r.get("condition") != "clean":
            continue
        x = {k: v for k, v in r.items() if k not in ("condition", "family")}
        x.update({"origin": "v2_ext", "v2_folder": os.path.basename(os.path.normpath(feature_folder)), "_path": os.path.join(base, r["file"])})
        rows.append(x)
    assert_no_unseen(rows, f"V2 rows of {feature_folder}")
    return rows


def stage_store(store_root, dest, log=print, workers=16):
    """Copy the store's manifest and ORIGINAL files to local disk (Drive FUSE reads are slow) and verify every file's sha256 against
    the manifest. Resumable: verified files are kept. Returns dest."""
    from concurrent.futures import ThreadPoolExecutor
    v3guard.check(store_root); os.makedirs(dest, exist_ok=True)
    man = _jsonl(os.path.join(store_root, "manifest.jsonl"))

    def one(r):
        d = os.path.join(dest, r["orig_file"])
        if os.path.exists(d) and _sha_bytes(open(d, "rb").read()) == r["orig_sha256"]:
            return 0
        b = open(os.path.join(store_root, r["orig_file"]), "rb").read()
        if _sha_bytes(b) != r["orig_sha256"]:
            raise RuntimeError(f"store file differs from its manifest sha256: {r['key']}")
        os.makedirs(os.path.dirname(d), exist_ok=True); open(d + ".part", "wb").write(b); os.replace(d + ".part", d)
        return 1
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        n = sum(ex.map(one, man))
    import shutil
    shutil.copy(os.path.join(store_root, "manifest.jsonl"), os.path.join(dest, "manifest.jsonl"))
    log(f"[stage] {len(man)} originals verified ({n} copied) in {time.time() - t0:.0f} s -> {dest}")
    return dest


# ------------------------------------------------------------------------------------------------------------ CPU worker
def _open_rgb(b):
    from PIL import Image, ImageOps
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(b)))
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA"); bg = Image.new("RGBA", img.size, (255, 255, 255, 255)); img = Image.alpha_composite(bg, img)
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def prep_image(task):
    """One image: [(condition image fed to the backbones)], context (n_cond, 14), forensic16 (n_cond, 16), check record.
    task = (path, sha, conditions, phase, mode, norm_sha, cpu_features)."""
    from processing import conditions_v3 as K
    from processing.normalise import normalise, png_bytes
    path, sha, conds, phase, mode, norm_sha, cpu = task
    b = open(path, "rb").read(); chk = {"file_sha_ok": _sha_bytes(b) == sha}
    imgs = []
    if mode == "native":
        rgb = _open_rgb(b)
        for c in conds:
            x = normalise(K.apply(c, rgb, sha, phase))
            if c == "clean":
                chk["norm_sha_ok"] = (norm_sha is None) or (_sha_bytes(png_bytes(x)) == norm_sha)
            imgs.append(x)
    elif mode == "stored":                                        # V2 path: condition on the stored file, no re-normalisation
        from PIL import Image
        rgb = np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))
        imgs = [K.apply(c, rgb, sha, phase) for c in conds]
    else:
        raise ValueError(mode)
    ctx = fo = None
    if cpu:
        from fusion.context_features import context_features
        from features.extract import forensic16
        ctx = np.array([context_features(x) for x in imgs], np.float32); fo = np.array([forensic16(x) for x in imgs], np.float16)
    return imgs, ctx, fo, chk


# ------------------------------------------------------------------------------------------------------------ embedder
class Embedder:
    """GPU embeddings with the V2 extractor (features/extract.py: load, views, embed). spec = {backbone: [modes]}."""

    def __init__(self, spec, device="cuda"):
        from features.extract import load
        self.spec, self.device, self.models, self.load_s = spec, device, {}, {}
        for name in spec:
            t = time.time(); self.models[name] = load(name, device); self.load_s[name] = round(time.time() - t, 2)

    def __call__(self, imgs, batch):
        from features.extract import views, embed
        out, secs = {}, {}
        for name, modes in self.spec.items():
            m, kind = self.models[name]; t = time.time()
            for mode in modes:
                for i in range(0, len(imgs), batch):
                    part = imgs[i:i + batch]; crops = [v for im in part for v in views(im, mode, kind)]; nv = len(crops) // len(part)
                    for k, v in embed(m, kind, crops, self.device).items():
                        out.setdefault(f"{name}__{mode}__{k}", []).append(v.reshape(len(part), nv, -1).astype(np.float16))
            if self.device == "cuda":
                import torch
                torch.cuda.synchronize()
            secs[name] = time.time() - t
        return {k: np.concatenate(v) for k, v in out.items()}, secs


# ------------------------------------------------------------------------------------------------------------ runner
def run(rows, out, conditions, mode, spec, phase="dev", device="cuda", batch=64, shard_images=64, workers=None, embedder=None,
        cpu_features=True, limit=None, log=print, args_extra=None):
    """Sharded, resumable extraction of `rows` under `conditions`; merged and verified with the V2 merge (features/run_extract.py).
    A finished shard (shards/NNNN/done.json) is skipped on restart; arguments may not change between runs of one folder."""
    from concurrent.futures import ProcessPoolExecutor
    from processing import conditions_v3 as K
    from features.run_extract import merge
    for c in conditions:
        K.assert_allowed(c, phase)
    v3guard.check(out if os.path.exists(out) else os.path.dirname(out))
    if os.path.exists(os.path.join(out, "run_info.json")):
        log(f"[extract] {out}: complete (run_info.json present), nothing to do"); return json.load(open(os.path.join(out, "run_info.json")))
    for r in rows:
        v3guard.check(r["_path"])
    rows = rows[:limit] if limit else rows
    os.makedirs(os.path.join(out, "shards"), exist_ok=True)
    args = {"conditions": list(conditions), "mode": mode, "phase": phase, "spec": spec, "n_images": len(rows), "shard_images": shard_images,
            "cpu_features": cpu_features, "local_conditions": [], "local_skip_prefixes": [], "limit": limit,
            "rows_sha256": _sha_bytes("\n".join(f"{r['sha256']}|{r.get('key', r.get('file'))}" for r in rows).encode()), **(args_extra or {})}
    ap = os.path.join(out, "args.json")
    if os.path.exists(ap) and json.load(open(ap)) != args:
        raise SystemExit(f"{out}: resume with different arguments or rows refused (use a new folder)")
    json.dump(args, open(ap, "w"), indent=1)
    shards = [rows[i:i + shard_images] for i in range(0, len(rows), shard_images)]
    todo = [k for k in range(len(shards)) if not os.path.exists(os.path.join(out, "shards", f"{k:04d}", "done.json"))]
    log(f"[extract] {os.path.basename(out)}: {len(rows)} images x {len(conditions)} conditions, {len(shards)} shards, {len(todo)} to do")
    t0 = time.time(); timing = {"load_s": {}}
    if todo:
        emb = embedder or Embedder(spec, device); timing["load_s"] = getattr(emb, "load_s", {})
        workers = max(1, (os.cpu_count() or 2) - 1) if workers is None else workers
        pool = ProcessPoolExecutor(workers) if workers > 0 else None
        try:
            for k in todo:
                _shard(k, shards[k], out, conditions, phase, mode, emb, batch, pool, cpu_features, log, t0, len(shards))
        finally:
            if pool:
                pool.shutdown()
        if device == "cuda":
            import torch
            timing["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    merge(out, len(shards), args, timing, time.time() - t0, log)
    return json.load(open(os.path.join(out, "run_info.json")))


def _shard(k, sh, out, conditions, phase, mode, emb, batch, pool, cpu_features, log, t0, n_shards):
    from processing import conditions_v3 as K
    sd = os.path.join(out, "shards", f"{k:04d}"); os.makedirs(sd, exist_ok=True); ts = time.time()
    tasks = [(r["_path"], r["sha256"], list(conditions), phase, mode, r.get("norm_sha256"), cpu_features) for r in sh]
    it = pool.map(prep_image, tasks, chunksize=1) if pool else map(prep_image, tasks)
    idx, ctx, fo, acc, buf, bad = [], [], [], {}, [], []
    t_emb = {}; t_wait = 0.0

    def flush():
        if not buf:
            return
        e, secs = emb(buf, batch)
        for kk, v in e.items():
            acc.setdefault(kk, []).append(v)
        for n, s in secs.items():
            t_emb[n] = t_emb.get(n, 0.0) + s
        buf.clear()
    a = time.time()
    for r, (imgs, c, f, chk) in zip(sh, it):
        t_wait += time.time() - a
        if not chk.get("file_sha_ok", True) or chk.get("norm_sha_ok") is False:
            bad.append({"row": r.get("key", r.get("file")), **chk})
        for cname, x in zip(conditions, imgs):
            idx.append({kk: v for kk, v in r.items() if not kk.startswith("_")} | {"condition": cname, "family": K.family(cname), "cond_path": mode})
            buf.append(x)
        if cpu_features:
            ctx.append(c); fo.append(f)
        if len(buf) >= batch * 4:
            flush()
        a = time.time()
    flush()
    if bad:
        raise RuntimeError(f"[extract] integrity check failed in shard {k}: {bad[:5]} (file sha256 or clean normalised sha256 differs); stop")
    with open(os.path.join(sd, "index.jsonl"), "w", encoding="utf-8") as fh:
        fh.writelines(json.dumps(i) + "\n" for i in idx)
    if cpu_features:
        np.save(os.path.join(sd, "context.npy"), np.concatenate(ctx)); np.save(os.path.join(sd, "forensic16.npy"), np.concatenate(fo))
    for kk, v in acc.items():
        np.save(os.path.join(sd, kk + ".npy"), np.concatenate(v))
    np.save(os.path.join(sd, "local_rows.npy"), np.zeros(0, np.int64))
    st = {"images": len(sh), "rows": len(idx), "seconds": round(time.time() - ts, 1), "condition_apply_s": round(t_wait, 1),
          "embed_s": {n: round(v, 1) for n, v in t_emb.items()}, "local_s": 0.0, "cpu_feature_wait_s": round(t_wait, 1)}
    json.dump(st, open(os.path.join(sd, "done.json"), "w"))
    log(f"[extract] shard {k + 1}/{n_shards}: {st['images']} images, {st['rows']} rows, {st['seconds']} s (cpu wait {st['cpu_feature_wait_s']} s, "
        f"embed {st['embed_s']}); {round(time.time() - t0)} s total")


def smoke(rows, scratch, conditions, mode, spec, n_total, phase="dev", n=32, log=print, **kw):
    """Timed extraction of the first n rows into `scratch` (deleted afterwards); projection for n_total images in wall-clock hours."""
    import shutil
    if os.path.exists(scratch):
        shutil.rmtree(scratch)
    t = time.time(); info = run(rows[:n], scratch, conditions, mode, spec, phase=phase, shard_images=n, log=log, **kw); s = time.time() - t
    load = sum(info["timing"].get("load_s", {}).values()); per = (s - load) / max(1, n)
    shutil.rmtree(scratch, ignore_errors=True)
    return {"images": n, "conditions": len(conditions), "seconds": round(s, 1), "model_load_s": round(load, 1), "s_per_image": round(per, 3),
            "projected_hours": round((load + per * n_total) / 3600, 2), "n_total": n_total, "cpu_count": os.cpu_count()}
