"""Feature extraction runner (Colab GPU; PROTOCOL_V2.md step P4). Reads a manifest (V2 Writer format or the V1 250-source manifest),
applies processing conditions IN MEMORY (no condition images are stored), and writes aligned float16 arrays:

  out/index.jsonl                          one row per (image, condition): file, sha256, condition, family, labels, group, domain, cell
  out/<backbone>__<mode>__<emb>.npy         (n_rows, n_views, d)   global embeddings
  out/context.npy  (n_rows, 14)            AAWF context statistics
  out/forensic16.npy (n_rows, 16)          forensic comparator (exact V1 implementation)
  out/local_<backbone>@<res>.npy           (n_rows, 225, d)  hires-grid local features (only for --local-conditions)
  out/run_info.json                        versions, timing (per stage), peak VRAM, arguments
  out/shards/NNNN/                          per-shard outputs + done.json (resume: finished shards are skipped)

Phase guard: conditions are checked with processing.conditions.assert_allowed (RESERVED conditions refuse unless phase=sealed_test,
which additionally requires a passing V2 model freeze; that path belongs to eval/score_sealed.py, not to this runner)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT)


def sealed_path(path):
    """True if `path` lies in a sealed-test folder: any ancestor holds SEALED.json, is named 'sealed', or is 'sealed_v2'."""
    d = os.path.abspath(path if os.path.isdir(path) else os.path.dirname(path))
    while True:
        if os.path.basename(d) in ("sealed", "sealed_v2") or os.path.exists(os.path.join(d, "SEALED.json")):
            return True
        nd = os.path.dirname(d)
        if nd == d:
            return False
        d = nd


def load_usage(manifest, usage=None, v1=False):
    """A2: rows flagged {"train_use": false} in usage.json are not used (they stay on disk and in the manifest). usage: a dict, a
    path, or None = <manifest dir>/usage.json for a V2 manifest. V1 rows are keyed 'v1:<file>' in the V2 traindev usage.json, which
    must be passed explicitly. An A2-built traindev folder (sibling stages/) without usage.json is refused."""
    if isinstance(usage, dict):
        return usage
    if usage is None and not v1:
        usage = os.path.join(os.path.dirname(manifest), "usage.json")
        if not os.path.exists(usage):
            if os.path.isdir(os.path.join(os.path.dirname(os.path.dirname(manifest)), "stages")):
                raise RuntimeError(f"{usage} missing for an A2 traindev build: run traindev_a2.write_usage first")
            return {}
    if usage is None:
        return {}
    return json.load(open(usage, encoding="utf-8"))


def rows_of(manifest, base, v1=False, exclude_kandinsky=True, usage=None):
    """Training/dev rows only. A sealed-test manifest or image folder is refused here, whatever phase the caller passes, so sealed
    images, labels and features can never reach extraction, selection, calibration or fusion (PROTOCOL §3.4, §6.6).
    A2: rows marked unused in usage.json are skipped (see load_usage)."""
    if sealed_path(manifest) or sealed_path(base):
        raise PermissionError(f"sealed-test data refused ({manifest}); only eval/score_sealed.py may read it, after the V2 model freeze")
    U = load_usage(manifest, usage, v1)
    rows = []
    for l in open(manifest, encoding="utf-8"):
        r = json.loads(l)
        if v1:   # V1 250-source manifest -> V2 labels (Kandinsky family excluded from all V2 training/dev)
            if exclude_kandinsky and r.get("editor") == "kandinsky":
                continue
            if r["class"] == "V":          # VAE reconstructions: report-only class in V2 (PROTOCOL §1), never a training label
                continue
            r = {"file": r["file"], "sha256": r["sha256"], "group": r["group"], "domain": "photo", "cell": f"v1_{r['class']}",
                 "ai_involved": int(r["class"] in ("P", "F")), "manipulation": int(r["class"] == "N"), "generator": r.get("editor") or r.get("model"),
                 "mask_file": r.get("mask_file"), "v1_class": r["class"], "v1_edit_kind": r["edit_kind"], "v1_split": r["split"]}
        if U.get(("v1:" if v1 else "") + r["file"], {}).get("train_use") is False:
            continue
        r["_path"] = os.path.join(base, r["file"]); rows.append(r)
    from eval.families import assert_no_unseen
    assert_no_unseen(rows, f"feature rows of {manifest}")       # training/dev/calibration data only (PROTOCOL §6.6)
    return rows


def _cpu_feats(path, sha, conditions, phase):
    """Worker: CPU-side features of one image under every condition (context statistics + forensic comparator)."""
    import numpy as _np
    from PIL import Image
    from processing import conditions as K
    from fusion.context_features import context_features
    from features.extract import forensic16
    rgb = _np.asarray(Image.open(path).convert("RGB")); ctx, fo = [], []
    for c in conditions:
        x = K.apply(c, rgb, sha, phase); ctx.append(context_features(x)); fo.append(forensic16(x))
    return _np.array(ctx, _np.float32), _np.array(fo, _np.float16)


def run(manifest, base, out, conditions, phase="dev", backbones=("clip_b32", "clip_l14", "dino_s", "dino_b"), modes=("single", "multicrop"),
        local=("dino_s",), local_res=896, local_conditions=("clean",), device="cuda", batch=32, v1=False, limit=None, log=print,
        shard_images=256, workers=None, local_skip_prefixes=("cf_", "of_"), cpu_features=True, usage=None):
    """Resumable, sharded extraction. Images are processed in shards of `shard_images`; a finished shard (out/shards/NNNN/done.json)
    is skipped on restart. CPU features run in a process pool (`workers`, default cpu_count-1; 0 = inline) while the GPU embeds.
    merge() then writes the final aligned arrays with memory-mapped files (RAM never holds the full feature set)."""
    import torch
    from concurrent.futures import ProcessPoolExecutor
    from PIL import Image
    from processing import conditions as K
    from features.extract import load, views, embed
    from local_det.hires_grid import grid_features
    for c in conditions:
        K.assert_allowed(c, phase)
    if phase == "sealed_test":
        raise PermissionError("sealed-test scoring is done by eval/score_sealed.py after the V2 freeze")
    if os.path.exists(os.path.join(out, "run_info.json")):
        raise SystemExit(f"{out} already holds a completed extraction; use a new folder")
    os.makedirs(os.path.join(out, "shards"), exist_ok=True)
    args = {"manifest": manifest, "conditions": list(conditions), "phase": phase, "backbones": list(backbones), "modes": list(modes), "local": list(local),
            "local_res": local_res, "local_conditions": list(local_conditions), "v1": v1, "limit": limit, "shard_images": shard_images,
            "local_skip_prefixes": list(local_skip_prefixes), "cpu_features": cpu_features,
            "usage_sha256": __import__("hashlib").sha256(json.dumps(load_usage(manifest, usage, v1), sort_keys=True).encode()).hexdigest()}
    ap = os.path.join(out, "args.json")
    if os.path.exists(ap) and json.load(open(ap)) != args:
        raise SystemExit("resume with different arguments refused: use a new folder")
    json.dump(args, open(ap, "w"), indent=1)
    rows = rows_of(manifest, base, v1, usage=usage)[:limit]; t0 = time.time()
    shards = [rows[i:i + shard_images] for i in range(0, len(rows), shard_images)]
    todo = [k for k in range(len(shards)) if not os.path.exists(os.path.join(out, "shards", f"{k:04d}", "done.json"))]
    log(f"[extract] {len(rows)} images, {len(shards)} shards, {len(todo)} to do")
    if not todo:     # A2.2: every shard is finished -> merge only. No model is loaded, no GPU is needed (CPU runtime is enough)
        merge(out, len(shards), args, {"load_s": {}, "peak_vram_gb": None, "merge_only_no_model_loaded": True}, time.time() - t0, log)
        return
    models, timing = {}, {"load_s": {}}
    for name in sorted(set(backbones) | set(local)):
        t1 = time.time(); models[name] = load(name, device); timing["load_s"][name] = round(time.time() - t1, 2)
    workers = max(1, (os.cpu_count() or 2) - 1) if workers is None else workers
    pool = ProcessPoolExecutor(workers) if (workers > 0 and cpu_features) else None
    sync = (lambda: torch.cuda.synchronize()) if device == "cuda" else (lambda: None)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for k in todo:
        sd = os.path.join(out, "shards", f"{k:04d}"); os.makedirs(sd, exist_ok=True); sh = shards[k]; ts = time.time()
        futs = [pool.submit(_cpu_feats, r["_path"], r["sha256"], list(conditions), phase) for r in sh] if pool else None
        local_only = not cpu_features
        if local_only:
            sh = [r for r in sh if not str(r.get("cell", "")).startswith(tuple(local_skip_prefixes))]
        acc, loc, loc_rows, idx = {}, {n: [] for n in local}, [], []
        t_emb = {n: 0.0 for n in backbones}; t_loc = 0.0; t_cond = 0.0
        for c0 in range(0, len(sh), batch):
            imgs = []; a = time.time()
            for r in sh[c0:c0 + batch]:
                rgb = np.asarray(Image.open(r["_path"]).convert("RGB"))
                for c in conditions:
                    imgs.append(K.apply(c, rgb, r["sha256"], phase))
                    idx.append({kk: v for kk, v in r.items() if not kk.startswith("_")} | {"condition": c, "family": K.family(c)})
                    if c in local_conditions and not str(r.get("cell", "")).startswith(tuple(local_skip_prefixes)):
                        loc_rows.append(len(idx) - 1)    # local features only where the local detector is trained (not CF/OpenFake full images)
            t_cond += time.time() - a
            for name in backbones:
                m, kind = models[name]; sync(); a = time.time()
                for mode in modes:
                    for i in range(0, len(imgs), batch):
                        part = imgs[i:i + batch]; crops = [v for im in part for v in views(im, mode, kind)]; nv = len(crops) // len(part)
                        for kk, v in embed(m, kind, crops, device).items():
                            acc.setdefault(f"{name}__{mode}__{kk}", []).append(v.reshape(len(part), nv, -1).astype(np.float16))
                sync(); t_emb[name] += time.time() - a
            a = time.time(); first = len(idx) - len(imgs); want = set(loc_rows)
            for j, x in enumerate(imgs):
                if first + j in want:
                    for name in local:
                        loc[name].append(grid_features(models[name][0], x, local_res, device)[0].astype(np.float16))
            sync(); t_loc += time.time() - a
        a = time.time()
        res = ([f.result() for f in futs] if pool else [_cpu_feats(r["_path"], r["sha256"], list(conditions), phase) for r in sh]) if cpu_features else []
        t_cpu_wait = time.time() - a
        with open(os.path.join(sd, "index.jsonl"), "w", encoding="utf-8") as f:
            f.writelines(json.dumps(i) + "\n" for i in idx)
        if cpu_features:
            np.save(os.path.join(sd, "context.npy"), np.concatenate([r[0] for r in res])); np.save(os.path.join(sd, "forensic16.npy"), np.concatenate([r[1] for r in res]))
        for kk, v in acc.items():
            np.save(os.path.join(sd, kk + ".npy"), np.concatenate(v))
        for name in local:
            np.save(os.path.join(sd, f"local_{name}@{local_res}.npy"), np.stack(loc[name]) if loc[name] else np.zeros((0, 225, 1), np.float16))
        np.save(os.path.join(sd, "local_rows.npy"), np.array(loc_rows, np.int64))
        st = {"images": len(sh), "rows": len(idx), "seconds": round(time.time() - ts, 1), "condition_apply_s": round(t_cond, 1),
              "embed_s": {n: round(v, 1) for n, v in t_emb.items()}, "local_s": round(t_loc, 1), "cpu_feature_wait_s": round(t_cpu_wait, 1)}
        json.dump(st, open(os.path.join(sd, "done.json"), "w"))
        log(f"[extract] shard {k + 1}/{len(shards)}: {st} ({round(time.time() - t0)} s total)")
    if pool:
        pool.shutdown()
    timing["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2) if device == "cuda" else None
    merge(out, len(shards), args, timing, time.time() - t0, log)


def merge(out, n_shards, args, timing, seconds, log=print):
    """Concatenate shard outputs into the final files (memory-mapped; local_rows re-offset to global row numbers)."""
    import glob
    sds = [os.path.join(out, "shards", f"{k:04d}") for k in range(n_shards)]
    with open(os.path.join(out, "index.jsonl"), "w", encoding="utf-8") as f:
        for sd in sds:
            f.write(open(os.path.join(sd, "index.jsonl"), encoding="utf-8").read())
    names = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(sds[0], "*.npy")) if not p.endswith("local_rows.npy"))
    for nm in names:
        parts = [np.load(os.path.join(sd, nm + ".npy"), mmap_mode="r") for sd in sds]
        # A2.2: the trailing shape comes from the first NON-EMPTY shard. A shard without local-grid rows (e.g. only cf_/of_ images)
        # stores (0, 225, 1); taking shard 0's shape made the merge fail whenever the first shard had no local rows.
        ref = next((p for p in parts if len(p)), parts[0])
        odd = [k for k, p in enumerate(parts) if len(p) and (p.shape[1:] != ref.shape[1:] or p.dtype != ref.dtype)]
        if odd:
            raise ValueError(f"{nm}: shards {odd} differ from {ref.shape[1:]} {ref.dtype}; nothing merged for this array")
        mm = np.lib.format.open_memmap(os.path.join(out, nm + ".npy"), "w+", ref.dtype, (sum(len(p) for p in parts),) + ref.shape[1:])
        o = 0
        for p in parts:
            if len(p):
                mm[o:o + len(p)] = p
            o += len(p)
        mm.flush(); del mm
    offs, lr = 0, []
    for sd in sds:
        lr.append(np.load(os.path.join(sd, "local_rows.npy")) + offs); offs += sum(1 for _ in open(os.path.join(sd, "index.jsonl"), encoding="utf-8"))
    np.save(os.path.join(out, "local_rows.npy"), np.concatenate(lr))
    verify_merged(out, sds, names, args, log)          # A2.2: run_info.json (the completion marker) only after this passes
    shard_stats = [json.load(open(os.path.join(sd, "done.json"))) for sd in sds]
    tot = {"rows": sum(x["rows"] for x in shard_stats), "images": sum(x["images"] for x in shard_stats)}
    for key in ("condition_apply_s", "local_s", "cpu_feature_wait_s"):
        tot[key] = round(sum(x[key] for x in shard_stats), 1)
    tot["embed_s"] = {n: round(sum(x["embed_s"][n] for x in shard_stats), 1) for n in shard_stats[0]["embed_s"]}
    tot["embed_s_per_row"] = {n: round(v / max(1, tot["rows"]), 4) for n, v in tot["embed_s"].items()}
    import importlib.metadata as md
    json.dump({**args, "n_images": tot["images"], "n_rows": tot["rows"], "timing": {**timing, "totals": tot}, "seconds_total": round(seconds, 1),
               "versions": {p: md.version(p) for p in ("torch", "transformers", "numpy")}}, open(os.path.join(out, "run_info.json"), "w"), indent=1)
    log(f"[extract] merged {n_shards} shards: {tot}")


def verify_merged(out, sds, names, args, log=print, chunk_bytes=64 << 20):
    """A2.2 integrity check, run by merge() BEFORE run_info.json is written (a failure raises; no completion marker appears).
    * index.jsonl is byte-identical to the shard index files concatenated in shard order (row order + image association);
    * each shard index row count matches its done.json (rows = images x conditions);
    * every merged array has the right length (index rows, or local rows for local_*) and equals its shard arrays EXACTLY, element by
      element, segment by segment (no value, dtype or precision change);
    * local_rows.npy = shard local rows re-offset to global row numbers, strictly increasing, each pointing at a row whose condition is
      a local condition and whose cell is not a skipped (cf_/of_) cell."""
    errs = []
    want = b"".join(open(os.path.join(sd, "index.jsonl"), "rb").read() for sd in sds)
    if open(os.path.join(out, "index.jsonl"), "rb").read() != want:
        errs.append("index.jsonl differs from the concatenated shard index files")
    idx = [json.loads(l) for l in open(os.path.join(out, "index.jsonl"), encoding="utf-8")]
    seg = []
    for sd in sds:
        n = sum(1 for _ in open(os.path.join(sd, "index.jsonl"), encoding="utf-8")); dj = json.load(open(os.path.join(sd, "done.json")))
        nl = len(np.load(os.path.join(sd, "local_rows.npy")))
        if dj["rows"] != n:
            errs.append(f"{sd}: done.json rows {dj['rows']} != index rows {n}")
        if n != dj["images"] * len(args["conditions"]):
            errs.append(f"{sd}: index rows {n} != images {dj['images']} x {len(args['conditions'])} conditions")
        seg.append((n, nl))
    lr = np.load(os.path.join(out, "local_rows.npy")); offs, exp = 0, []
    for sd, (n, _) in zip(sds, seg):
        exp.append(np.load(os.path.join(sd, "local_rows.npy")) + offs); offs += n
    exp = np.concatenate(exp)
    if not np.array_equal(lr, exp):
        errs.append("local_rows.npy differs from the re-offset shard local rows")
    if len(lr) and (np.any(np.diff(lr) <= 0) or lr[0] < 0 or lr[-1] >= len(idx)):
        errs.append("local_rows.npy not strictly increasing inside the index")
    lc, skip = set(args.get("local_conditions") or ()), tuple(args.get("local_skip_prefixes") or ())
    if any(idx[i]["condition"] not in lc or str(idx[i].get("cell", "")).startswith(skip) for i in lr if 0 <= i < len(idx)):
        errs.append("local_rows.npy points at a row that is not a local-grid row")
    for nm in names:
        M = np.load(os.path.join(out, nm + ".npy"), mmap_mode="r"); is_loc = nm.startswith("local_"); o = 0
        if len(M) != (len(lr) if is_loc else len(idx)):
            errs.append(f"{nm}.npy has {len(M)} rows, expected {len(lr) if is_loc else len(idx)}"); continue
        for sd, (n, nl) in zip(sds, seg):
            P = np.load(os.path.join(sd, nm + ".npy"), mmap_mode="r"); k = nl if is_loc else n
            if len(P) != k:
                errs.append(f"{sd}/{nm}.npy has {len(P)} rows, expected {k}"); break
            if k:
                if P.dtype != M.dtype or P.shape[1:] != M.shape[1:]:
                    errs.append(f"{sd}/{nm}.npy dtype/shape differs from the merged array"); break
                step = max(1, chunk_bytes // max(1, P[0].nbytes))
                if not all(np.array_equal(M[o + i:o + min(k, i + step)], P[i:min(k, i + step)]) for i in range(0, k, step)):
                    errs.append(f"{nm}.npy differs from {sd}"); break
            o += k
    if errs:
        raise RuntimeError("merge verification FAILED, run_info.json not written:\n  " + "\n  ".join(errs[:20]))
    log(f"[extract] merge verified: {len(idx)} rows, {len(lr)} local rows, {len(names)} arrays equal to their shards")


if __name__ == "__main__":
    from processing.conditions import K_TRAIN
    ap = argparse.ArgumentParser(); ap.add_argument("--manifest", required=True); ap.add_argument("--base", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--conditions", default=",".join(K_TRAIN)); ap.add_argument("--phase", default="dev"); ap.add_argument("--v1", action="store_true")
    ap.add_argument("--device", default="cuda"); ap.add_argument("--limit", type=int); a = ap.parse_args()
    run(a.manifest, a.base, a.out, a.conditions.split(","), a.phase, device=a.device, v1=a.v1, limit=a.limit)
