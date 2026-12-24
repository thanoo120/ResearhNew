"""Out-of-fold local scoring pass (PROTOCOL_V2.md §5.4 inputs). Local grid FEATURES are stored only for 3 conditions (storage); the
fusion, however, needs local AI-edit and conventional scores under every K_TRAIN + K_UNK condition. This pass recomputes the grid
features on the fly for every (image, condition) of the local-detector cells and stores only scores:
  out/index.jsonl, out/<task>_box.npy (rows x 225 float16 box probabilities), out/<task>_score.npy (top-k image score)
Each image is scored by the FOLD model of its own held-out fold (same group hash as all detectors), so dev scores are out-of-fold.
Sharded and resumable like run_extract. The sealed test is refused (it is scored by eval/score_sealed.py with the full models)."""
from __future__ import annotations

import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT)


def run(manifest, base, out, model_paths, conditions, phase="dev_eval", v1=False, device="cuda", shard_images=256,
        skip_prefixes=("cf_", "of_"), log=print, usage=None):
    from PIL import Image
    from processing import conditions as K
    from features.extract import load
    from features.run_extract import rows_of
    from global_head.select import grouped_folds
    from local_det.hires_grid import grid_features
    for c in conditions:
        K.assert_allowed(c, phase)
    if phase == "sealed_test":
        raise PermissionError("sealed-test scoring belongs to eval/score_sealed.py")
    M = [pickle.load(open(p, "rb")) for p in model_paths]
    rows = [r for r in rows_of(manifest, base, v1, usage=usage) if not str(r.get("cell", "")).startswith(tuple(skip_prefixes))]
    fold = dict(zip([r["group"] for r in rows], grouped_folds([str(r["group"]) for r in rows], M[0]["k"])))
    nets = {}
    for m in M:
        nets.setdefault(m["backbone"], load(m["backbone"], device)[0])
    os.makedirs(os.path.join(out, "shards"), exist_ok=True); t0 = time.time()
    shards = [rows[i:i + shard_images] for i in range(0, len(rows), shard_images)]
    for k, sh in enumerate(shards):
        sd = os.path.join(out, "shards", f"{k:04d}")
        if os.path.exists(os.path.join(sd, "done.json")):
            continue
        os.makedirs(sd, exist_ok=True); idx = []; box = {m["task"]: [] for m in M}
        for r in sh:
            rgb = np.asarray(Image.open(r["_path"]).convert("RGB")); fi = fold[r["group"]]
            for c in conditions:
                x = K.apply(c, rgb, r["sha256"], phase); feats = {}
                for m in M:
                    key = (m["backbone"], m["res"])
                    if key not in feats:
                        feats[key] = grid_features(nets[m["backbone"]], x, m["res"], device)[0].astype(np.float32)
                    box[m["task"]].append(m["models"][fi].predict_proba(feats[key])[:, 1].astype(np.float16))
                idx.append({kk: v for kk, v in r.items() if not kk.startswith("_")} | {"condition": c, "family": K.family(c), "fold": int(fi)})
        with open(os.path.join(sd, "index.jsonl"), "w", encoding="utf-8") as f:
            f.writelines(json.dumps(i) + "\n" for i in idx)
        for m in M:
            b = np.stack(box[m["task"]]); np.save(os.path.join(sd, f"{m['task']}_box.npy"), b)
            np.save(os.path.join(sd, f"{m['task']}_score.npy"), np.sort(b.astype(np.float32), 1)[:, -m["topk"]:].mean(1))
        json.dump({"images": len(sh), "rows": len(idx), "seconds": round(time.time() - t0, 1)}, open(os.path.join(sd, "done.json"), "w"))
        log(f"[score_pass] shard {k + 1}/{len(shards)} ({round(time.time() - t0)} s)")
    sds = [os.path.join(out, "shards", f"{k:04d}") for k in range(len(shards))]
    with open(os.path.join(out, "index.jsonl"), "w", encoding="utf-8") as f:
        for sd in sds:
            f.write(open(os.path.join(sd, "index.jsonl"), encoding="utf-8").read())
    for m in M:
        for kind in ("box", "score"):
            np.save(os.path.join(out, f"{m['task']}_{kind}.npy"), np.concatenate([np.load(os.path.join(sd, f"{m['task']}_{kind}.npy")) for sd in sds]))
    json.dump({"manifest": manifest, "models": model_paths, "conditions": list(conditions), "rows": sum(1 for _ in open(os.path.join(out, "index.jsonl"))),
               "seconds": round(time.time() - t0, 1)}, open(os.path.join(out, "run_info.json"), "w"), indent=1)
