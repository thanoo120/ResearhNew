"""Runtime-optimisation study (laptop CPU, synthetic pixels): speed of each option AND whether it changes feature values.
Reference = the Day-3 / Day-4 computation as specified (revision-pinned model, float32, the model's default attention, 4 threads).
An option is 'value-identical' only if every output element is bitwise equal to the reference; otherwise the max |difference| is
reported so its effect on decisions can be judged (G7 agreement >= 49/50; G8 scores within 1e-4). Writes local_day4/logs/opt_runtime.json."""
from __future__ import annotations

import json
import os
import sys
import time

V3 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("HF_HUB_CACHE", os.path.join(V3, "local_day4", "hf")); os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, os.path.join(V3, "local_day3", "pkg"))
import numpy as np  # noqa: E402
import torch  # noqa: E402


def run(fn, reps=3):
    out = fn(); t = time.time()
    for _ in range(reps):
        fn()
    return out, round((time.time() - t) / reps, 3)


def flat(a):
    if isinstance(a, dict):
        return np.concatenate([flat(a[k]).ravel() for k in sorted(a)])
    if isinstance(a, (list, tuple)):
        return np.concatenate([flat(x).ravel() for x in a])
    return np.asarray(a.numpy() if hasattr(a, "numpy") else a, np.float64)


def cmp(a, b):
    a, b = flat(a), flat(b)
    return {"bitwise_equal": bool(np.array_equal(a, b)), "max_abs_diff": float(np.abs(a - b).max())}


def main():
    from features.extract import load, views, embed, BACKBONES
    from transformers import AutoModel, CLIPVisionModelWithProjection
    rng = np.random.default_rng(0); img = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8); R = {}
    torch.set_num_threads(4)
    m, k = load("clip_l14"); R["clip_default_attn"] = m.config._attn_implementation
    crops = views(img, "multicrop", k)
    ref, t_ref = run(lambda: embed(m, k, crops, "cpu")); R["clip_multicrop_reference_4thr"] = {"seconds": t_ref}
    for th in (6, 8):
        torch.set_num_threads(th); o, t = run(lambda: embed(m, k, crops, "cpu")); R[f"clip_multicrop_{th}thr"] = {"seconds": t, **cmp(o, ref)}
    torch.set_num_threads(4)
    seq, t = run(lambda: [embed(m, k, [c], "cpu") for c in crops]); R["clip_multicrop_one_view_at_a_time"] = {"seconds": t, **cmp(seq, ref)}
    alt = "eager" if R["clip_default_attn"] != "eager" else "sdpa"
    repo, rev, _ = BACKBONES["clip_l14"]; m2 = CLIPVisionModelWithProjection.from_pretrained(repo, revision=rev, attn_implementation=alt).eval()
    o, t = run(lambda: embed(m2, k, crops, "cpu")); R[f"clip_multicrop_attn_{alt}"] = {"seconds": t, **cmp(o, ref)}; del m2
    try:
        mc = torch.compile(m)
        o, t = run(lambda: embed(mc, k, crops, "cpu")); R["clip_multicrop_torch_compile"] = {"seconds": t, **cmp(o, ref)}
    except Exception as e:  # noqa: BLE001
        R["clip_multicrop_torch_compile"] = {"error": f"{type(e).__name__}: {str(e)[:160]}"}
    del m
    md, kd = load("dino_s"); R["dino_default_attn"] = md.config._attn_implementation
    x = torch.from_numpy(rng.standard_normal((8, 3, 224, 224)).astype(np.float32))
    with torch.inference_mode():
        f = lambda xb: md(pixel_values=xb).last_hidden_state[:, 1:].numpy()  # noqa: E731
        ref_t, t_b = run(lambda: f(x)); one, t_1 = run(lambda: np.concatenate([f(x[i:i + 1]) for i in range(8)]))
    R["dino_s_224_batch8_vs_batch1"] = {"seconds_batch8": t_b, "seconds_batch1": t_1, **cmp(one, ref_t)}
    for th in (8,):
        torch.set_num_threads(th)
        with torch.inference_mode():
            o, t = run(lambda: f(x))
        R[f"dino_s_224_batch8_{th}thr"] = {"seconds": t, **cmp(o, ref_t)}
    out = os.path.join(V3, "local_day4", "logs", "opt_runtime.json"); os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(R, open(out, "w"), indent=1); print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
