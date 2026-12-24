"""Day-4 planning benchmark on THIS laptop (CPU only): seconds per backbone call for the Day-4 local branch, the V2 local comparator
and the Day-3 global path (for the G7 runtime budget). Synthetic pixels (timing depends on shape only): no image, no dataset, no
protected path is read. Backbones are loaded by the verified r2 package's features.extract.load (revision-pinned).
Weights are cached on D: (HF_HUB_CACHE=indicator_v3/local_day4/hf). Writes local_day4/logs/bench_cpu.json."""
from __future__ import annotations

import json
import os
import platform
import sys
import time

V3 = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
L4 = os.path.join(V3, "local_day4")
os.environ.setdefault("HF_HUB_CACHE", os.path.join(L4, "hf"))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, os.path.join(V3, "local_day3", "pkg"))

import numpy as np  # noqa: E402
import torch  # noqa: E402


def timeit(fn, reps=3):
    fn()                                                     # warm-up
    t = time.time()
    for _ in range(reps):
        fn()
    return round((time.time() - t) / reps, 3)


def main(threads=4):
    from features.extract import load, views, embed, MEAN, STD
    import psutil
    torch.set_num_threads(threads); rng = np.random.default_rng(0)
    img = lambda h, w: rng.integers(0, 256, (h, w, 3), dtype=np.uint8)  # noqa: E731
    out = {"cpu": platform.processor(), "threads": threads, "torch": torch.__version__, "results": {}}
    R = out["results"]

    def dino_tokens(m, x):                                   # (b, 3, H, W) -> patch tokens; the Day-4 local features
        with torch.inference_mode():
            return m(pixel_values=x).last_hidden_state[:, 1:]

    def tens(b, side):
        x = (rng.random((b, side, side, 3), dtype=np.float32) - np.array(MEAN["dino"], np.float32)) / np.array(STD["dino"], np.float32)
        return torch.from_numpy(x.transpose(0, 3, 1, 2).copy())

    for name in ("dino_s", "dino_b"):
        m, kind = load(name)
        for side, b in ((224, 8), (448, 4), (518, 2)):
            x = tens(b, side); s = timeit(lambda: dino_tokens(m, x))
            R[f"{name}_tile{side}_s_per_tile"] = round(s / b, 3)
            print(f"{name} native tile {side}px: {s / b:.3f} s/tile ({(side // 14) ** 2} tokens)", flush=True)
        x = tens(1, 896); R[f"{name}_896_one_pass_s"] = timeit(lambda: dino_tokens(m, x))  # V2 hires-grid comparator (512 canvas -> 896)
        print(f"{name} 896 one pass (V2 local method): {R[f'{name}_896_one_pass_s']} s/image", flush=True)
        R[f"{name}_single_s"] = timeit(lambda: embed(m, kind, views(img(512, 512), "single", kind), "cpu"))
        del m
    m, kind = load("clip_l14")
    R["clip_l14_single_s"] = timeit(lambda: embed(m, kind, views(img(512, 512), "single", kind), "cpu"))
    R["clip_l14_multicrop_s"] = timeit(lambda: embed(m, kind, views(img(512, 512), "multicrop", kind), "cpu"))
    print(f"clip_l14 single {R['clip_l14_single_s']} s, multicrop (6 views) {R['clip_l14_multicrop_s']} s", flush=True)
    del m
    R["global_path_s"] = round(R["clip_l14_multicrop_s"] + R["dino_b_single_s"], 3)
    out["peak_rss_gb"] = round(psutil.Process().memory_info().peak_wset / 2 ** 30, 2) if hasattr(psutil.Process().memory_info(), "peak_wset") else None
    os.makedirs(os.path.join(L4, "logs"), exist_ok=True)
    json.dump(out, open(os.path.join(L4, "logs", f"bench_cpu_t{threads}.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
