"""V2 global feature extraction (PROTOCOL_V2.md §5.1). Frozen, revision-pinned backbones; GPU on Colab, CPU for small checks.

Backbones: clip_b32 (V1), clip_l14, dino_s (V1), dino_b. Embedding = CLIP image projection (L2-normalised) / DINOv2 CLS token
(L2-normalised); dino also stores mean patch token.
Views on the normalised 512 px image:
  single    : processor default (CLIP: resize 224 + centre crop; DINOv2: resize 256 + centre crop 224)  -> 1 vector
  multicrop : full image resized to 224 + 4 corner crops + centre crop of 224 px at native 512 resolution -> 6 vectors
              (stored unpooled; mean / max pooling is done at training time)
Forensic comparator: 16-d (mean + std of the 8 V1 forensic patch statistics), exact V1 implementation only (no fallback).
Output per image: dict of float16 arrays; `extract_batch` returns {name: array (n, views, d)}."""
from __future__ import annotations

import time

import numpy as np

BACKBONES = {
    "clip_b32": ("openai/clip-vit-base-patch32", "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268", "clip"),
    "clip_l14": ("openai/clip-vit-large-patch14", "32bd64288804d66eefd0ccbe215aa642df71cc41", "clip"),
    "dino_s": ("facebook/dinov2-small", "ed25f3a31f01632728cabb09d1542f84ab7b0056", "dino"),
    "dino_b": ("facebook/dinov2-base", "f9e44c814b77203eaa57a6bdbbd535f21ede1415", "dino"),
}
MEAN = {"clip": (0.48145466, 0.4578275, 0.40821073), "dino": (0.485, 0.456, 0.406)}
STD = {"clip": (0.26862954, 0.26130258, 0.27577711), "dino": (0.229, 0.224, 0.225)}


def load(name, device="cpu", dtype=None):
    import torch
    repo, rev, kind = BACKBONES[name]
    dtype = dtype or (torch.float16 if device == "cuda" else torch.float32)
    if kind == "clip":
        from transformers import CLIPVisionModelWithProjection as M
    else:
        from transformers import AutoModel as M
    try:                                   # transformers >= 4.56 uses `dtype`; older versions `torch_dtype`
        m = M.from_pretrained(repo, revision=rev, dtype=dtype)
    except TypeError:
        m = M.from_pretrained(repo, revision=rev, torch_dtype=dtype)
    return m.to(device).eval(), kind


def _to_tensor(crops, kind, device, dtype):
    import torch
    x = np.stack(crops).astype(np.float32) / 255.0
    x = (x - np.array(MEAN[kind], np.float32)) / np.array(STD[kind], np.float32)
    return torch.from_numpy(x.transpose(0, 3, 1, 2)).to(device=device, dtype=dtype)


def views(rgb, mode, kind):
    from PIL import Image
    im = Image.fromarray(rgb)
    if mode == "single":
        if kind == "clip":
            s = im.resize((224, 224), Image.BICUBIC)
        else:
            r = im.resize((256, 256), Image.BICUBIC); s = r.crop((16, 16, 240, 240))
        return [np.asarray(s)]
    if mode == "multicrop":
        h, w = rgb.shape[:2]; c = 224
        out = [np.asarray(im.resize((c, c), Image.BICUBIC))]
        for (y, x) in ((0, 0), (0, w - c), (h - c, 0), (h - c, w - c), ((h - c) // 2, (w - c) // 2)):
            out.append(rgb[y:y + c, x:x + c])
        return out
    raise ValueError(mode)


def embed(model, kind, crops, device):
    dtype = next(model.parameters()).dtype
    return _forward(model, kind, _to_tensor(crops, kind, device, dtype))


def extract_batch(images, names=("clip_b32", "dino_s"), modes=("single", "multicrop"), device="cpu", batch=16, log=print, reps=3):
    """images: list of 512x512 uint8 RGB. Returns ({key: float16 array (n, n_views, d)}, timing dict).
    Timing methodology (fixed after the first smoke test, where the first model's first mode included CUDA start-up):
      * one untimed warm-up batch per model and mode (CUDA context, cuBLAS/cuDNN handles, kernel selection);
      * torch.cuda.synchronize() before and after every timed section;
      * `reps` timed passes over all images, median reported; preprocessing (views + tensor conversion on CPU) and the GPU
        forward are timed separately, so CPU-bound and GPU-bound costs are distinguishable;
      * throughput is given per IMAGE and per CROP (multicrop = 6 crops per image)."""
    import statistics
    import torch
    out, timing = {}, {}
    sync = (lambda: torch.cuda.synchronize()) if device == "cuda" else (lambda: None)
    for name in names:
        t0 = time.time(); model, kind = load(name, device); timing[f"{name}_load_s"] = round(time.time() - t0, 2)
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        dtype = next(model.parameters()).dtype
        for mode in modes:
            embed(model, kind, [v for im in images[:batch] for v in views(im, mode, kind)], device); sync()     # warm-up, untimed
            t_pre, t_fwd, acc = [], [], {}
            for rep in range(reps):
                tp = tf = 0.0
                for i in range(0, len(images), batch):
                    chunk = images[i:i + batch]
                    a = time.time(); crops = [v for im in chunk for v in views(im, mode, kind)]; x = _to_tensor(crops, kind, device, dtype); sync()
                    b = time.time(); e = _forward(model, kind, x); sync(); c = time.time(); tp += b - a; tf += c - b
                    if rep == 0:
                        nv = len(crops) // len(chunk)
                        for k, v in e.items():
                            acc.setdefault(k, []).append(v.reshape(len(chunk), nv, -1))
                t_pre.append(tp); t_fwd.append(tf)
            for k, v in acc.items():
                out[f"{name}|{mode}|{k}"] = np.concatenate(v).astype(np.float16)
            nv = 6 if mode == "multicrop" else 1; pre, fwd = statistics.median(t_pre), statistics.median(t_fwd)
            timing[f"{name}_{mode}_img_per_s"] = round(len(images) / (pre + fwd), 2)
            timing[f"{name}_{mode}_crops_per_s_gpu_only"] = round(len(images) * nv / fwd, 1)
            timing[f"{name}_{mode}_preprocess_share"] = round(pre / (pre + fwd), 3)
        if device == "cuda":
            timing[f"{name}_peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        log(f"[features] {name}: {timing}")
    return out, timing


def _forward(model, kind, x):
    import torch
    with torch.inference_mode():
        if kind == "clip":
            e = model(pixel_values=x).image_embeds.float()
            return {"emb": torch.nn.functional.normalize(e, dim=-1).cpu().numpy()}
        o = model(pixel_values=x).last_hidden_state.float()
        return {"emb": torch.nn.functional.normalize(o[:, 0], dim=-1).cpu().numpy(),
                "patchmean": torch.nn.functional.normalize(o[:, 1:].mean(1), dim=-1).cpu().numpy()}


def forensic16(rgb):
    """Comparator: mean + std over the V1 64 px / 32 px patch grid of the 8 V1 forensic statistics, computed with the EXACT V1
    implementation (ai_detection_module.features_forensic.patch_feature_matrix, Config defaults; used read-only). No fallback:
    if the V1 module is missing the call fails, so no substitute values can enter a comparison."""
    FF, Config = v1_forensic_modules()
    X, _, _, _ = FF.patch_feature_matrix(np.ascontiguousarray(rgb), Config())
    return np.r_[X.mean(0), X.std(0)].astype(np.float16)


def v1_forensic_modules():
    """Load ai_detection_module/{config,features_forensic}.py BY FILE PATH under a private package name, so the heavy
    ai_detection_module/__init__.py (torch, pipeline) is never imported. Files are used read-only."""
    import importlib.util, os, sys, types
    if "v1adm.features_forensic" in sys.modules:
        return sys.modules["v1adm.features_forensic"], sys.modules["v1adm.config"].Config
    here = os.path.dirname(os.path.abspath(__file__))
    base = next(p for p in (os.path.join(here, "..", "vendor_v1", "ai_detection_module"), os.path.join(here, "..", "..", "ai_detection_module"))
                if os.path.exists(os.path.join(p, "features_forensic.py")))
    pkg = types.ModuleType("v1adm"); pkg.__path__ = [base]; sys.modules["v1adm"] = pkg
    for name in ("config", "features_forensic"):
        spec = importlib.util.spec_from_file_location(f"v1adm.{name}", os.path.join(base, f"{name}.py"))
        m = importlib.util.module_from_spec(spec); sys.modules[f"v1adm.{name}"] = m; spec.loader.exec_module(m)
    return sys.modules["v1adm.features_forensic"], sys.modules["v1adm.config"].Config
