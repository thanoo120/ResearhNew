"""Fast local features: ONE DINOv2 forward pass at high resolution instead of 225 crop passes (PROTOCOL_V2.md §5.2).

The 512 px working image is resized to `res` (default 896 = 64 x 14 px tokens). Patch tokens are mean-pooled inside each V1 box
(64 px boxes, stride 32 px on the 512 px canvas -> 15 x 15 = 225 boxes), so the output is a drop-in replacement for the V1
`crop`/`grid` patch features: array (225, d), plus the box geometry. V1's 'grid' mode was the same idea at 518 px; this tests whether
higher token density (8 x 8 tokens per box instead of 4.6 x 4.6) recovers the crop-mode accuracy at a fraction of the cost.
`measure()` reports wall time and peak memory (CUDA allocator on GPU, process RSS delta on CPU)."""
from __future__ import annotations

import time

import numpy as np

PATCH, STRIDE, SIDE = 64, 32, 512


def boxes(side=SIDE):
    ys = list(range(0, side - PATCH + 1, STRIDE)); xs = list(range(0, side - PATCH + 1, STRIDE))
    return ys, xs


_POOL = {}


def pool_matrix(n, device="cpu"):
    """(225, n*n) averaging matrix: row i = uniform weights over the tokens of box i, with exactly the token ranges of the original
    per-box loop (floor/ceil of the box edges on the n x n token grid). One matmul replaces 225 slice/mean/normalise/copy steps."""
    import torch
    key = (n, str(device))
    if key not in _POOL:
        ys, xs = boxes(); scale = n / SIDE; W = np.zeros((len(ys) * len(xs), n * n), np.float32); i = 0
        for y in ys:
            for x0 in xs:
                a, b = int(np.floor(y * scale)), int(np.ceil((y + PATCH) * scale)); c, e = int(np.floor(x0 * scale)), int(np.ceil((x0 + PATCH) * scale))
                idx = (np.arange(a, b)[:, None] * n + np.arange(c, e)[None, :]).ravel(); W[i, idx] = 1.0 / len(idx); i += 1
        _POOL[key] = torch.from_numpy(W).to(device)
    return _POOL[key]


def grid_features(model, rgb, res=896, device="cpu"):
    import torch
    from PIL import Image
    from features.extract import MEAN, STD
    assert rgb.shape[:2] == (SIDE, SIDE), "expects the normalised 512 px canvas"
    tok = 14; n = res // tok; res = n * tok
    x = np.asarray(Image.fromarray(rgb).resize((res, res), Image.BICUBIC), np.float32) / 255.0
    x = (x - np.array(MEAN["dino"], np.float32)) / np.array(STD["dino"], np.float32)
    t = torch.from_numpy(x.transpose(2, 0, 1)[None]).to(device=device, dtype=next(model.parameters()).dtype)
    with torch.inference_mode():
        o = model(pixel_values=t).last_hidden_state[0, 1:].float()          # (n*n, d); DINOv2-base/small have no register tokens
        feats = torch.nn.functional.normalize(pool_matrix(n, o.device) @ o, dim=1).cpu().numpy()   # one transfer per image
    return feats.astype(np.float16), boxes()


def grid_features_batch(model, rgbs, res=896, device="cpu", batch=8):
    """grid_features for several 512 px canvases with one forward pass per `batch` images (sealed scoring on GPU). Per image the
    computation is the same as grid_features; only the batched kernels' floating-point summation order can differ (tests_app checks
    the equivalence and the unchanged decisions)."""
    import torch
    from PIL import Image
    from features.extract import MEAN, STD
    tok = 14; n = res // tok; res = n * tok; out = []
    mu, sd = np.array(MEAN["dino"], np.float32), np.array(STD["dino"], np.float32); dt = next(model.parameters()).dtype
    for i in range(0, len(rgbs), batch):
        part = rgbs[i:i + batch]
        assert all(r.shape[:2] == (SIDE, SIDE) for r in part), "expects the normalised 512 px canvas"
        x = np.stack([(np.asarray(Image.fromarray(r).resize((res, res), Image.BICUBIC), np.float32) / 255.0 - mu) / sd for r in part])
        t = torch.from_numpy(x.transpose(0, 3, 1, 2)).to(device=device, dtype=dt)
        with torch.inference_mode():
            o = model(pixel_values=t).last_hidden_state[:, 1:].float()                       # (b, n*n, d)
            f = torch.nn.functional.normalize(torch.einsum("bn,knd->kbd", pool_matrix(n, o.device), o), dim=2).cpu().numpy()
        out.extend(f.astype(np.float16))
    return out


def grid_features_loop(model, rgb, res=896, device="cpu"):
    """Reference implementation (the original per-box loop), kept for the equivalence test in tests_v2."""
    import torch
    from PIL import Image
    from features.extract import MEAN, STD
    assert rgb.shape[:2] == (SIDE, SIDE), "expects the normalised 512 px canvas"
    tok = 14; n = res // tok; res = n * tok
    x = np.asarray(Image.fromarray(rgb).resize((res, res), Image.BICUBIC), np.float32) / 255.0
    x = (x - np.array(MEAN["dino"], np.float32)) / np.array(STD["dino"], np.float32)
    t = torch.from_numpy(x.transpose(2, 0, 1)[None]).to(device=device, dtype=next(model.parameters()).dtype)
    with torch.inference_mode():
        o = model(pixel_values=t).last_hidden_state[0, 1:].float()
    d = o.shape[-1]; P = o.reshape(n, n, d)
    ys, xs = boxes(); scale = n / SIDE; feats = np.zeros((len(ys) * len(xs), d), np.float32); i = 0
    for y in ys:
        for x0 in xs:
            a, b = int(np.floor(y * scale)), int(np.ceil((y + PATCH) * scale)); c, e = int(np.floor(x0 * scale)), int(np.ceil((x0 + PATCH) * scale))
            v = P[a:b, c:e].reshape(-1, d).mean(0); feats[i] = torch.nn.functional.normalize(v, dim=0).cpu().numpy(); i += 1
    return feats.astype(np.float16), (ys, xs)


def measure(model, rgb, res=896, device="cpu", reps=3):
    import os
    import torch
    rss = None
    try:
        import psutil
        proc = psutil.Process(os.getpid()); rss0 = proc.memory_info().rss
    except ImportError:
        proc = None
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    grid_features(model, rgb, res, device)                                   # warm-up
    t0 = time.time()
    for _ in range(reps):
        grid_features(model, rgb, res, device)
    if device == "cuda":
        torch.cuda.synchronize()
    dt = (time.time() - t0) / reps
    if proc is not None:
        rss = round((proc.memory_info().rss - rss0) / 2**20, 1)
    peak = round(torch.cuda.max_memory_allocated() / 2**30, 3) if device == "cuda" else None
    return {"res": res, "seconds_per_image": round(dt, 3), "peak_vram_gb": peak, "rss_delta_mb": rss}
