"""V3 processing conditions (PROTOCOL_V3_DEV.md §6). Extends the byte-exact V2 copy processing/conditions.py WITHOUT modifying it.

Owner decision 2026-12-13: WebP and AVIF augmentation is approved for V3 training, with SEPARATE unseen conditions for evaluation.
  K_TRAIN_V3  = V2 K_TRAIN + WebP q90/q70/q50 + AVIF q60/q40 + resize0.75+webp_q70          (training and development)
  K_UNK_V3    = V2 K_UNK + avif_q50+crop0.8                                                (development check of unseen combinations)
  PILOT_V3    = conditions never used in V3 training or development, for the sealed pilot only:
                webp_q35 and avif_q25 (qualities below the training range), jpeg90+webp_q60 (double compression chain),
                social_v3_1280_webp75 (platform-like: long side 1280, WebP 75, back), screenshot_v3_0.67_sharpen.
The V2 RESERVED set (webp_q80, social_chain_1080_jpeg75, design_tool_png_reexport, screenshot_rescale_0.8) is not used by V3.
A pilot condition refuses unless phase == "v3_pilot" (only eval/score_pilot.py, after the V3 freeze)."""
from __future__ import annotations

import hashlib
import io

import numpy as np
from PIL import Image, ImageFilter

from processing import conditions as V2

K_TRAIN_V3 = list(V2.K_TRAIN) + ["webp_q90", "webp_q70", "webp_q50", "avif_q60", "avif_q40", "resize0.75+webp_q70"]
K_UNK_V3 = list(V2.K_UNK) + ["avif_q50+crop0.8"]
PILOT_V3 = ["webp_q35", "avif_q25", "jpeg90+webp_q60", "social_v3_1280_webp75", "screenshot_v3_0.67_sharpen"]
PHASES = {"dev": set(K_TRAIN_V3), "dev_eval": set(K_TRAIN_V3) | set(K_UNK_V3), "v3_pilot": {"clean"} | set(PILOT_V3)}
FAMILIES = ["clean", "jpeg", "resize", "crop", "blur", "noise", "webp", "avif"]


def family(name: str) -> str:
    head = name.split("+")[0]
    for f in FAMILIES:
        if head.startswith(f):
            return f
    if head in PILOT_V3:
        return "pilot"
    raise ValueError(f"unknown condition {name}")


def assert_allowed(name: str, phase: str):
    if phase not in PHASES:
        raise PermissionError(f"unknown phase {phase!r}")
    if name not in PHASES[phase]:
        raise PermissionError(f"condition {name!r} is not allowed in phase {phase!r}")


def _seed(name, seed):
    return int(hashlib.sha256(f"aawf_v3_cond|{name}|{seed}".encode()).hexdigest()[:8], 16)


def _codec(im, fmt, q):
    b = io.BytesIO(); im.save(b, fmt, quality=int(q)); b.seek(0)
    return Image.open(b).convert("RGB")


def _step(im, op, rng):
    if op.startswith("webp_q"):
        return _codec(im, "WEBP", int(op[6:]))
    if op.startswith("avif_q"):
        return _codec(im, "AVIF", int(op[6:]))
    if op == "social_v3_1280_webp75":
        w, h = im.size; s = 1280 / max(w, h)
        r = im.resize((max(8, round(w * s)), max(8, round(h * s))), Image.LANCZOS if s < 1 else Image.BICUBIC)
        return _codec(r, "WEBP", 75).resize((w, h), Image.LANCZOS if s > 1 else Image.BICUBIC)
    if op == "screenshot_v3_0.67_sharpen":
        w, h = im.size; r = im.resize((max(8, round(w * 0.67)), max(8, round(h * 0.67))), Image.LANCZOS)
        return r.filter(ImageFilter.UnsharpMask(radius=1.0, percent=60, threshold=2)).resize((w, h), Image.BICUBIC)
    return V2._step(im, op, rng)        # clean / jpeg / resize / crop / blur / noise: the V2 implementation, unchanged


def apply(name: str, rgb: np.ndarray, seed, phase: str) -> np.ndarray:
    """Apply condition `name` (ops joined by '+', left to right) at the image's own resolution; output has the input shape."""
    assert_allowed(name, phase)
    rng = np.random.default_rng(_seed(name, seed)); im = Image.fromarray(np.asarray(rgb, dtype=np.uint8)).convert("RGB")
    for op in name.split("+"):
        im = _step(im, op, rng)
    out = np.asarray(im.convert("RGB"), dtype=np.uint8)
    assert out.shape == np.asarray(rgb).shape, (name, out.shape)
    return out


def codec_support():
    """WebP / AVIF availability in this runtime (AVIF needs Pillow >= 11.3 wheels or pillow-avif-plugin)."""
    ok = {}
    x = Image.fromarray(np.zeros((16, 16, 3), np.uint8))
    for fmt in ("WEBP", "AVIF"):
        try:
            _codec(x, fmt, 50); ok[fmt] = True
        except Exception:  # noqa: BLE001
            ok[fmt] = False
    return ok
