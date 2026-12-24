"""Controlled processing conditions for AAWF V2 (PROTOCOL_V2.md §5.4). Applied identically to AI and non-AI images.

Families: clean, jpeg, resize, crop, blur, noise (signal-level conditions; the label does not change).
Content conditions (conventional manipulation, generative editing) change the label and live in processing/content_edits.py.
Sets:
  K_TRAIN   may be used in any fit, selection, weight, threshold                    (phase "dev")
  K_UNK     combinations used ONLY as development evaluation rows                   (phase "dev_eval")
  RESERVED  used ONLY on the sealed test after the V2 freeze                        (phase "sealed_test")
Every function is deterministic given (name, image, seed). Output: uint8 RGB with the input's size, except resize-type conditions,
which return the processed image re-normalised to the input size (so every detector sees the same canvas size; the resampling
traces remain)."""
from __future__ import annotations

import hashlib
import io

import numpy as np
from PIL import Image, ImageFilter

K_TRAIN = ["clean", "jpeg60", "jpeg80", "resize0.5", "resize0.75", "resize1.5", "crop0.8", "crop0.6", "blur0.4", "blur0.8",
           "noise2", "noise4"]
K_UNK = ["jpeg70+blur0.4", "resize0.75+jpeg60", "crop0.7+resize0.5"]
RESERVED = ["webp_q80", "social_chain_1080_jpeg75", "design_tool_png_reexport", "screenshot_rescale_0.8"]
FAMILIES = ["clean", "jpeg", "resize", "crop", "blur", "noise"]
PHASE_SETS = {"dev": set(K_TRAIN), "dev_eval": set(K_TRAIN) | set(K_UNK), "sealed_test": set(K_TRAIN) | set(K_UNK) | set(RESERVED)}


def family(name: str) -> str:
    """Condition family of the FIRST/dominant operation (combinations count for the family of their first step)."""
    head = name.split("+")[0]
    for f in FAMILIES:
        if head.startswith(f):
            return f
    if head in RESERVED:
        return "reserved"
    raise ValueError(f"unknown condition {name}")


def assert_allowed(name: str, phase: str):
    if name not in PHASE_SETS[phase]:
        raise PermissionError(f"condition {name!r} is not allowed in phase {phase!r}")


def _seed(name, seed):
    return int(hashlib.sha256(f"aawf_v2_cond|{name}|{seed}".encode()).hexdigest()[:8], 16)


def _jpeg(im, q, subsampling=2):
    b = io.BytesIO(); im.save(b, "JPEG", quality=int(q), subsampling=subsampling); b.seek(0)
    return Image.open(b).convert("RGB")


def _resize_roundtrip(im, s):
    w, h = im.size
    small = im.resize((max(8, round(w * s)), max(8, round(h * s))), Image.BICUBIC if s > 1 else Image.LANCZOS)
    return small.resize((w, h), Image.BICUBIC)


def _crop(im, f, rng):
    w, h = im.size; cw, ch = round(w * f), round(h * f)
    x, y = int(rng.integers(0, w - cw + 1)), int(rng.integers(0, h - ch + 1))
    return im.crop((x, y, x + cw, y + ch)).resize((w, h), Image.BICUBIC)


def _step(im, op, rng):
    if op == "clean":
        return im
    if op.startswith("jpeg"):
        return _jpeg(im, int(op[4:]))
    if op.startswith("resize"):
        return _resize_roundtrip(im, float(op[6:]))
    if op.startswith("crop"):
        return _crop(im, float(op[4:]), rng)
    if op.startswith("blur"):
        return im.filter(ImageFilter.GaussianBlur(float(op[4:])))
    if op.startswith("noise"):
        a = np.asarray(im).astype(np.float32) + rng.normal(0, float(op[5:]), (im.size[1], im.size[0], 3))
        return Image.fromarray(np.clip(np.round(a), 0, 255).astype(np.uint8))
    if op == "webp_q80":
        b = io.BytesIO(); im.save(b, "WEBP", quality=80); b.seek(0); return Image.open(b).convert("RGB")
    if op == "social_chain_1080_jpeg75":       # platform-like: long side to 1080 (from the 512 canvas this upsamples), JPEG 75, back
        w, h = im.size; s = 1080 / max(w, h)
        big = im.resize((round(w * s), round(h * s)), Image.BICUBIC)
        return _jpeg(big, 75).resize((w, h), Image.LANCZOS)
    if op == "design_tool_png_reexport":       # design-tool style: sRGB PNG re-export after a 2x canvas render and downscale
        w, h = im.size
        b = io.BytesIO(); im.resize((2 * w, 2 * h), Image.BICUBIC).resize((w, h), Image.LANCZOS).save(b, "PNG", optimize=True); b.seek(0)
        return Image.open(b).convert("RGB")
    if op == "screenshot_rescale_0.8":
        return _resize_roundtrip(im, 0.8)
    raise ValueError(f"unknown operation {op}")


def apply(name: str, rgb: np.ndarray, seed, phase: str) -> np.ndarray:
    """Apply condition `name` (ops joined by '+', applied left to right). `phase` enforces the K_TRAIN / K_UNK / RESERVED separation."""
    assert_allowed(name, phase)
    rng = np.random.default_rng(_seed(name, seed)); im = Image.fromarray(np.asarray(rgb, dtype=np.uint8)).convert("RGB")
    for op in name.split("+"):
        im = _step(im, op, rng)
    out = np.asarray(im.convert("RGB"), dtype=np.uint8)
    assert out.shape == np.asarray(rgb).shape, (name, out.shape)
    return out
