"""Content conditions (they change the label, PROTOCOL_V2.md §5.4) and graphic-domain edits.

  conventional manipulation  -> photo N (V1 methods via indicator_v1/colab/nonai.py, used read-only) / graphic Ng (below)
                                applied to AI images it keeps ai_involved=1 and adds manipulation=1
  generative editing         -> photo P / graphic M (GPU inpainting in colab/v2data.py; masks from here)
  human overlay on AI design -> graphic M (CPU, below)
Every function is deterministic in its seed and returns (image uint8 RGB, mask uint8 0/255 of the EDITED pixels, metadata)."""
from __future__ import annotations

import hashlib
import importlib.util
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

STRATA = {"small": (0.01, 0.05), "medium": (0.05, 0.15), "large": (0.15, 0.35)}
GRAPHIC_NG_METHODS = ["text_replace", "colour_edit", "copy_move", "splice"]
_WORDS = ["SALE", "NEW", "OPEN", "50% OFF", "SUMMER", "FRESH", "EVENT", "TODAY", "BOOK NOW", "LIMITED", "CITY TOUR", "FREE"]


def rng_of(*parts):
    return np.random.default_rng(int(hashlib.sha256(("aawf_v2_edit|" + "|".join(map(str, parts))).encode()).hexdigest()[:8], 16))


def v1_nonai():
    """Load the V1 conventional-edit module READ-ONLY (never modified). In the Colab package it is shipped as v1_nonai.py."""
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (os.path.join(here, "v1_nonai.py"), os.path.join(here, "..", "..", "indicator_v1", "colab", "nonai.py")):
        if os.path.exists(p):
            spec = importlib.util.spec_from_file_location("v1_nonai", p); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
            return m
    raise FileNotFoundError("V1 nonai.py not found")


def rect_mask(shape, area_range, rng, max_tries=50):
    """Rectangle (rounded to the pixel grid) covering an area fraction drawn uniformly in area_range."""
    h, w = shape[:2]
    for _ in range(max_tries):
        a = rng.uniform(*area_range) * h * w; ar = rng.uniform(0.5, 2.0)
        rh, rw = int(round(np.sqrt(a / ar))), int(round(np.sqrt(a * ar)))
        if 4 <= rh < h and 4 <= rw < w:
            y, x = int(rng.integers(0, h - rh)), int(rng.integers(0, w - rw)); m = np.zeros((h, w), np.uint8); m[y:y + rh, x:x + rw] = 255
            return m
    raise RuntimeError("could not place mask")


def blob_mask(shape, area_range, rng):
    """Smooth irregular blob (union of ellipses) within area_range; for generative edits of graphic elements."""
    import cv2
    h, w = shape[:2]; target = rng.uniform(*area_range)
    for _ in range(60):
        m = np.zeros((h, w), np.uint8); cy, cx = rng.integers(h // 6, 5 * h // 6), rng.integers(w // 6, 5 * w // 6)
        r = np.sqrt(target * h * w / np.pi)
        for _k in range(int(rng.integers(2, 5))):
            ax = (int(r * rng.uniform(0.5, 1.2)), int(r * rng.uniform(0.5, 1.2)))
            c = (int(cx + rng.normal(0, r / 3)), int(cy + rng.normal(0, r / 3)))
            cv2.ellipse(m, c, ax, float(rng.uniform(0, 180)), 0, 360, 255, -1)
        f = (m > 0).mean()
        if area_range[0] <= f <= area_range[1]:
            return m
    return rect_mask(shape, area_range, rng)


def _font(size):
    for f in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial.ttf", "LiberationSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def text_replace(rgb, mask, rng):
    """Cover the mask box with its median border colour and write new text: a typical manual poster edit."""
    ys, xs = np.where(mask > 0); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    border = np.concatenate([rgb[y0, x0:x1], rgb[y1 - 1, x0:x1], rgb[y0:y1, x0], rgb[y0:y1, x1 - 1]])
    bg = tuple(int(v) for v in np.median(border, 0)); fg = tuple(255 - v for v in bg)
    im = Image.fromarray(rgb.copy()); d = ImageDraw.Draw(im); d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=bg)
    word = _WORDS[int(rng.integers(len(_WORDS)))]; fs = max(8, int((y1 - y0) * 0.6)); font = _font(fs)
    while fs > 8 and d.textlength(word, font=font) > (x1 - x0) * 0.95:
        fs -= 2; font = _font(fs)
    d.text((x0 + 2, y0 + max(0, ((y1 - y0) - fs) // 2)), word, fill=fg, font=font)
    return np.asarray(im), {"text": word, "bg": bg}


def colour_edit(rgb, mask, rng):
    import cv2
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.int16); shift = int(rng.integers(30, 150))
    m = mask > 0; hsv[..., 0][m] = (hsv[..., 0][m] + shift) % 180
    conv = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    out = rgb.copy(); out[m] = conv[m]            # pixels outside the mask stay bit-identical (no HSV round-trip error)
    return out, {"hue_shift": shift}


def graphic_conventional_edit(rgb, seed, donor=None, method=None):
    """Ng: one conventional (non-generative) edit of a human design. Mask area 2-15%."""
    rng = rng_of("ng", seed); method = method or GRAPHIC_NG_METHODS[int(rng.integers(len(GRAPHIC_NG_METHODS)))]
    if method == "splice" and donor is None:
        method = "copy_move"
    mask = rect_mask(rgb.shape, (0.02, 0.15), rng)
    if method == "text_replace":
        out, md = text_replace(rgb, mask, rng)
    elif method == "colour_edit":
        out, md = colour_edit(rgb, mask, rng)
    else:
        N = v1_nonai(); out = N.make_edit(method, rgb, mask, seed=int(rng.integers(2**31)), donor=donor)
        out = out[0] if isinstance(out, tuple) else out; md = {}
    return np.asarray(out, np.uint8), mask, {"method": method, **md}


def human_overlay_on_ai(ai_rgb, human_rgb, seed):
    """M (overlay type): a rectangle of a HUMAN design (text/logo area) pasted onto an AI poster. The returned mask marks the
    AI-GENERATED pixels (everything outside the pasted rectangle), because localisation targets AI content."""
    rng = rng_of("overlay", seed); h, w = ai_rgb.shape[:2]
    pm = rect_mask((h, w), (0.10, 0.30), rng); ys, xs = np.where(pm > 0); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    hy, hx = int(rng.integers(0, human_rgb.shape[0] - (y1 - y0) + 1)), int(rng.integers(0, human_rgb.shape[1] - (x1 - x0) + 1))
    out = ai_rgb.copy(); out[y0:y1, x0:x1] = human_rgb[hy:hy + (y1 - y0), hx:hx + (x1 - x0)]
    return out, (255 - pm).astype(np.uint8), {"pasted_box": [int(x0), int(y0), int(x1), int(y1)], "ai_area": float((pm == 0).mean())}


def ai_area(mask):
    return float((np.asarray(mask) >= 128).mean())


def stratum_of(area):
    for k, (a, b) in STRATA.items():
        if a <= area < b:
            return k
    return "outside"
