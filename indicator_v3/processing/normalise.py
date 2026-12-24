"""Common normalisation for EVERY V2 image, all classes and sources (PROTOCOL_V2.md §6.2): RGB, centre square crop, area
resize to 512, saved as PNG with no metadata. This removes file-format, size, EXIF and colour-profile differences between sources
(GenImage-style JPEG/PNG shortcuts).
Resolution history must not separate classes either. Human posters (CGL, about 500x750) are smaller than generated images (1024),
so upsampling only the human side would create a shortcut. Therefore AI and composite images of a domain are first resized to a
native size drawn from that domain's human-image size distribution (`match_native_size`), and only then normalised. Upsampling,
when it happens, then happens to both classes alike. Images below MIN_SIDE are rejected."""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageOps

SIDE = 512
MIN_SIDE = 320


def match_native_size(rgb: np.ndarray, target_wh, seed=0) -> np.ndarray:
    """Resize an AI/composite image to a human-image native size (w, h), keeping the aspect ratio by centre-cropping first."""
    tw, th = int(target_wh[0]), int(target_wh[1]); img = Image.fromarray(rgb).convert("RGB"); w, h = img.size
    ar = tw / th
    if w / h > ar:
        nw = round(h * ar); x = (w - nw) // 2; img = img.crop((x, 0, x + nw, h))
    else:
        nh = round(w / ar); y = (h - nh) // 2; img = img.crop((0, y, w, y + nh))
    return np.asarray(img.resize((tw, th), Image.LANCZOS), dtype=np.uint8)


class TooSmall(ValueError):
    pass


def normalise(img, side: int = SIDE, min_side: int = MIN_SIDE) -> np.ndarray:
    if isinstance(img, (bytes, bytearray)):
        img = Image.open(io.BytesIO(img))
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA"); bg = Image.new("RGBA", img.size, (255, 255, 255, 255)); img = Image.alpha_composite(bg, img)
    img = img.convert("RGB")
    w, h = img.size
    if min(w, h) < min_side:
        raise TooSmall(f"{w}x{h} < {min_side}")
    s = min(w, h); x, y = (w - s) // 2, (h - s) // 2
    img = img.crop((x, y, x + s, y + s))
    if s != side:
        img = img.resize((side, side), Image.LANCZOS if s > side else Image.BICUBIC)
    return np.asarray(img, dtype=np.uint8)


def png_bytes(rgb: np.ndarray) -> bytes:
    b = io.BytesIO(); Image.fromarray(rgb).save(b, "PNG"); return b.getvalue()
