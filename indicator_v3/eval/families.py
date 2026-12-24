"""Generator-family exclusion for AAWF V2 (PROTOCOL_V2.md §6.1, §6.6). ONE definition, used by every data builder (v2data),
feature runner (run_extract), selection step (global_head/select, fusion/fit) and the seal check (eval/seal).

Families that appear in any unseen-generator test cell are excluded from ALL training, development, calibration and model
selection data. Matching is on normalised names (lower case; '_', ' ' and '.' -> '-'), against every name field of a row,
so 'Z-Image-Turbo', 'z_image_turbo', 'zimage' and 'Tongyi-MAI/Z-Image-Turbo' are all caught."""
from __future__ import annotations

import re

UNSEEN_FAMILIES = ("kandinsky", "gpt-image", "midjourney", "nano-banana", "gemini", "imagen", "ideogram", "recraft", "z-image")
_PATTERNS = {   # family -> regex on the normalised name ('imagen' must not match the real-image source 'imagenet')
    "kandinsky": r"kandinsky",
    "gpt-image": r"gpt-image|chatgpt-image",
    "midjourney": r"mid-?journey",
    "nano-banana": r"nano-?banana",
    "gemini": r"gemini",
    "imagen": r"imagen(?!et)",
    "ideogram": r"ideogram",
    "recraft": r"recraft",
    "z-image": r"(?<![a-y0-9])z-?image",
}
_RX = {f: re.compile(p) for f, p in _PATTERNS.items()}
assert set(_RX) == set(UNSEEN_FAMILIES)
NAME_FIELDS = ("generator", "editor", "model", "model_name", "base_model", "method")


def norm(name) -> str:
    return re.sub(r"-+", "-", re.sub(r"[\s_.]+", "-", str(name or "").strip().lower()))


def unseen_family(*names):
    """The unseen family a name belongs to, else None."""
    for n in names:
        s = norm(n)
        if not s:
            continue
        for fam in UNSEEN_FAMILIES:
            if _RX[fam].search(s):
                return fam
    return None


def row_family(row: dict):
    """Unseen family of a manifest/index row (any name field), else None."""
    return unseen_family(*(row.get(k) for k in NAME_FIELDS))


def assert_no_unseen(rows, where: str):
    """Raise if any row of a training/dev/calibration/selection set belongs to an unseen family."""
    bad = {}
    for r in rows:
        f = row_family(r)
        if f:
            bad[f] = bad.get(f, 0) + 1
    if bad:
        raise ValueError(f"{where}: rows of unseen-test generator families found {bad}; they must not enter training/dev/selection")
