"""V3 generator families for the G3 LOGO measure (config/v3_dev_criteria.json, common.families; frozen 2026-12-14).

Criteria text: "V2 global_head/select.py family() on the normalised name (eval/families.norm), with V3 additions: 'playground' ->
playground, 'sd-3' -> sd3. Modern families: diffusion/transformer families (sdxl, sd2, sd3, flux, pixart, playground, dit,
Stable-Diffusion-1.x fine-tunes pooled as 'sd1-finetunes', other OpenFake open generators by name) with >= 10 train-role full-AI
images. GAN families (biggan, progan, stylegan*, styleganxl, stylesanxl, styleswin) are reported separately."

Operationalisation (config/v3_day3_spec.json, `families`; written before any Day-3 result):
  1. s = norm(name). 'playground' in s -> playground; 'sd-3' in s -> sd3; then V2 select.family(s) (sdxl / sd2 / pixart / flux / sd3).
  2. GAN: s is biggan / progan / styleswin / stylesanxl or starts with 'stylegan' (incl. styleganxl), or the Community Forensics
     'architecture' field contains 'gan' -> family = s, gan = True (not in the G3 mean).
  3. SD-1.x fine-tunes -> 'sd1-finetunes': OpenFake names 'sd-1-*', 'stable-diffusion-v1-*', 'sd-v1-*'; Community Forensics
     Hugging Face repository ids ('org/name', after rules 1-2) without 'xl' in the name (CF's community models are diffusers
     fine-tunes, mostly of SD-1.x); with 'xl' in the name -> sdxl.
  4. Everything else: family = s (OpenFake generators by name; CF 'dit' -> dit).
Editors of partial images map the same way ('sdxl-inpaint' -> sdxl, 'sd2-inpaint' -> sd2)."""
from __future__ import annotations

import re

from eval.families import norm

GAN_NAMES = {"biggan", "progan", "styleswin", "stylesanxl"}
_SD1 = re.compile(r"^(sd-1(-|$)|sd-v1(-|$)|stable-diffusion-v1(-|$)|stable-diffusion-1(-|$))")
_V2_KEYS = (("stable-diffusion-xl", "sdxl"), ("sdxl", "sdxl"), ("stable-diffusion-2", "sd2"), ("sd2", "sd2"), ("pixart", "pixart"),
            ("flux", "flux"), ("stable-diffusion-3", "sd3"), ("sd3", "sd3"))     # = V2 global_head/select.family (byte-exact copy)


def v2_family(s):
    """V2 global_head/select.family on an already normalised name (same keys and order; select.py itself is not imported here so this
    module stays importable without numpy-heavy deps; tests check equality with select.family)."""
    for key, fam in _V2_KEYS:
        if key in s:
            return fam
    return s


def family_v3(name, cf=False, architecture=None):
    """(family, is_gan) of a generator / editor name. cf=True for Community Forensics rows (repo-id rule, architecture field)."""
    raw = str(name or "").strip()
    s = norm(raw)
    if not s:
        return "", False
    if "playground" in s:
        return "playground", False
    if "sd-3" in s:
        return "sd3", False
    f = v2_family(s)
    if f != s:
        return f, False
    if s in GAN_NAMES or s.startswith("stylegan") or (cf and "gan" in str(architecture or "").lower()):
        return s, True
    if _SD1.search(s):
        return "sd1-finetunes", False
    if cf and "/" in raw:
        return ("sdxl" if "xl" in s.split("/")[-1] else "sd1-finetunes"), False
    return s, False


def row_family(r):
    """Family of an index row (generator, else editor). Returns (family, is_gan); ('', False) for authentic rows."""
    if not int(r.get("ai_involved", 0)):
        return "", False
    cf = str(r.get("cell", "")).startswith("cf_")
    return family_v3(r.get("generator") or r.get("editor") or r.get("model"), cf=cf, architecture=r.get("architecture"))
