"""AAWF V2 data preparation and GPU smoke test (Colab). PROTOCOL_V2.md §6-7.

Reuses the V1 generation pipeline READ-ONLY (shipped unchanged in the package as v1_datagen.py / v1_nonai.py; their sha256 values are
recorded in package_info.json). Every image of every class goes through processing.normalise (and, for AI/composite graphics,
match_native_size first), every candidate passes eval.check_candidate.Gate, every written image gets a manifest row with sha256.
Stages are resumable (existing files are skipped) and support dry=True (deterministic CPU stand-ins for generators) for testing.

Stages
  smoke(out)                       measured GPU resources, stream availability, OpenFake per-model counts   -> smoke_report.json
  build_sealed_test(out, ...)      the 17 cells of config/v2_test_design.json                              -> manifest.jsonl
  build_traindev(out, ...)         initial feasibility training/dev data (PROTOCOL §6.2)                   -> manifest.jsonl
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_ROOT = HERE if os.path.exists(os.path.join(HERE, "processing")) else os.path.dirname(HERE)
sys.path.insert(0, PKG_ROOT)
from processing.normalise import normalise, match_native_size, png_bytes, TooSmall  # noqa: E402
from processing import content_edits as CE  # noqa: E402
from eval.families import UNSEEN_FAMILIES, unseen_family, row_family  # noqa: E402  (single definition, PROTOCOL §6.6)

DATASETS = {   # pinned revisions (HF API, 2026-12-05)
    "openfake": ("ComplexDataLab/OpenFake", "d55c35d7425ae688a161c5026000352e0e91d331", "cc-by-nc-4.0"),
    "cf_small": ("OwensLab/CommunityForensics-Small", "6c539a534c07917307c381f5af4053c6091b5278", "cc-by-nc-sa-4.0"),
    "cgl": ("creative-graphic-design/CGL-Dataset", "8762b7ad1f1fb8e19ba5435dfbf14f9031d0442d", "cc-by-nc-sa-4.0 (mirror; official UNVERIFIED)"),
    "magazine": ("creative-graphic-design/Magazine", "9b4981b46a4493b299a5412083b959ae4119e928", "unknown -> research only"),
}
GEN_MODELS = {  # text-to-image models for graphics (ungated); inpainting editors come from V1 datagen.MODELS
    "sdxl_base": ("stabilityai/stable-diffusion-xl-base-1.0", "462165984030d82259a11f4367a4eed129e94a7b", "openrail++"),
    "pixart_sigma": ("PixArt-alpha/PixArt-Sigma-XL-2-1024-MS", "e102b3591cc82e97071b8b4cb90d834d0c487207", "openrail++"),
    "kandinsky_t2i": ("kandinsky-community/kandinsky-2-2-decoder", "9ae140d347fed8ce6e8bb3005dcc1f48543bb8e3", "apache-2.0"),
    "kandinsky_prior": ("kandinsky-community/kandinsky-2-2-prior", "9fc51ad5732afc5d031724219d22e6c42179c5a8", "apache-2.0"),
}
# Unseen commercial generators (OpenFake core TEST split; owner's preference 2026-12-07; eligibility counts in PROTOCOL §6.5)
OPENFAKE_PHOTO_MODELS = {"F_unseen_gpt-image-1.5": ["gpt-image-1.5"], "F_unseen_midjourney-7": ["midjourney-7"], "F_unseen_nano-banana-pro": ["nano-banana-pro"]}
# graphic Midjourney-7 cell replaced by Z-Image-Turbo (owner approval 2026-12-06): midjourney-7 has 36 strictly eligible design prompts
# in OpenFake core/test (60 needed) and exists in no other core split; z-image-turbo has 753 (PROTOCOL §6.1 eligibility audit)
OPENFAKE_GRAPHIC_MODELS = {"G_unseen_gpt-image-1.5": ["gpt-image-1.5"], "G_unseen_z-image-turbo": ["z-image-turbo"]}
COMMERCIAL_GRAPHIC_MODELS = None      # the former pooled recraft/ideogram cell is withdrawn (too few strictly eligible prompts)
# UNSEEN_FAMILIES / unseen_family come from eval/families.py (includes "z-image" since 2026-12-06)
OI_TEST = {  # Open Images V7 TEST split (V1 used the validation split): disjoint from V1 by construction, re-checked by the gate
    "images": "https://storage.googleapis.com/openimages/2018_04/test/test-images-with-rotation.csv",
    "seg": "https://storage.googleapis.com/openimages/v5/test-annotations-object-segmentation.csv",
    "maskzip": "https://storage.googleapis.com/openimages/v5/test-masks/test-masks-{c}.zip",
    "img": "https://open-images-dataset.s3.amazonaws.com/test/{id}.jpg",
}
POSTER_WORDS = ("poster", "flyer", "infographic", "banner", "advert", "brochure", "menu", "logo", "typography", "leaflet", "billboard")
# ---- prompt-based domain eligibility for OpenFake rows (PROTOCOL §6.5). Deterministic text rules only (no model is used to select
# test images, so no candidate detector can bias the test set). Anything not clearly one domain is INELIGIBLE, never guessed.
import re as _re
_DESIGN = _re.compile(r"\b(poster|flyer|flier|infographic|banner ad|web banner|advertisement|advert|ad design|brochure|leaflet|"
                      r"book cover|magazine cover|album cover|menu design|restaurant menu|logo design|typograph\w*|graphic design|"
                      r"packaging design|label design|social media post|instagram post|event invitation|invitation card|greeting card|"
                      r"business card|billboard design|promotional (?:graphic|image|design))\b", _re.I)
_SCENE = _re.compile(r"\b(on|against|covering) (?:a|the) (?:wall|fence|pole|window|door)\b|\bhanging\b|\bin the background\b|"
                     r"\b(?:street|subway|station|room|bedroom|shop window) with\b|\bphoto(?:graph)? of (?:a|an|the) (?:poster|billboard|flyer)\b|"
                     r"\b(?:poster|billboard|flyer|banner)s? (?:on|in|above|over|along)\b", _re.I)
_NONPHOTO = _re.compile(r"\b(illustration|illustrated|cartoon|anime|manga|drawing|drawn|sketch|painting|painted|watercolou?r|oil on canvas|"
                        r"vector|clip ?art|icon|logo|3d render|rendered|cgi|digital art|concept art|pixel art|comic|sticker|emoji|"
                        r"text that says|lettering|font|poster|flyer|banner|billboard|signage|infographic|diagram|chart|screenshot|meme)\b", _re.I)


def prompt_domain(prompt):
    """'graphic' : the prompt asks for a designed graphic (design noun present) and does not place it in a photographed scene;
    'photo'   : no design or non-photographic medium term at all;
    'ineligible': everything else (missing prompt, graphic-in-scene, illustration/painting/render styles, ambiguous)."""
    p = (prompt or "").strip()
    if not p:
        return "ineligible"
    if _DESIGN.search(p):
        return "ineligible" if _SCENE.search(p) else "graphic"
    return "ineligible" if _NONPHOTO.search(p) else "photo"


PRODUCTS = ["coffee shop", "scooter rental", "bakery", "smartphone", "running shoes", "skin care", "summer festival", "book fair",
            "yoga class", "tea estate tour", "fresh juice", "electronics sale", "travel agency", "music concert", "pet shop", "furniture"]
STYLES = ["flat vector", "bold modern", "minimalist", "retro", "photographic", "colourful gradient"]
PRODUCTS += ["car wash", "dental clinic", "language school", "spice market", "cycling club", "home bakery delivery", "film night",
             "charity run"]                                                                   # 24 products
LAYOUTS = ["centred hero image", "split layout", "grid of tiles", "full-bleed photo with text band", "diagonal composition"]
# 24 x 6 x 5 = 720 prompt combinations, partitioned by hash: about 30 % 'test', the rest 'traindev'. Within a partition every prompt
# is used at most once per salt (one image per prompt), so prompts never repeat inside a test cell and never cross train <-> test.
_COMBOS = [(p, s, l) for p in range(len(PRODUCTS)) for s in range(len(STYLES)) for l in range(len(LAYOUTS))]


def v1():
    """V1 datagen module (read-only copy)."""
    import importlib
    if os.path.exists(os.path.join(PKG_ROOT, "v1_datagen.py")):
        sys.path.insert(0, PKG_ROOT); return importlib.import_module("v1_datagen")
    sys.path.insert(0, os.path.join(PKG_ROOT, "..", "indicator_v1", "colab")); return importlib.import_module("datagen")


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def seed_of(*parts):
    return int(_sha(("aawf_v2|" + "|".join(map(str, parts))).encode())[:8], 16)


def jpeg_quality_estimate(im):
    """A2: IJG-equivalent quality from the luminance quantisation table of a PIL JPEG (None if not a JPEG). Order-invariant."""
    q = getattr(im, "quantization", None)
    if not q or 0 not in q:
        return None
    std = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
                    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], float)
    s = float(np.array(list(q[0]), float)[:64].sum() * 100.0 / std.sum())
    return int(np.clip(round((200.0 - s) / 2.0 if s <= 100 else 5000.0 / s), 1, 100))


def encode_like(rgb, codec, quality):
    """A2: apply a paired source's last lossy encoding (JPEG at its estimated quality); lossless codecs leave the pixels unchanged."""
    from PIL import Image
    if str(codec).upper() != "JPEG" or not quality:
        return rgb
    b = io.BytesIO(); Image.fromarray(rgb).save(b, "JPEG", quality=int(quality))
    return np.asarray(Image.open(io.BytesIO(b.getvalue())).convert("RGB"))


class Writer:
    """PNG + manifest row; resumable; never overwrites."""

    def __init__(self, out):
        self.out = out; os.makedirs(out, exist_ok=True); self.mp = os.path.join(out, "manifest.jsonl")
        self.rows = {json.loads(l)["file"]: json.loads(l) for l in open(self.mp, encoding="utf-8")} if os.path.exists(self.mp) else {}

    def has(self, rel):
        return rel in self.rows

    def count(self, cell):
        return sum(r["cell"] == cell for r in self.rows.values())

    def put(self, rel, rgb, row, mask=None):
        if rel in self.rows:
            return self.rows[rel]
        p = os.path.join(self.out, rel); os.makedirs(os.path.dirname(p), exist_ok=True); b = png_bytes(rgb); open(p, "wb").write(b)
        row = {"file": rel, "sha256": _sha(b), **row}
        if mask is not None:
            mrel = rel[:-4] + "_mask.png"; open(os.path.join(self.out, mrel), "wb").write(png_bytes(np.dstack([mask] * 3)))
            row["mask_file"] = mrel; row["ai_or_edit_area"] = CE.ai_area(mask); row["stratum"] = CE.stratum_of(row["ai_or_edit_area"])
        with open(self.mp, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        self.rows[rel] = row; return row


# ----------------------------------------------------------------------------------------------------------- HF streaming
ACCESS = []      # every dataset stream opened in this process: (key, split, config) -> evidence for the data guard


def stream(key, split, config=None, columns=None):
    from datasets import load_dataset
    ACCESS.append({"dataset": key, "split": split, "config": config, "time": time.strftime("%H:%M:%S")})
    repo, rev, _ = DATASETS[key]
    kw = dict(split=split, streaming=True, revision=rev, token=os.environ.get("HF_TOKEN"))
    if columns:
        kw["columns"] = columns
    return load_dataset(repo, config, **kw) if config else load_dataset(repo, **kw)


def _pil(x):
    from PIL import Image
    if isinstance(x, dict) and x.get("bytes"):
        return Image.open(io.BytesIO(x["bytes"]))
    if isinstance(x, (bytes, bytearray)):
        return Image.open(io.BytesIO(x))
    return x


def openfake_counts(split="test", config="core"):
    """Per-model counts and poster-like-prompt counts WITHOUT downloading images: only the label/model/prompt columns of the parquet
    files are read (pyarrow column projection over HfFileSystem)."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    repo, rev, _ = DATASETS["openfake"]; fs = HfFileSystem(token=os.environ.get("HF_TOKEN"))
    # exactly one config (the 2026-12-05 smoke test also counted the 'reddit' config: only its fake:reddit / real:reddit rows were affected)
    files = [f for f in fs.glob(f"datasets/{repo}@{rev}/{config}/*.parquet") if os.path.basename(f).startswith(f"{split}-")]
    counts, poster = {}, {}
    for f in files:
        with fs.open(f, "rb") as fh:
            t = pq.read_table(fh, columns=["label", "model", "prompt"]).to_pydict()
        for lab, m, pr in zip(t["label"], t["model"], t["prompt"]):
            k = f"{lab}:{m}"; counts[k] = counts.get(k, 0) + 1
            if lab == "fake" and pr and any(w in pr.lower() for w in POSTER_WORDS):
                poster[m] = poster.get(m, 0) + 1
    return {"split": split, "files": len(files), "files_sample": files[:6], "counts": dict(sorted(counts.items(), key=lambda kv: -kv[1])), "poster_like_prompts": poster}


# ----------------------------------------------------------------------------------------------------------- generators
def load_t2i(key, dry=False):
    if dry:
        return None
    import torch
    repo, rev, _ = GEN_MODELS[key]
    if key == "sdxl_base":
        from diffusers import StableDiffusionXLPipeline
        return StableDiffusionXLPipeline.from_pretrained(repo, revision=rev, torch_dtype=torch.float16, variant="fp16", add_watermarker=False).to("cuda")
    if key == "pixart_sigma":
        from diffusers import PixArtSigmaPipeline
        return PixArtSigmaPipeline.from_pretrained(repo, revision=rev, torch_dtype=torch.float16).to("cuda")
    if key == "kandinsky_t2i":
        from diffusers import KandinskyV22CombinedPipeline, KandinskyV22Pipeline, KandinskyV22PriorPipeline
        pr = KandinskyV22PriorPipeline.from_pretrained(GEN_MODELS["kandinsky_prior"][0], revision=GEN_MODELS["kandinsky_prior"][1], torch_dtype=torch.float16)
        de = KandinskyV22Pipeline.from_pretrained(repo, revision=rev, torch_dtype=torch.float16)
        return KandinskyV22CombinedPipeline(unet=de.unet, scheduler=de.scheduler, movq=de.movq, prior_prior=pr.prior, prior_image_encoder=pr.image_encoder,
                                            prior_text_encoder=pr.text_encoder, prior_tokenizer=pr.tokenizer, prior_scheduler=pr.scheduler,
                                            prior_image_processor=pr.image_processor).to("cuda")
    raise ValueError(key)


def t2i(pipe, key, prompt, seed, dry=False, size=1024):
    if dry:   # deterministic stand-in: smooth colour field + bands (CPU tests only; rows are flagged dry_run_fake)
        r = np.random.default_rng(seed); base = r.integers(0, 255, (8, 8, 3)).astype(np.uint8)
        from PIL import Image
        return np.asarray(Image.fromarray(base).resize((size, size), Image.BICUBIC))
    import torch
    g = torch.Generator("cuda").manual_seed(seed)
    kw = dict(prompt=prompt, height=size, width=size, generator=g)
    kw.update({"sdxl_base": dict(num_inference_steps=30, guidance_scale=7.0), "pixart_sigma": dict(num_inference_steps=20, guidance_scale=4.5),
               "kandinsky_t2i": dict(num_inference_steps=30, prior_num_inference_steps=25, guidance_scale=4.0)}[key])
    return np.asarray(pipe(**kw).images[0].convert("RGB"))


def free():
    """Release GPU memory AFTER the caller has dropped its references (`del pipe` or `pipe = None`). The previous unload(p) only
    deleted its own argument name, so the caller's reference kept the old pipeline resident while the next one loaded (smoke test
    2026-12-05: Kandinsky / inpainting peaks of about 15.7 GB included the previous model)."""
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache(); torch.cuda.synchronize()
    except Exception:  # noqa: BLE001
        pass


def unload(p):          # kept for compatibility; callers must still drop their own reference
    del p; free()


def gen_measure(load_fn, run_fn, n_warm=1):
    """Measure one generator in isolation. Returns ok/error, load time, cold (first) and warm (median of n_warm) seconds per image,
    absolute peak VRAM, peak above the pre-load baseline, the baseline itself and the memory left after unloading (a residual
    > 0.2 GB means something still holds the model). A failure never leaves the model resident."""
    import torch
    free(); base = torch.cuda.memory_allocated(); torch.cuda.reset_peak_memory_stats(); p = None
    try:
        t0 = time.time(); p = load_fn(); torch.cuda.synchronize(); tl = time.time() - t0
        t0 = time.time(); run_fn(p, 0); torch.cuda.synchronize(); cold = time.time() - t0
        warm = []
        for k in range(n_warm):
            t0 = time.time(); run_fn(p, k + 1); torch.cuda.synchronize(); warm.append(time.time() - t0)
        peak = torch.cuda.max_memory_allocated()
        o = {"ok": True, "load_s": round(tl, 1), "s_per_image_cold": round(cold, 2), "s_per_image_warm": round(float(np.median(warm)), 2),
             "peak_vram_gb": round(peak / 2**30, 2), "peak_above_baseline_gb": round((peak - base) / 2**30, 2), "baseline_gb": round(base / 2**30, 2)}
    except Exception as e:  # noqa: BLE001
        import traceback
        o = {"ok": False, "error": f"{type(e).__name__}: {e}"[:600], "trace": traceback.format_exc()[-1200:]}
    p = None; free(); o["residual_after_unload_gb"] = round((torch.cuda.memory_allocated() - base) / 2**30, 2)
    return o


def prompt_partition(part):
    return [c for c in _COMBOS if (int(_sha(f"aawf_v2|prompt_split|{c}".encode())[:8], 16) % 100 < 30) == (part == "test")]


def poster_prompt(i, salt, part="traindev"):
    """i-th prompt of a salt-specific permutation of the partition (unique for i < partition size)."""
    combos = prompt_partition(part)
    if i >= len(combos):
        raise ValueError(f"only {len(combos)} unique {part} prompts")
    order = np.random.default_rng(seed_of("prompt_perm", salt, part)).permutation(len(combos)); p, s, l = combos[order[i]]
    prod, st, lay = PRODUCTS[p], STYLES[s], LAYOUTS[l]
    return (f"a {st} advertising poster for a {prod}, {lay}, headline text, logo, product image, call to action, "
            f"professional graphic design"), {"product": prod, "style": st, "layout": lay, "prompt_id": f"{part}:{p}-{s}-{l}"}


# ----------------------------------------------------------------------------------------------------------- human graphics
def human_graphics(W, gate, cell, n, sources, split_rule, salt, log=print):
    """Stream human designs. sources: list of ('cgl', split) / ('magazine', category-predicate). Records native sizes."""
    from PIL import Image
    got = W.count(cell); sizes = []
    for key, which in sources:
        if got >= n:
            break
        quota = n // len(sources) + (1 if got < n % len(sources) else 0)
        taken = 0
        if key == "cgl":
            it = stream("cgl", which, config="ralf-style")
            idkey, imkey = "image_id", "original_poster"
        else:
            it = stream("magazine", "train"); idkey, imkey = "filename", "images"
        for row in it:
            if taken >= quota or got >= n:
                break
            if key == "magazine" and not which(row):
                continue
            if key == "magazine" and not split_rule(str(row[idkey])):
                continue
            if key == "cgl" and not split_rule(str(row[idkey])):
                continue
            try:                          # A2: empty image lists (Magazine) and undecodable rows are skipped, never fatal
                im = row[imkey]
                if isinstance(im, list):
                    if not im:
                        continue
                    im = im[0]
                im = _pil(im); w, h = im.size; fmt = (getattr(im, "format", None) or "UNKNOWN").upper()
                q = jpeg_quality_estimate(im) if fmt == "JPEG" else None; rgb = normalise(im)
            except (TooSmall, Exception):  # noqa: BLE001
                continue
            ok, why = gate.check(rgb=rgb, source_id=f"{key}:{row[idkey]}", source_dataset=key, register=True)
            if not ok:
                continue
            rel = f"{cell}/{key}_{row[idkey]}.png".replace(" ", "_")
            if W.has(rel):
                continue
            W.put(rel, rgb, {"cell": cell, "domain": "graphic", "group": f"{key}:{row[idkey]}", "source": key, "licence": DATASETS[key][2],
                              "native_size": [w, h], "orig_format": fmt, "jpeg_quality": q, "eff_size": [w, h], "eff_codec": fmt, "eff_quality": q,
                              "ai_involved": 0, "manipulation": 0, "generator": None})
            sizes.append([w, h]); taken += 1; got += 1
    log(f"[{cell}] {got}/{n}")
    return sizes


# ----------------------------------------------------------------------------------------------------------- AI graphics / M / Ng
def ai_graphics(W, gate, cell, plan, size_pool, salt, dry=False, log=print, part="traindev", offset0=0, pair_rows=None):
    """plan: list of (model_key, n). Each image: t2i at 1024 -> match_native_size(random human size) -> normalise.
    Prompts: consecutive slots of ONE permutation per (salt, part), so models of a cell (and cells given distinct offset0) never share
    a prompt. The group is the prompt id: the seal's one-image-per-group rule then also enforces one image per prompt."""
    off = offset0
    for key, n in plan:
        base, off = off, off + n
        todo = [i for i in range(n) if not W.has(f"{cell}/{key}_{i:04d}.png")]
        if not todo:
            continue
        pipe = load_t2i(key, dry); t0 = time.time()
        for i in todo:
            prompt, md = poster_prompt(base + i, salt, part); s = seed_of(cell, key, i)
            img = t2i(pipe, key, prompt, s, dry)
            if pair_rows:     # A2: native size AND codec/quality of a paired human design (processing-history matching)
                hp = pair_rows[seed_of("size", cell, key, i) % len(pair_rows)]; wh = hp["native_size"]
                rgb = normalise(encode_like(match_native_size(img, wh), hp.get("eff_codec"), hp.get("jpeg_quality")))
                pmd = {"paired_h": hp["file"], "eff_size": list(wh), "eff_codec": hp.get("eff_codec"), "eff_quality": hp.get("jpeg_quality")}
            else:
                wh = size_pool[seed_of("size", cell, key, i) % len(size_pool)]
                rgb = normalise(match_native_size(img, wh)); pmd = {}
            if gate is not None:
                ok, why = gate.check(rgb=rgb, source_id=f"prompt:{md['prompt_id']}", source_dataset="generated", register=True)
                if not ok:
                    log(f"[{cell}] {key} {i} rejected: {why}"); continue
            W.put(f"{cell}/{key}_{i:04d}.png", rgb, {"cell": cell, "domain": "graphic", "group": f"prompt:{md['prompt_id']}", "generator": key,
                  "model": GEN_MODELS[key][0], "revision": GEN_MODELS[key][1], "model_licence": GEN_MODELS[key][2], "prompt": prompt, **md,
                  "seed": s, "native_size_matched": wh, "ai_involved": 1, "manipulation": 0, "dry_run_fake": bool(dry), **pmd})
        log(f"[{cell}] {key}: {len(todo)} in {round(time.time() - t0)} s")
        del pipe; free()                     # drop the reference BEFORE the next model of the plan is loaded


def mixed_inpaint(W, cell, human_rows, src_dir, n, strata_plan, editor="sdxl", dry=False, log=print):
    """M (inpaint type): generative inpainting of a blob region inside a HUMAN design (V1 editor pipeline, pinned), spliced back.
    human_rows: manifest rows of H images stored under src_dir. The mask marks the AI-generated pixels."""
    from PIL import Image
    G = v1(); todo = []
    for i, hr in enumerate(human_rows[:n]):
        st = strata_plan[i % len(strata_plan)]; rel = f"{cell}/inpaint_{editor}_{i:04d}.png"
        if not W.has(rel):
            todo.append((i, hr, st, rel))
    if not todo:
        return
    pipe = G._pipe(editor, dry); t0 = time.time(); n_black = 0
    for i, hr, st, rel in todo:
        rgb = np.asarray(Image.open(os.path.join(src_dir, hr["file"])).convert("RGB"))
        rng = CE.rng_of("m", cell, i, editor)
        area = CE.STRATA[st] if st in CE.STRATA else (0.05, 0.35)
        mask = CE.blob_mask(rgb.shape, area, rng)
        gen = G._gen_inpaint(editor, pipe, rgb, mask, "a graphic design element, icon, product illustration", seed_of(cell, i, editor), dry)
        if gen.max() < 8:
            n_black += 1; continue
        W.put(rel, G.composite(gen, rgb, mask), {"cell": cell, "domain": "graphic", "group": hr["group"], "generator": f"{editor}-inpaint",
              "edit": "ai_inpaint_in_human", "source_file": hr["file"], "ai_involved": 1, "manipulation": 0, "dry_run_fake": bool(dry)}, mask=mask)
    del pipe; free()
    log(f"[{cell}] inpaint {len(todo)} in {round(time.time() - t0)} s; black discarded {n_black}")


def mixed_overlay(W, cell, ai_rows, human_rows, src_dir, n, log=print):
    """M (overlay type): human text/logo area pasted onto an AI poster (CPU)."""
    from PIL import Image
    for i in range(n):
        rel = f"{cell}/overlay_{i:04d}.png"
        if W.has(rel):
            continue
        a, h = ai_rows[i % len(ai_rows)], human_rows[(i * 7 + 3) % len(human_rows)]
        ai = np.asarray(Image.open(os.path.join(src_dir, a["file"])).convert("RGB")); hu = np.asarray(Image.open(os.path.join(src_dir, h["file"])).convert("RGB"))
        out, mask, md = CE.human_overlay_on_ai(ai, hu, seed_of(cell, i))
        W.put(rel, out, {"cell": cell, "domain": "graphic", "group": a["group"], "generator": a.get("generator"), "edit": "human_overlay_on_ai",
                         "ai_source": a["file"], "human_source": h["file"], "roots": [a["group"], h["group"]], "ai_involved": 1, "manipulation": 0, **md}, mask=mask)
    log(f"[{cell}] overlay {n}")


def graphic_ng(W, cell, human_rows, src_dir, n, log=print):
    """Ng: one conventional edit per human design (one image per source)."""
    from PIL import Image
    for i, h in enumerate(human_rows[:n]):
        rel = f"{cell}/ng_{i:04d}.png"
        if W.has(rel):
            continue
        rgb = np.asarray(Image.open(os.path.join(src_dir, h["file"])).convert("RGB"))
        donor = np.asarray(Image.open(os.path.join(src_dir, human_rows[(i + 1) % len(human_rows)]["file"])).convert("RGB"))
        out, mask, md = CE.graphic_conventional_edit(rgb, seed_of(cell, i), donor=donor)
        W.put(rel, out, {"cell": cell, "domain": "graphic", "group": h["group"], "source_file": h["file"], "ai_involved": 0, "manipulation": 1,
                         "generator": None, **md}, mask=mask)
    log(f"[{cell}] Ng {n}")


SELECT_SALT = "aawf_v2|sealed_select|2026-12-06"      # frozen with the protocol; changing it changes which rows are selected


def _prompt_hash(prompt, row_id):
    return _sha((prompt or f"row:{row_id}").strip().lower().encode())[:16]


def select_rank(cell, row_id):
    """Deterministic selection order of an OpenFake candidate within a cell (PROTOCOL §6.6): sha256 of salt|cell|row_id. It depends
    only on identifiers, never on image content or any detector output."""
    return _sha(f"{SELECT_SALT}|{cell}|{row_id}".encode())


def openfake_index(split="test", config="core", log=print):
    """Metadata index of an OpenFake split: one entry per row with (file, row group, position) and label/model/prompt/row_id.
    Only these columns are read (parquet column projection); no image bytes are downloaded."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    repo, rev, _ = DATASETS["openfake"]; fs = HfFileSystem(token=os.environ.get("HF_TOKEN"))
    files = sorted(fs.glob(f"datasets/{repo}@{rev}/{config}/{split}-*.parquet"))
    if not files:
        raise RuntimeError(f"no OpenFake {config}/{split} parquet files at the pinned revision")
    ACCESS.append({"dataset": "openfake", "split": split, "config": config, "columns": "label,model,prompt,row_id", "time": time.strftime("%H:%M:%S")})
    idx = []
    for f in files:
        with fs.open(f, "rb") as fh:
            pf = pq.ParquetFile(fh)
            for g in range(pf.num_row_groups):
                t = pf.read_row_group(g, columns=["label", "model", "prompt", "row_id"]).to_pydict()
                for j, (lab, m, pr, rid) in enumerate(zip(t["label"], t["model"], t["prompt"], t["row_id"])):
                    idx.append({"file": f, "rg": g, "pos": j, "label": lab, "model": m, "prompt": pr, "row_id": rid})
        log(f"[openfake_index] {os.path.basename(f)}: {len(idx)} rows so far")
    return idx


def openfake_fetch(cands):
    """Image bytes of the given index entries: reads only the row groups that hold them. Returns {row_id: (image, image_sha256)}."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem(token=os.environ.get("HF_TOKEN")); out = {}; by = {}
    for c in cands:
        by.setdefault((c["file"], c["rg"]), []).append(c)
    for (f, g), cs in sorted(by.items()):
        with fs.open(f, "rb") as fh:
            t = pq.ParquetFile(fh).read_row_group(g, columns=["image", "row_id", "image_sha256"]).to_pydict()
        for c in cs:
            j = c["pos"]
            if t["row_id"][j] != c["row_id"]:
                raise RuntimeError(f"row position mismatch in {f} rg {g}: {t['row_id'][j]} != {c['row_id']}")
            out[c["row_id"]] = (t["image"][j], t["image_sha256"][j])
    return out


def openfake_cells(W, gate, plan, split="test", log=print, index=None, fetch=None):
    """Deterministic, auditable fill of OpenFake cells (PROTOCOL §6.6).
    plan: {cell: (models, n, domain, ai_involved)}; cells are filled one after another in the plan's order (the design order).
    Per cell: eligible candidates (model in `models`, label fake for AI cells / real for A_ext, strict prompt_domain == domain for AI
    cells) are sorted by select_rank(cell, row_id) and taken in that order. A candidate is REPLACED by the next-ranked one only for
    these pre-registered reasons, each written to selection_log.jsonl: prompt_used_by_earlier_cell, training_prompt, decode_error,
    too_small, and the gate's reasons (duplicate id / sha256 / pHash vs training/dev, other test cells, EXT-001, protected sets).
    No model is loaded and no detector output exists at this stage (data_guard), so no replacement can depend on detector performance.
    A cell that runs out of candidates is NOT shrunk: the shortfall is logged and the seal check fails."""
    index = index if index is not None else openfake_index(split, log=log)
    fetch = fetch or openfake_fetch
    lp = os.path.join(W.out, "selection_log.jsonl"); logf = open(lp, "a", encoding="utf-8")
    used_prompts = {r.get("prompt_hash") for r in W.rows.values() if r.get("prompt_hash")}
    short = {}
    for cell, (models, n, dom, ai) in plan.items():
        have = {r.get("row_id") for r in W.rows.values() if r.get("cell") == cell}
        need = n - len(have)
        cands = [c for c in index if c["model"] in models and c["label"] == ("fake" if ai else "real")
                 and (not ai or prompt_domain(c["prompt"]) == dom)]
        cands.sort(key=lambda c: select_rank(cell, c["row_id"]))
        log(f"[openfake] {cell}: {len(cands)} eligible candidates, need {need}")
        pos = 0
        while need > 0 and pos < len(cands):
            batch = cands[pos:pos + max(2 * need, 16)]; pos += len(batch); todo = []
            for rank0, c in enumerate(batch, pos - len(batch)):
                if c["row_id"] in have:
                    continue
                ph = _prompt_hash(c["prompt"], c["row_id"]); why = None
                if ph in used_prompts:
                    why = "prompt_used_by_earlier_cell"
                elif f"ofprompt:{ph}" in gate.ids:
                    why = "training_prompt"
                if why:
                    logf.write(json.dumps({"cell": cell, "rank": rank0, "row_id": c["row_id"], "decision": "replaced", "reason": why}) + "\n")
                else:
                    todo.append((rank0, c, ph))
            imgs = fetch([c for _, c, _ in todo]) if todo else {}
            for rank0, c, ph in todo:
                if need <= 0:
                    break
                if ph in used_prompts:                       # two candidates of this batch share a prompt: the better-ranked one won
                    logf.write(json.dumps({"cell": cell, "rank": rank0, "row_id": c["row_id"], "decision": "replaced", "reason": "prompt_used_by_earlier_cell"}) + "\n")
                    continue
                try:
                    im = _pil(imgs[c["row_id"]][0]); w0, h0 = im.size; rgb = normalise(im)
                except TooSmall:
                    logf.write(json.dumps({"cell": cell, "rank": rank0, "row_id": c["row_id"], "decision": "replaced", "reason": "too_small"}) + "\n"); continue
                except Exception:  # noqa: BLE001
                    logf.write(json.dumps({"cell": cell, "rank": rank0, "row_id": c["row_id"], "decision": "replaced", "reason": "decode_error"}) + "\n"); continue
                ok, why = gate.check(rgb=rgb, source_id=f"openfake:{c['row_id']}", source_dataset="openfake", register=True)
                if not ok:
                    logf.write(json.dumps({"cell": cell, "rank": rank0, "row_id": c["row_id"], "decision": "replaced", "reason": f"gate:{why}"}) + "\n"); continue
                used_prompts.add(ph); have.add(c["row_id"])
                W.put(f"{cell}/{c['row_id']}.png", rgb, {"cell": cell, "domain": dom, "group": f"ofprompt:{ph}", "row_id": c["row_id"], "prompt_hash": ph,
                                                         "generator": c["model"], "source": "openfake", "split": split, "select_rank": rank0,
                                                         "licence": DATASETS["openfake"][2], "prompt": c["prompt"], "native_size": [w0, h0],
                                                         "ai_involved": int(ai), "manipulation": 0, "openfake_image_sha256": imgs[c["row_id"]][1]})
                logf.write(json.dumps({"cell": cell, "rank": rank0, "row_id": c["row_id"], "decision": "accepted"}) + "\n")
                need -= 1
        if need > 0:
            short[cell] = need
            logf.write(json.dumps({"cell": cell, "decision": "SHORTFALL", "missing": need, "candidates": len(cands)}) + "\n")
            log(f"[openfake] SHORTFALL {cell}: {need} missing after all {len(cands)} candidates; the cell is NOT shrunk and the seal will fail")
    logf.close()
    log(f"[openfake] shortfall {short or 'none'}")
    return short


# ----------------------------------------------------------------------------------------------------------- OI test photos
def oi_test_sources(out, cache, n, strata=("small", "medium", "large"), salt="v2test", gate=None, log=print):
    """Open Images TEST-split sources with one segmentation mask per photo in an assigned area stratum (round robin), canvas 512.
    Writes sources.jsonl in V1 format (so V1 stage_AN / stage_P / stage_F / stage_V can run on it unchanged) + 'stratum'."""
    import csv
    import zipfile
    from PIL import Image
    G = v1(); os.makedirs(os.path.join(out, "sources"), exist_ok=True); sp = os.path.join(out, "sources.jsonl")
    prev = [json.loads(l) for l in open(sp, encoding="utf-8")] if os.path.exists(sp) else []
    if len(prev) >= n:
        return prev
    rows = list(csv.DictReader(open(G.fetch(OI_TEST["images"], os.path.join(cache, "oi_test_images.csv")), encoding="utf-8")))
    info = {r["ImageID"]: r for r in rows if r["License"].strip() == G.CC_BY_20}
    seg = list(csv.DictReader(open(G.fetch(OI_TEST["seg"], os.path.join(cache, "oi_test_seg.csv")), encoding="utf-8")))
    by = {}
    for r in seg:
        if r["ImageID"] in info:
            by.setdefault(r["ImageID"], []).append(r)
    names = {r["LabelName"]: r["DisplayName"] for r in csv.DictReader(open(G.fetch(G.OI_CLASSES, os.path.join(cache, "oi_classes.csv")), encoding="utf-8"))}
    coco = G.coco_flickr_ids(cache); cands = sorted(by, key=lambda i: _sha(f"aawf_v2|oi|{salt}|{i}".encode()))
    have = {s["image_id"] for s in prev}; hashes = [np.array([c == "1" for c in s["phash"]]) for s in prev]; zips = {}; chosen = list(prev)
    stats = {"rejected": {}}; rej = lambda k: stats["rejected"].__setitem__(k, stats["rejected"].get(k, 0) + 1)
    for iid in cands:
        if len(chosen) >= n:
            break
        if iid in have:
            continue
        r = info[iid]
        if G.flickr_id(r["OriginalURL"]) in coco:
            rej("coco"); continue
        try:
            with Image.open(G.fetch(OI_TEST["img"].format(id=iid), os.path.join(cache, "img_test", f"{iid}.jpg"))) as im:
                rgb = np.asarray(im.convert("RGB"))
        except Exception:  # noqa: BLE001
            rej("download"); continue
        if min(rgb.shape[:2]) < G.SIDE:
            rej("small"); continue
        canvas, crop = G.canvas_of(rgb); ph = G.phash(canvas)
        if any(np.sum(ph != q) < G.PHASH_MIN_DIST for q in hashes):
            rej("near_dup"); continue
        if gate is not None:
            ok, why = gate.check(rgb=canvas, source_id=f"openimages:{iid}", source_dataset="openimages_test", register=True)
            if not ok:
                rej(why); continue
        st = strata[len(chosen) % len(strata)]; lo_, hi_ = CE.STRATA[st]; c = iid[0]
        if c not in zips:
            zips[c] = zipfile.ZipFile(G.fetch(OI_TEST["maskzip"].format(c=c), os.path.join(cache, "masks_test", f"test-masks-{c}.zip")))
        best = None
        for a in by[iid]:
            try:
                with Image.open(io.BytesIO(zips[c].read(a["MaskPath"]))) as mi:
                    mf = np.asarray(mi.convert("L").resize((rgb.shape[1], rgb.shape[0]), Image.NEAREST))
            except KeyError:
                continue
            mc = G.mask_canvas(mf, crop); fr = float((mc > 0).mean())
            if lo_ <= fr < hi_ and (best is None or abs(fr - (lo_ + hi_) / 2) < abs(best[1] - (lo_ + hi_) / 2)):
                best = (a, fr, mc)
        if best is None:
            rej(f"no_mask_{st}"); continue
        a, fr, mc = best; group = f"oit_{iid}"
        Image.fromarray(canvas).save(os.path.join(out, "sources", f"{group}_canvas.png")); Image.fromarray(mc).save(os.path.join(out, "sources", f"{group}_mask.png"))
        s = {"group": group, "image_id": iid, "split": "test_v2", "licence": r["License"], "author": r["Author"], "original_url": r["OriginalURL"],
             "landing_url": r.get("OriginalLandingURL"), "title": r.get("Title"), "mask_label": names.get(a["LabelName"], a["LabelName"]),
             "mask_area": round(fr, 4), "stratum": st, "image_labels": sorted({names.get(x["LabelName"], x["LabelName"]) for x in by[iid]}), "crop": list(crop), "orig_size": list(rgb.shape[:2]), "phash": "".join("1" if b else "0" for b in ph)}
        chosen.append(s); hashes.append(ph)
        with open(sp, "a", encoding="utf-8") as f:
            f.write(json.dumps(s) + "\n")
    json.dump({**stats, "selected": len(chosen), "requested": n}, open(os.path.join(out, f"selection_stats_n{len(chosen)}.json"), "w"), indent=1)
    log(f"[oi_test] {len(chosen)}/{n} {stats}")
    return chosen


# ----------------------------------------------------------------------------------------------------------- smoke test
def smoke(out, n_feat=32, dry_gen=False, log=print):
    """Measured resources before any full-scale run. Each part is independent; failures are recorded, not hidden."""
    import platform
    import traceback
    import torch
    os.makedirs(out, exist_ok=True); R = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "python": platform.python_version()}
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    R["device"] = dev; R["gpu"] = torch.cuda.get_device_name(0) if dev == "cuda" else None
    R["gpu_total_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1) if dev == "cuda" else None
    import importlib.metadata as md
    R["versions"] = {p: md.version(p) for p in ("torch", "transformers", "diffusers", "datasets", "huggingface_hub", "numpy", "pillow") if _has(p)}

    def part(name, fn):
        t0 = time.time()
        try:
            res = fn()
            failed = sorted(k for k, v in res.items() if isinstance(v, dict) and (v.get("ok") is False or "error" in v))
            R[name] = {"ok": not failed, "failed_components": failed, **res, "wall_s": round(time.time() - t0, 1)}
        except Exception as e:  # noqa: BLE001
            R[name] = {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:], "wall_s": round(time.time() - t0, 1)}
        log(f"[smoke] {name}: {json.dumps(R[name])[:400]}")
        json.dump(R, open(os.path.join(out, "smoke_report.json"), "w"), indent=1)

    imgs = []; opened = {"cf_small": [], "cgl": [], "magazine": []}

    def p_cf():
        rows = []; t0 = time.time()
        for row in stream("cf_small", "train"):
            opened["cf_small"].append(str(row.get("image_name")))
            rows.append({k: row.get(k) for k in ("model_name", "label", "format", "resolution", "real_source", "architecture")})
            im = _pil(row["image_data"])
            try:
                imgs.append(normalise(im))
            except Exception:  # noqa: BLE001
                pass
            if len(rows) >= max(20, n_feat):
                break
        return {"rows": len(rows), "s_per_row": round((time.time() - t0) / len(rows), 3), "sample": rows[:8],
                "models_seen": sorted({r["model_name"] for r in rows if r["model_name"]})}
    part("stream_cf_small", p_cf)
    # OpenFake test split: COUNTS ONLY (label / model / prompt-keyword columns; no image column is read, nothing is stored per row).
    # Needed to fix the unseen-generator cell list before the freeze; no test image is opened.
    part("openfake_test_counts", lambda: openfake_counts("test"))

    def p_graphics():
        o = {}
        # DEVELOPMENT partitions only: CGL train split, and Magazine ids in the 'traindev' hash partition. The CGL test split and the
        # Magazine 'test' partition are the future sealed H source and are never opened here.
        dev = _split_rule("traindev")
        for key, cfg, split, col, idk in (("cgl", "ralf-style", "train", "original_poster", "image_id"), ("magazine", None, "train", "images", "filename")):
            sizes, types = [], []
            for row in stream(key, split, config=cfg):
                if not dev(str(row[idk])):
                    continue
                opened[key].append(str(row[idk])); v = row[col]; types.append(type(v).__name__); v = v[0] if isinstance(v, list) else v; im = _pil(v); sizes.append(list(im.size))
                if len(sizes) >= 5:
                    break
            o[key] = {"sizes": sizes, "types": types, "keys": list(row.keys())}
        return o
    part("stream_graphics", p_graphics)
    while len(imgs) < n_feat:
        imgs.append(np.random.default_rng(len(imgs)).integers(0, 255, (512, 512, 3), dtype=np.uint8))

    def p_features():
        from features.extract import extract_batch
        _, timing = extract_batch(imgs[:n_feat], names=("clip_b32", "clip_l14", "dino_s", "dino_b"), modes=("single", "multicrop"), device=dev, log=log)
        return {"n_images": n_feat, "timing": timing}
    part("features", p_features)

    def p_hires():
        from features.extract import load
        from local_det.hires_grid import measure
        o = {}
        for name in ("dino_s", "dino_b"):
            m, _ = load(name, dev)
            for res in (518, 672, 896, 1120):
                o[f"{name}@{res}"] = measure(m, imgs[0], res, dev)
            unload(m)
        m, _ = load("dino_s", dev); import torch as T  # V1 crop mode reference: 225 crops of 64 px, resized to 224
        from PIL import Image
        crops = [np.asarray(Image.fromarray(imgs[0][y:y + 64, x:x + 64]).resize((224, 224), Image.BICUBIC)) for y in range(0, 449, 32) for x in range(0, 449, 32)]
        from features.extract import embed
        if dev == "cuda":
            T.cuda.reset_peak_memory_stats(); T.cuda.synchronize()
        t0 = time.time()
        for i in range(0, 225, 64):
            embed(m, "dino", crops[i:i + 64], dev)
        if dev == "cuda":
            T.cuda.synchronize()
        o["v1_crop_mode_dino_s_225crops"] = {"seconds_per_image": round(time.time() - t0, 3),
                                             "peak_vram_gb": round(T.cuda.max_memory_allocated() / 2**30, 3) if dev == "cuda" else None}
        unload(m); return o
    part("local_hires_grid", p_hires)

    def p_gen():
        if dev != "cuda" and not dry_gen:
            return {"skipped": "no GPU"}
        o = {}; G = v1(); canvas = imgs[0]; prompt = poster_prompt(0, "smoke", "traindev")[0]
        for key in ("sdxl_base", "pixart_sigma", "kandinsky_t2i"):
            o[key] = gen_measure(lambda k=key: load_t2i(k, dry_gen), lambda p, i, k=key: t2i(p, k, prompt, 1 + i, dry_gen))
            log(f"[smoke] {key}: {o[key]}")
        for ed in ("sdxl", "kandinsky"):
            mask = CE.rect_mask(canvas.shape, (0.05, 0.15), CE.rng_of("smoke", ed))
            o[f"{ed}_inpaint"] = gen_measure(lambda e=ed: G._pipe(e, dry_gen),
                                             lambda p, i, e=ed: G._gen_inpaint(e, p, canvas, mask, "an object", 1 + i, dry_gen))
            log(f"[smoke] {ed}_inpaint: {o[f'{ed}_inpaint']}")
        return o
    part("generation", p_gen)

    def p_oi():
        import urllib.request
        o = {}
        for k in ("images", "seg"):
            req = urllib.request.Request(OI_TEST[k], method="HEAD")
            with urllib.request.urlopen(req, timeout=30) as r:
                o[k] = {"status": r.status, "bytes": r.headers.get("Content-Length")}
        return o
    part("open_images_test_split", p_oi)
    R["data_guard"] = data_guard(ACCESS, opened)
    sections = [k for k, v in R.items() if isinstance(v, dict) and "ok" in v]
    R["summary"] = {"all_ok": all(R[k]["ok"] for k in sections), "failed_sections": [k for k in sections if not R[k]["ok"]],
                    "failed_components": {k: R[k].get("failed_components") for k in sections if R[k].get("failed_components")}}
    R["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(R, open(os.path.join(out, "smoke_report.json"), "w"), indent=1)
    return R


def data_guard(access, opened):
    """Evidence, not a declaration: which streams were opened, which ids were read, and a re-check of every id against the rule
    that keeps it out of the sealed test (CGL: only the train split; Magazine: only the 'traindev' hash partition; Community
    Forensics: train split, never a sealed-test source; OpenFake / Open Images test: metadata only, no image stream may appear)."""
    dev = _split_rule("traindev"); bad = []
    for a in access:
        if a["dataset"] == "cgl" and a["split"] != "train":
            bad.append(f"cgl stream opened on split {a['split']}")
        if a["dataset"] == "openfake":
            bad.append("openfake image stream opened (only metadata counts are allowed in the smoke test)")
    bad += [f"magazine id {i} is in the test partition" for i in opened.get("magazine", []) if not dev(i)]
    bad += [f"cgl id {i} is in the test partition" for i in opened.get("cgl", []) if not dev(i)]
    return {"verified": not bad, "violations": bad, "streams_opened": access,
            "ids_opened": {k: {"n": len(v), "ids": v[:50]} for k, v in opened.items()},
            "metadata_only": ["OpenFake test split: label/model/prompt columns via parquet column projection (no image column)",
                              "Open Images test CSVs: HTTP HEAD only"], "generated_images_saved": False}


def retest_pixart(out, log=print):
    """Targeted PixArt-Sigma retest (2026-12-06) after pinning sentencepiece==0.2.1. Diagnosis of the smoke failure:
    sentencepiece 0.2.3 (2026-11-05) ships sentencepiece_model_pb2.py generated with protobuf 7.36.1 and validates the runtime
    (>= 7.36.1); Colab's protobuf runtime is 6.33.6, so transformers could not convert the T5 spiece.model and fell back to a text
    parser ('Error parsing line'). sentencepiece 0.2.1 has no runtime check, so protobuf stays untouched (no other model uses
    sentencepiece). Checks: versions, the pb2 import, the T5 tokenizer, a 2-image PixArt measurement, and a regression check that
    the components that passed (CLIP/DINOv2 extractors, SDXL and Kandinsky tokenizers) still load and run."""
    import importlib.metadata as md
    import torch
    os.makedirs(out, exist_ok=True); R = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "gpu": torch.cuda.get_device_name(0)}
    R["versions"] = {p: md.version(p) for p in ("sentencepiece", "protobuf", "transformers", "tokenizers", "diffusers", "torch") if _has(p)}

    def step(name, fn):
        t0 = time.time()
        try:
            R[name] = {"ok": True, **(fn() or {}), "wall_s": round(time.time() - t0, 1)}
        except Exception as e:  # noqa: BLE001
            import traceback
            R[name] = {"ok": False, "error": f"{type(e).__name__}: {e}"[:600], "trace": traceback.format_exc()[-1200:]}
        log(f"[pixart-retest] {name}: {json.dumps({k: v for k, v in R[name].items() if k != 'trace'})[:300]}")
        json.dump(R, open(os.path.join(out, "pixart_retest_report.json"), "w"), indent=1)

    def pb2():
        from sentencepiece import sentencepiece_model_pb2  # noqa: F401
        return {"sentencepiece_pb2_import": "ok"}
    step("sentencepiece_pb2", pb2)

    def tok():
        from transformers import AutoTokenizer
        t = AutoTokenizer.from_pretrained(GEN_MODELS["pixart_sigma"][0], subfolder="tokenizer", revision=GEN_MODELS["pixart_sigma"][1])
        ids = t("a flat vector advertising poster for a bakery").input_ids
        assert ids[-1] == t.eos_token_id and len(ids) > 5 and t.vocab_size >= 32000
        return {"class": type(t).__name__, "n_tokens": len(ids), "vocab_size": t.vocab_size}
    step("t5_tokenizer", tok)
    prompt = poster_prompt(0, "smoke", "traindev")[0]
    step("pixart_generation", lambda: gen_measure(lambda: load_t2i("pixart_sigma"), lambda p, i: t2i(p, "pixart_sigma", prompt, 1 + i), n_warm=1))

    def regression():
        from transformers import CLIPTokenizer
        from features.extract import extract_batch
        o = {}
        for key, sub in (("stabilityai/stable-diffusion-xl-base-1.0", "tokenizer"), ("stabilityai/stable-diffusion-xl-base-1.0", "tokenizer_2"),
                         ("kandinsky-community/kandinsky-2-2-prior", "tokenizer")):
            rev = GEN_MODELS["sdxl_base"][1] if "xl" in key else GEN_MODELS["kandinsky_prior"][1]
            CLIPTokenizer.from_pretrained(key, subfolder=sub, revision=rev)("test"); o[f"{key.split('/')[1]}/{sub}"] = "ok"
        ims = [np.random.default_rng(i).integers(0, 255, (512, 512, 3), dtype=np.uint8) for i in range(8)]
        _, t = extract_batch(ims, names=("clip_b32", "clip_l14", "dino_s", "dino_b"), modes=("single",), device="cuda", batch=8, log=lambda *a: None, reps=1)
        o["extractors"] = "ok"; return o
    step("regression_previously_passing", regression)
    gen = R["pixart_generation"]
    R["summary"] = {"all_ok": all(R[k].get("ok") for k in ("sentencepiece_pb2", "t5_tokenizer", "pixart_generation", "regression_previously_passing")),
                    "pixart_ok": bool(gen.get("ok"))}
    R["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(R, open(os.path.join(out, "pixart_retest_report.json"), "w"), indent=1)
    return R


def _has(p):
    import importlib.metadata as md
    try:
        md.version(p); return True
    except md.PackageNotFoundError:
        return False


# ----------------------------------------------------------------------------------------------------------- orchestration
def _split_rule(part, test_pct=30):
    """Deterministic partition of human-design ids: 'test' gets test_pct %, 'traindev' the rest (no id can be in both)."""
    def f(i):
        v = int(_sha(f"aawf_v2|hsplit|{i}".encode())[:8], 16) % 100
        return (v < test_pct) if part == "test" else (v >= test_pct)
    return f


def build_sealed_test(out, cache, openfake_models=None, commercial_graphic_models=None, dry=False, log=print, traindev_dir=None):
    """Build every cell of config/v2_test_design.json into out/sealed (manifest.jsonl + images). Run BEFORE any model selection.
    openfake_models: {'F_unseen_gpt-image-1.5': ['gpt-image-1.5'], ...} (names as reported by smoke_report.json);
    commercial_graphic_models: unused (the pooled commercial cell was withdrawn; graphic unseen cells are OPENFAKE_GRAPHIC_MODELS).
    Unseen-cell selection is deterministic (PROTOCOL §6.6): see openfake_cells / select_rank; selection_log.jsonl records every decision."""
    from eval.check_candidate import Gate, ext001_rgb
    import shutil
    from PIL import Image
    design = {c["cell"]: c for c in json.load(open(os.path.join(PKG_ROOT, "config", "v2_test_design.json")))["cells"]}
    gate = Gate(os.path.join(PKG_ROOT, "config", "test_exclusions.json"), extra_rgb=ext001_rgb())
    G = v1(); work = os.path.join(out, "work"); sealed = os.path.join(out, "sealed"); os.makedirs(work, exist_ok=True)
    # train/test disjointness by id, sha256 and pHash: the training/dev data (built first, step P2) are registered in the gate
    if traindev_dir:
        gate.add_manifest(traindev_dir, log)
    elif not dry:
        raise ValueError("traindev_dir is required: the sealed test must be checked against the training/dev data (PROTOCOL §3.4)")
    for folder in (sealed, os.path.join(work, "graphic")):          # resume: earlier accepted test images keep de-duplicating
        gate.add_manifest(folder, log)
    W = Writer(sealed)
    # ---- photo cells from Open Images TEST split, via the unchanged V1 stages
    ph = os.path.join(work, "photo"); n_src = design["A"]["n"]
    oi_test_sources(ph, cache, n_src, gate=gate, log=log)
    G.stage_AN(ph, log=log); G.stage_P(ph, editors=("sdxl", "kandinsky"), dry=dry, log=log); G.stage_F(ph, dry=dry, log=log); G.stage_V(ph, dry=dry, log=log)
    src = {json.loads(l)["group"]: json.loads(l) for l in open(os.path.join(ph, "sources.jsonl"), encoding="utf-8")}
    v1rows = [json.loads(l) for l in open(os.path.join(ph, "manifest.jsonl"), encoding="utf-8")]
    order = {g: i for i, g in enumerate(src)}
    pick = {"A": lambda r: r["class"] == "A", "N": lambda r: r["class"] == "N", "F_seen_sdxl": lambda r: r["class"] == "F",
            "P_seen_sdxl_spliced": lambda r: r.get("editor") == "sdxl" and r["edit_kind"] == "ai_spliced",
            "P_unseen_kandinsky_spliced": lambda r: r.get("editor") == "kandinsky" and r["edit_kind"] == "ai_spliced",
            "V": lambda r: r["class"] == "V" and (("vae_mse" in r["file"]) == (order[r["group"]] % 2 == 0))}
    gen_of = {"A": None, "N": None, "F_seen_sdxl": "sdxl_base", "P_seen_sdxl_spliced": "sdxl-inpaint", "P_unseen_kandinsky_spliced": "kandinsky-inpaint", "V": "vae"}
    for cell, f in pick.items():
        for r in [r for r in v1rows if f(r)][:design[cell]["n"]]:
            rel = f"{cell}/{os.path.basename(os.path.dirname(r['file']))}.png"
            if W.has(rel):
                continue
            rgb = np.asarray(Image.open(os.path.join(ph, r["file"])).convert("RGB"))
            mask = np.asarray(Image.open(os.path.join(ph, r["mask_file"])).convert("L")) if r.get("mask_file") and cell != "A" and cell != "F_seen_sdxl" and cell != "V" else None
            W.put(rel, rgb, {"cell": cell, "domain": "photo", "group": r["group"], "generator": gen_of[cell], "editor": r.get("editor"),
                             "method": r.get("method"), "source": "openimages_test", "licence": src[r["group"]]["licence"],
                             "ai_involved": int(cell not in ("A", "N", "V")), "manipulation": int(cell == "N"),
                             "stratum_design": src[r["group"]].get("stratum"), "v1_pipeline_row": r["file"], "dry_run_fake": bool(r.get("dry_run_fake"))}, mask=mask)
    # ---- OpenFake photo cells (unseen commercial generators + external reals)
    of = openfake_models or OPENFAKE_PHOTO_MODELS
    plan = {c: (m, design[c]["n"], "photo", True) for c, m in of.items()}
    plan["A_ext"] = (["docci", "imagenet"], design["A_ext"]["n"], "photo", False)
    of_index = None
    if not dry:
        ip = os.path.join(work, "openfake_test_index.json")          # metadata only; cached so a resumed build ranks the same rows
        if os.path.exists(ip):
            of_index = json.load(open(ip, encoding="utf-8"))
        else:
            of_index = openfake_index("test", log=log); json.dump(of_index, open(ip, "w", encoding="utf-8"))
        openfake_cells(W, gate, plan, "test", log=log, index=of_index)
    # ---- graphic cells
    gw = Writer(os.path.join(work, "graphic"))
    # A2: CGL only, as in training (Magazine pages have their text regions blanked and some rows have no image)
    sizes = human_graphics(gw, gate, "H", design["H"]["n"], [("cgl", "test")], _split_rule("test"), "v2test", log=log) if not dry else []
    H = [r for r in gw.rows.values() if r["cell"] == "H"]
    size_pool = [r["native_size"] for r in H] or [[512, 768]]
    Hs = sorted(H, key=lambda r: r["file"]) or None      # A2: same history-matched pipeline as training G
    ai_graphics(gw, gate, "G_seen", [("sdxl_base", 60), ("pixart_sigma", 60)], size_pool, "v2test", dry, log, part="test", offset0=0, pair_rows=Hs)
    ai_graphics(gw, gate, "G_unseen_kandinsky", [("kandinsky_t2i", design["G_unseen_kandinsky"]["n"])], size_pool, "v2test", dry, log,
                part="test", offset0=120, pair_rows=Hs)
    if H:
        mixed_inpaint(gw, "M", H, gw.out, 80, ["small", "medium", "large", "small"], "sdxl", dry, log)
        mixed_overlay(gw, "M", [r for r in gw.rows.values() if r["cell"] == "G_seen"], H, gw.out, 40, log)
        graphic_ng(gw, "Ng", H, gw.out, design["Ng"]["n"], log)
    for r in list(gw.rows.values()):
        rel = r["file"]
        if r["cell"] in design and not W.has(rel) and W.count(r["cell"]) < design[r["cell"]]["n"]:
            os.makedirs(os.path.dirname(os.path.join(sealed, rel)), exist_ok=True); shutil.copy2(os.path.join(gw.out, rel), os.path.join(sealed, rel))
            if r.get("mask_file"):
                shutil.copy2(os.path.join(gw.out, r["mask_file"]), os.path.join(sealed, r["mask_file"]))
            with open(W.mp, "a", encoding="utf-8") as f:
                f.write(json.dumps(r) + "\n")
            W.rows[rel] = r
    if not dry:      # graphic unseen commercial cells: strictly eligible design prompts, one image per prompt across all cells
        openfake_cells(W, gate, {c: (m, design[c]["n"], "graphic", True) for c, m in OPENFAKE_GRAPHIC_MODELS.items()}, "test", log=log, index=of_index)
    counts = {c: W.count(c) for c in design}
    log(f"[sealed] counts {counts}")
    return counts


def cf_files(split="train"):
    from huggingface_hub import HfFileSystem
    repo, rev, _ = DATASETS["cf_small"]; fs = HfFileSystem(token=os.environ.get("HF_TOKEN"))
    # CF-Small has ONE split (train) stored as data/HFCF_small_<k>.parquet (186 files, ~1.4 GB each; HF API 2026-12-07): no split name
    # appears in the path, so files are taken from data/ and an empty list is an error (never a silent zero-image sample)
    if split != "train":
        raise ValueError("Community Forensics-Small has only a train split")
    files = sorted(fs.glob(f"datasets/{repo}@{rev}/data/HFCF_small_*.parquet"), key=lambda f: int(os.path.basename(f).split("_")[-1].split(".")[0]))
    if not files:
        raise RuntimeError("no Community Forensics-Small parquet files found at the pinned revision")
    return fs, files


def cf_coco_flag(row):
    """Conservative COCO rule (PROTOCOL §0). Reals: any COCO source. Fakes: real_source names the caption/prompt pool the generator
    was driven with; the multi-source pool 'coco,forchheim,imagenet,...' may include COCO captions, so such fakes are excluded too
    (no COCO pixels, but 'derived from COCO' is read broadly to keep the F-series confirmatory sets uncontaminated)."""
    return any("coco" in str(row.get(k) or "").lower() for k in ("real_source", "model_name", "image_name"))


def cf_audit(out=None, log=print):
    """FULL metadata audit of Community Forensics-Small train (label / model_name / real_source / architecture columns only, parquet
    column projection; no image column is read). The dataset viewer indexes only the first 11,971 rows (all reals there are FFHQ;
    30 % of fakes use the COCO-containing prompt pool), so feasibility is decided from this audit, before any image is sampled."""
    import pyarrow.parquet as pq
    fs, files = cf_files("train"); real_src, gen_ok, gen_coco, n = {}, {}, {}, 0; unseen_seen = {}
    for f in files:
        with fs.open(f, "rb") as fh:
            t = pq.read_table(fh, columns=["label", "model_name", "real_source"]).to_pydict()
        for lab, m, rs in zip(t["label"], t["model_name"], t["real_source"]):
            n += 1; row = {"model_name": m, "real_source": rs}
            if str(lab) in ("1", "fake", "True"):
                d = gen_coco if cf_coco_flag(row) else gen_ok
                if not unseen_family(m):
                    d[m] = d.get(m, 0) + 1
                else:
                    unseen_seen[m] = unseen_seen.get(m, 0) + 1
            else:
                k = f"{m}|{rs}" + (" [COCO: excluded]" if cf_coco_flag(row) else ""); real_src[k] = real_src.get(k, 0) + 1
    usable_real = {k: v for k, v in real_src.items() if "COCO" not in k}
    rep_ = {"files": len(files), "rows": n, "fake_generators_usable": len(gen_ok), "fake_generators_with_50+": sum(v >= 50 for v in gen_ok.values()),
            "fake_rows_usable": sum(gen_ok.values()), "fake_rows_coco_pool_excluded": sum(gen_coco.values()),
            "real_sources": dict(sorted(real_src.items(), key=lambda kv: -kv[1])), "real_rows_usable": sum(usable_real.values()),
            "real_sources_usable": len(usable_real), "unseen_family_fakes_excluded": unseen_seen, "top_generators": dict(sorted(gen_ok.items(), key=lambda kv: -kv[1])[:60])}
    if out:
        json.dump(rep_, open(out, "w"), indent=1)
    log(f"[cf_audit] {json.dumps({k: v for k, v in rep_.items() if k not in ('top_generators',)})[:1500]}")
    return rep_


def openfake_train(W, gate, n_fake, n_real, per_model=75, per_source=None, poster_graphic=0, log=print):
    """OpenFake TRAIN split (the sealed cells use the TEST split): modern OPEN generators (no unseen commercial family, no 'reddit'
    fakes of unknown origin) as photo fakes, ImageNet / DOCCI reals as photo negatives, and optionally poster-like fakes of the same
    open generators as graphic AI (cell G_of). Group = prompt hash, so the sealed build can reject test rows sharing a training prompt."""
    per_source = per_source or max(50, n_real // 2)
    need = {"of_fake": n_fake - W.count("of_fake"), "of_real": n_real - W.count("of_real"), "G_of": poster_graphic - W.count("G_of")}
    per = {}
    for r in W.rows.values():
        if r["cell"] in need:
            k = (r["cell"], r.get("generator") or r.get("real_source")); per[k] = per.get(k, 0) + 1
    # shard-order shuffle + small buffer: the train split may be grouped by model, so a plain stream would read one generator for long
    for row in stream("openfake", "train", config="core").shuffle(seed=20261206, buffer_size=256):
        if all(v <= 0 for v in need.values()):
            break
        m = str(row.get("model") or ""); lab = row.get("label"); pr = row.get("prompt") or ""
        if lab == "fake":
            if m == "reddit" or unseen_family(m):
                continue
            dom_ = prompt_domain(pr)
            if dom_ == "ineligible":
                continue
            cell = "G_of" if dom_ == "graphic" else "of_fake"; cap = per_model
        else:
            if m not in ("imagenet", "docci"):
                continue
            cell = "of_real"; cap = per_source
        if need[cell] <= 0 or per.get((cell, m), 0) >= cap:
            continue
        ph = _sha(pr.strip().lower().encode())[:16] if pr else _sha(str(row["row_id"]).encode())[:16]
        try:
            im = _pil(row["image"]); w0, h0 = im.size; rgb = normalise(im)
        except Exception:  # noqa: BLE001
            continue
        ok, why = gate.check(rgb=rgb, source_id=f"ofprompt:{ph}", source_dataset="openfake", register=True)
        if not ok:
            continue
        W.put(f"{cell}/{row['row_id']}.png", rgb, {"cell": cell, "domain": "graphic" if cell == "G_of" else "photo", "group": f"ofprompt:{ph}",
              "row_id": row["row_id"], "prompt_hash": ph, "generator": m if lab == "fake" else None, "real_source": m if lab != "fake" else None,
              "source": "openfake_train", "licence": DATASETS["openfake"][2], "native_size": [w0, h0], "orig_format": getattr(im, "format", None),
              "ai_involved": int(lab == "fake"), "manipulation": 0})
        per[(cell, m)] = per.get((cell, m), 0) + 1; need[cell] -= 1
    log(f"[openfake_train] remaining {need}; per source {per}")
    return sorted({k[1] for k in per if k[0] in ("of_fake", "G_of")})


def cf_photos(W, gate, n_fake, n_real, per_model=50, per_real_source=None, seed=20261206, log=print):
    """Community Forensics-Small train, sampled by FILE: parquet files in a seeded order (the dataset is sorted by model, so a plain
    stream would read one model for thousands of rows). Fakes: per-model cap, no unseen family, no COCO prompt pool. Reals: no COCO,
    per-real-source cap (default n_real/6) so no single source (e.g. FFHQ faces) dominates and becomes a content shortcut.
    Original format and resolution are recorded for the shortcut probe; everything is normalised. Returns the generator list."""
    import pyarrow.parquet as pq
    per_real_source = per_real_source or max(50, n_real // 6)
    per, per_src = {}, {}; got_f = W.count("cf_fake"); got_r = W.count("cf_real"); excl = {"coco": 0, "unseen": 0, "cap": 0, "gate": 0}
    for r in W.rows.values():
        if r["cell"] == "cf_fake":
            per[r["generator"]] = per.get(r["generator"], 0) + 1
        elif r["cell"] == "cf_real":
            per_src[r["real_source"]] = per_src.get(r["real_source"], 0) + 1
    fs, files = cf_files("train"); order = np.random.default_rng(seed).permutation(len(files)); ACCESS.append({"dataset": "cf_small", "split": "train", "files": len(files)})
    for fi in order:
        if got_f >= n_fake and got_r >= n_real:
            break
        with fs.open(files[fi], "rb") as fh:
            for batch in pq.ParquetFile(fh).iter_batches(batch_size=64):
                rows = batch.to_pylist(); useful = 0
                for row in rows:
                    lab = str(row.get("label")); m = str(row.get("model_name") or ""); fake = lab in ("1", "fake", "True")
                    src = m if not fake else None
                    if cf_coco_flag(row):
                        excl["coco"] += 1; continue
                    if fake and unseen_family(m):
                        excl["unseen"] += 1; continue
                    if (fake and (got_f >= n_fake or per.get(m, 0) >= per_model)) or (not fake and (got_r >= n_real or per_src.get(src, 0) >= per_real_source)):
                        excl["cap"] += 1; continue
                    useful += 1
                    try:
                        im = _pil(row["image_data"]); w0, h0 = im.size; rgb = normalise(im)
                    except Exception:  # noqa: BLE001
                        continue
                    ok, why = gate.check(rgb=rgb, source_id=f"cf:{row.get('image_name')}", source_dataset=str(row.get("real_source") or "cf"), register=True)
                    if not ok:
                        excl["gate"] += 1; continue
                    cell = "cf_fake" if fake else "cf_real"; rel = f"{cell}/{_sha(str(row.get('image_name')).encode())[:16]}.png"
                    if W.has(rel):
                        continue
                    W.put(rel, rgb, {"cell": cell, "domain": "photo", "group": f"cf:{row.get('image_name')}", "generator": m if fake else None,
                                     "architecture": row.get("architecture"), "real_source": src, "prompt_pool": row.get("real_source") if fake else None,
                                     "orig_format": row.get("format"), "orig_resolution": row.get("resolution"), "native_size": [w0, h0],
                                     "source": "community_forensics_small", "licence": DATASETS["cf_small"][2], "ai_involved": int(fake), "manipulation": 0})
                    if fake:
                        per[m] = per.get(m, 0) + 1; got_f += 1
                    else:
                        per_src[src] = per_src.get(src, 0) + 1; got_r += 1
                if not useful:
                    break                     # files are model-sorted: nothing usable in this batch -> skip the rest of the file
        log(f"[cf] file {fi}: fakes {got_f}/{n_fake} ({len(per)} generators), reals {got_r}/{n_real} {per_src} excluded {excl}")
    log(f"[cf] fakes {got_f} from {len(per)} generators; reals {got_r} by source {per_src}; excluded {excl}")
    return sorted(per)


def build_traindev(out, n_fake=1500, n_real=1500, graphics=(400, 200, 200, 200), of_fake=600, of_real=600, of_graphic=200, dry=False, log=print):
    """Training/dev data (PROTOCOL §6.2). Photo: Community Forensics-Small fakes (n_fake, ~30+ generators x 50, COCO prompt pool
    excluded) and reals (n_real, COCO excluded, per-source cap); OpenFake TRAIN modern open generators (of_fake) and ImageNet/DOCCI
    reals (of_real). Graphic: H / G (SDXL + PixArt) / M / Ng = graphics, plus of_graphic poster-like OpenFake-train fakes (cell G_of).
    V1 250-source data are added at feature time. Writes out/traindev/manifest.jsonl and out/training_generators.json."""
    from eval.check_candidate import Gate, ext001_rgb
    gate = Gate(os.path.join(PKG_ROOT, "config", "test_exclusions.json"), extra_rgb=ext001_rgb())
    W = Writer(os.path.join(out, "traindev")); gate.add_manifest(W.out, log); nH, nG, nM, nNg = graphics
    gens = [] if dry else cf_photos(W, gate, n_fake, n_real, log=log)
    of_gens = [] if dry else openfake_train(W, gate, of_fake, of_real, poster_graphic=of_graphic, log=log)
    if not dry:
        human_graphics(W, gate, "H", nH, [("cgl", "train"), ("magazine", lambda r: True)], _split_rule("traindev"), "v2train", log=log)
    H = [r for r in W.rows.values() if r["cell"] == "H"]; size_pool = [r["native_size"] for r in H] or [[512, 768]]
    ai_graphics(W, gate, "G", [("sdxl_base", nG // 2), ("pixart_sigma", nG - nG // 2)], size_pool, "v2train", dry, log, part="traindev")
    if H:
        mixed_inpaint(W, "M", H, W.out, int(nM * 0.6), ["small", "medium", "large"], "sdxl", dry, log)
        mixed_overlay(W, "M", [r for r in W.rows.values() if r["cell"] in ("G", "G_of")], H, W.out, nM - int(nM * 0.6), log)
        graphic_ng(W, "Ng", H, W.out, nNg, log)
    reg = {"generators": sorted(set(gens) | set(of_gens) | {"sd2-inpaint", "sdxl-inpaint", "sdxl_base", "pixart_sigma", "vae"}),
           "excluded_families": list(UNSEEN_FAMILIES), "written": time.strftime("%Y-%m-%dT%H:%M:%S")}
    from eval.families import assert_no_unseen
    assert_no_unseen(W.rows.values(), "traindev manifest")                   # PROTOCOL §6.6: hard stop, never a silent filter
    bad_gen = [g for g in reg["generators"] if unseen_family(g)]
    if bad_gen:
        raise ValueError(f"training generator register contains unseen families: {bad_gen}")
    reg["family_audit"] = {"rows_checked": len(W.rows), "unseen_family_rows": 0}
    json.dump(reg, open(os.path.join(out, "training_generators.json"), "w"), indent=1)
    counts = {}
    for r in W.rows.values():
        counts[r["cell"]] = counts.get(r["cell"], 0) + 1
    json.dump(counts, open(os.path.join(out, "traindev_counts.json"), "w"), indent=1)
    log(f"[traindev] {counts}"); return counts


def shortcut_probe(manifest_path, domain):
    """Gate before training (PROTOCOL §6.2): can AI vs not-AI be predicted from FILE properties alone (original format, native
    size, aspect, area)? Grouped 5-fold AUC of a gradient-boosting probe; must be <= 0.60 per domain."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold, cross_val_predict
    rows = [json.loads(l) for l in open(manifest_path, encoding="utf-8")]; rows = [r for r in rows if r["domain"] == domain and r.get("native_size")]
    fmt = sorted({str(r.get("orig_format")) for r in rows}); X = np.array([[r["native_size"][0], r["native_size"][1], r["native_size"][0] / r["native_size"][1],
              r["native_size"][0] * r["native_size"][1], fmt.index(str(r.get("orig_format")))] for r in rows], float)
    y = np.array([r["ai_involved"] for r in rows]); g = [r["group"] for r in rows]
    p = cross_val_predict(HistGradientBoostingClassifier(max_iter=200), X, y, groups=g, cv=GroupKFold(5), method="predict_proba")[:, 1]
    a = float(roc_auc_score(y, p)); return {"domain": domain, "n": len(rows), "auc": a, "pass": a <= 0.60}
