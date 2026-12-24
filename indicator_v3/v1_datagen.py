"""AAWF indicator_v1 development-data generator (Google Colab GPU; laptop CPU dry run). Prototype Track B.

Source photos: Open Images V7, Google's split "validation" (official naming; unrelated to any AAWF research split), images whose
per-image licence is CC BY 2.0 (Open Images: "The images are listed as having a CC BY 2.0 license"; annotations CC BY 4.0), with an
official instance-segmentation mask used as the edit region. Exclusions: any photo whose Flickr photo id appears in COCO 2017
(train or val: the COCO-based AAWF research data), near-duplicates (perceptual hash), images < 512 px, masks outside 5-35 % area.

Per source photo (one 512 x 512 canvas = centre square crop, resized):
  A   authentic canvas
  N   one non-AI edit with the SAME mask (ai_detection_module/data/nonai.py: telea | ns | copy_move | splice)
  P   per editor: ai_regenerated (raw inpainting output, every pixel through the VAE) and ai_spliced (generated region composited back;
      outside pixels identical to A). Editors: sd2 (sd2-community/stable-diffusion-2-inpainting), sdxl
      (diffusers/stable-diffusion-xl-1.0-inpainting-0.1), kandinsky (kandinsky-community/kandinsky-2-2-decoder-inpaint; HELD-OUT editor)
  F   one fully AI image (stabilityai/stable-diffusion-xl-base-1.0) from a label prompt of the same photo (content-matched)
  V   VAE reconstructions (stabilityai/sd-vae-ft-mse; madebyollin/sdxl-vae-fp16-fix): proxy controls, not a training class
Labels follow ai_detection_module/labels.py (edit_kind: authentic / non_ai / ai_spliced / ai_regenerated / fully_ai; V = vae_recon).
Every image of a source photo carries its group id and the photo's split (train / dev / heldout, by hash of the photo id).
All outputs: PNG, 512 x 512. SDXL pipelines run with add_watermarker=False (an invisible watermark would be a trivial shortcut).
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import sys
import time
import urllib.request
import zipfile

import numpy as np

OI_IMAGES = "https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv"
OI_SEG = "https://storage.googleapis.com/openimages/v5/validation-annotations-object-segmentation.csv"
OI_MASKZIP = "https://storage.googleapis.com/openimages/v5/validation-masks/validation-masks-{c}.zip"
OI_CLASSES = "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv"
OI_IMG = "https://open-images-dataset.s3.amazonaws.com/validation/{id}.jpg"
COCO_ANN = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
CC_BY_20 = "https://creativecommons.org/licenses/by/2.0/"
SIDE = 512
MASK_AREA = (0.05, 0.35)
PHASH_MIN_DIST = 8
SPLIT_PCT = (70, 15, 15)                      # train / dev / heldout, by photo
MODELS = {
    "sd2": ("sd2-community/stable-diffusion-2-inpainting", "5f74973cbb64c8568780732c17f43eb269d63a0d", "openrail++"),
    "sdxl": ("diffusers/stable-diffusion-xl-1.0-inpainting-0.1", "115134f363124c53c7d878647567d04daf26e41e", "openrail++"),
    "kandinsky": ("kandinsky-community/kandinsky-2-2-decoder-inpaint", "db790ad5cbcabed886f069ef2710774657621702", "apache-2.0"),
    # the Kandinsky 2.2 PRIOR is a separate repository with its own revision (fix 2026-12-02: diffusers' connected-pipeline loading
    # forwarded the decoder revision to the prior repo -> RevisionNotFoundError); both are pinned and loaded explicitly
    "kandinsky_prior": ("kandinsky-community/kandinsky-2-2-prior", "9fc51ad5732afc5d031724219d22e6c42179c5a8", "apache-2.0"),
    "sdxl_base": ("stabilityai/stable-diffusion-xl-base-1.0", "462165984030d82259a11f4367a4eed129e94a7b", "openrail++"),
    "vae_mse": ("stabilityai/sd-vae-ft-mse", "31f26fdeee1355a5c34592e401dd41e45d25a493", "mit"),
    "vae_sdxl": ("madebyollin/sdxl-vae-fp16-fix", "207b116dae70ace3637169f1ddd2434b91b3a8cd", "mit"),
}
HELD_OUT_EDITORS = ["kandinsky"]
GEN = {"steps": 30, "guidance": 7.5, "sdxl_strength": 0.99}


def _h(s):
    return hashlib.sha256(s.encode()).hexdigest()


def seed_of(*parts):
    return int(_h("aawf_ind|" + "|".join(map(str, parts)))[:8], 16)


def split_of(group):
    v = int(_h("aawf_ind|split|" + group)[:8], 16) % 100
    return "train" if v < SPLIT_PCT[0] else ("dev" if v < SPLIT_PCT[0] + SPLIT_PCT[1] else "heldout")


def fetch(url, path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "research-client"})
        with urllib.request.urlopen(req, timeout=300) as r, open(path + ".part", "wb") as f:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
        os.replace(path + ".part", path)
    return path


def flickr_id(url):
    base = url.rstrip("/").split("/")[-1]
    return base.split("_")[0] if "_" in base else None


def coco_flickr_ids(cache):
    p = fetch(COCO_ANN, os.path.join(cache, "annotations_trainval2017.zip"))
    ids = set()
    with zipfile.ZipFile(p) as z:
        for n in ("annotations/captions_train2017.json", "annotations/captions_val2017.json"):
            for im in json.loads(z.read(n))["images"]:
                f = flickr_id(im.get("flickr_url") or "")
                if f:
                    ids.add(f)
    return ids


def canvas_of(rgb):
    import cv2
    h, w = rgb.shape[:2]; s = min(h, w); y, x = (h - s) // 2, (w - s) // 2
    return cv2.resize(rgb[y:y + s, x:x + s], (SIDE, SIDE), interpolation=cv2.INTER_AREA if s > SIDE else cv2.INTER_CUBIC), (y, x, s)


def mask_canvas(mask_full, crop):
    import cv2
    y, x, s = crop
    m = mask_full[y:y + s, x:x + s]
    return (cv2.resize(m, (SIDE, SIDE), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8) * 255


def phash(rgb):
    import cv2
    g = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(g)[:8, :8]
    return (d > np.median(d)).flatten()


# ------------------------------------------------------------------------------------------------ stage 1: source selection
def select_sources(out, cache, n, salt="v1", log=print):
    from PIL import Image
    if os.path.exists(os.path.join(out, "sources.jsonl")) and len(load_sources(out)) >= n:      # already at (or above) the target:
        S = load_sources(out); log(f"[select] {len(S)} sources already recorded (target {n}); nothing added")   # nothing to download
        return S
    rows = list(csv.DictReader(open(fetch(OI_IMAGES, os.path.join(cache, "oi_val_images.csv")), encoding="utf-8")))
    assert {"ImageID", "License", "OriginalURL", "Author"} <= set(rows[0]), "Open Images image-info columns changed"
    info = {r["ImageID"]: r for r in rows if r["License"].strip() == CC_BY_20}
    seg = list(csv.DictReader(open(fetch(OI_SEG, os.path.join(cache, "oi_val_seg.csv")), encoding="utf-8")))
    names = {r["LabelName"]: r["DisplayName"] for r in csv.DictReader(open(fetch(OI_CLASSES, os.path.join(cache, "oi_classes.csv")), encoding="utf-8"))}
    by_img = {}
    for r in seg:
        if r["ImageID"] in info:
            by_img.setdefault(r["ImageID"], []).append(r)
    coco = coco_flickr_ids(cache)
    cands = sorted(by_img, key=lambda i: _h(f"aawf_ind|oi|{salt}|{i}"))
    stats = {"cc_by_20_images": len(info), "with_masks": len(by_img), "coco_flickr_ids": len(coco), "rejected": {}}
    rej = lambda k: stats["rejected"].__setitem__(k, stats["rejected"].get(k, 0) + 1)
    # APPEND-ONLY extension (2026-12-03): existing sources are kept exactly as recorded (entries, order, split, canvas and mask files are
    # never rewritten); new photos are only appended, and must also differ (perceptual hash) from every existing photo.
    prev = load_sources(out) if os.path.exists(os.path.join(out, "sources.jsonl")) else []
    chosen = list(prev)
    hashes = [np.array([c == "1" for c in s["phash"]]) for s in prev]
    have = {s["image_id"] for s in prev}
    stats["existing_sources_kept"] = len(prev)
    zips = {}
    for iid in cands:
        if len(chosen) >= n:
            break
        if iid in have:
            continue
        r = info[iid]
        if flickr_id(r["OriginalURL"]) in coco:
            rej("photo_in_COCO_2017"); continue
        try:
            ip = fetch(OI_IMG.format(id=iid), os.path.join(cache, "img", f"{iid}.jpg"))
            with Image.open(ip) as im:
                rgb = np.asarray(im.convert("RGB"))
        except Exception:  # noqa: BLE001
            rej("download_failed"); continue
        if min(rgb.shape[:2]) < SIDE:
            rej("too_small"); continue
        canvas, crop = canvas_of(rgb)
        ph = phash(canvas)
        if any(np.sum(ph != q) < PHASH_MIN_DIST for q in hashes):
            rej("near_duplicate"); continue
        c = iid[0]
        if c not in zips:
            zips[c] = zipfile.ZipFile(fetch(OI_MASKZIP.format(c=c), os.path.join(cache, "masks", f"validation-masks-{c}.zip")))
        best = None
        for a in by_img[iid]:
            try:
                with Image.open(io.BytesIO(zips[c].read(a["MaskPath"]))) as mi:
                    mf = np.asarray(mi.convert("L").resize((rgb.shape[1], rgb.shape[0]), Image.NEAREST))
            except KeyError:
                continue
            mc = mask_canvas(mf, crop); frac = float((mc > 0).mean())
            if MASK_AREA[0] <= frac <= MASK_AREA[1] and (best is None or frac > best[1]):
                best = (a, frac, mc)
        if best is None:
            rej("no_mask_in_area_range"); continue
        a, frac, mc = best
        group = f"oi_{iid}"
        labels = sorted({names.get(x["LabelName"], x["LabelName"]) for x in by_img[iid]})
        d = os.path.join(out, "sources"); os.makedirs(d, exist_ok=True)
        Image.fromarray(canvas).save(os.path.join(d, f"{group}_canvas.png")); Image.fromarray(mc).save(os.path.join(d, f"{group}_mask.png"))
        chosen.append({"group": group, "image_id": iid, "split": split_of(group), "licence": r["License"], "author": r["Author"],
                       "original_url": r["OriginalURL"], "landing_url": r.get("OriginalLandingURL"), "title": r.get("Title"),
                       "mask_label": names.get(a["LabelName"], a["LabelName"]), "mask_area": round(frac, 4), "image_labels": labels,
                       "crop": list(crop), "orig_size": list(rgb.shape[:2]), "phash": "".join("1" if b else "0" for b in ph)})
        hashes.append(ph)
    stats["selected"] = len(chosen); stats["new_sources"] = len(chosen) - len(prev); stats["requested"] = n
    stats["shortfall"] = max(0, n - len(chosen))                  # > 0 only if the candidate pool ran out (reported, never hidden)
    stats["candidates_total"] = len(cands)
    with open(os.path.join(out, "sources.jsonl"), "a", encoding="utf-8") as f:          # append only the new entries
        for c in chosen[len(prev):]:
            f.write(json.dumps(c) + "\n")
    sp = os.path.join(out, "selection_stats.json")
    if os.path.exists(sp):                                                              # keep earlier stats files untouched
        sp = os.path.join(out, f"selection_stats_n{len(chosen)}.json")
    json.dump(stats, open(sp, "w"), indent=1)
    log(f"[select] {stats}")
    return chosen


def load_sources(out):
    return [json.loads(l) for l in open(os.path.join(out, "sources.jsonl"), encoding="utf-8") if l.strip()]


EXPECTED_PER_SOURCE = ["A", "N", "F", "V_vae_mse", "V_vae_sdxl"] + [f"P_{e}_{k}" for e in ("sd2", "sdxl", "kandinsky") for k in ("fr", "sp")]


def source_status(out, n_requested=None):
    """Actual state of the dataset folder: sources recorded, images per source, splits (no guessing from N_SOURCES)."""
    S = load_sources(out) if os.path.exists(os.path.join(out, "sources.jsonl")) else []
    done = set()
    if os.path.exists(os.path.join(out, "manifest.jsonl")):
        done = {json.loads(l)["file"] for l in open(os.path.join(out, "manifest.jsonl"), encoding="utf-8") if l.strip()}
    missing = {s["group"]: [k for k in EXPECTED_PER_SOURCE if _rel(s, k) not in done] for s in S}
    missing = {g: v for g, v in missing.items() if v}
    st = {"sources_recorded": len(S), "sources_requested": n_requested,
          "sources_per_split": {sp: sum(s["split"] == sp for s in S) for sp in ("train", "dev", "heldout")},
          "images_recorded": len(done), "images_expected": len(S) * len(EXPECTED_PER_SOURCE),
          "sources_with_missing_images": len(missing), "missing_examples": dict(list(missing.items())[:5])}
    st["sources_complete"] = n_requested is None or len(S) >= n_requested
    st["images_complete"] = not missing
    return st


def require_sources(out, n, log=print):
    """Stage guard: stop if fewer sources are recorded than requested (e.g. the selection cell was skipped or ran short)."""
    st = source_status(out, n)
    log(f"[sources] recorded {st['sources_recorded']} / requested {n}; splits {st['sources_per_split']}")
    if not st["sources_complete"]:
        raise RuntimeError(f"only {st['sources_recorded']} of {n} requested sources are recorded in sources.jsonl: run the source-selection "
                           "cell (cell 5) with this N_SOURCES first; see the latest selection_stats*.json for rejections / shortfall")
    return st


# ------------------------------------------------------------------------------------------------ helpers
def _img(out, group, kind):
    from PIL import Image
    return np.asarray(Image.open(os.path.join(out, "sources", f"{group}_{kind}.png")).convert("RGB" if kind == "canvas" else "L"))


def _alpha(mask):
    import cv2
    a = cv2.GaussianBlur((mask >= 128).astype(np.float32), (0, 0), 1.5)
    a[mask >= 128] = np.maximum(a[mask >= 128], 1.0)
    return np.clip(a, 0, 1)[..., None]


def composite(gen, canvas, mask):
    a = _alpha(mask)
    out = np.clip(np.rint(a * gen.astype(np.float32) + (1 - a) * canvas.astype(np.float32)), 0, 255).astype(np.uint8)
    out[a[..., 0] == 0] = canvas[a[..., 0] == 0]
    return out


class Writer:
    def __init__(self, out):
        self.out, self.path = out, os.path.join(out, "manifest.jsonl")
        self.done = {json.loads(l)["file"] for l in open(self.path, encoding="utf-8")} if os.path.exists(self.path) else set()

    def has(self, rel):
        return rel in self.done and os.path.exists(os.path.join(self.out, rel))

    def put(self, rel, rgb, row):
        from PIL import Image
        p = os.path.join(self.out, rel); os.makedirs(os.path.dirname(p), exist_ok=True)
        Image.fromarray(rgb).save(p)
        row = {"file": rel, "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest(), **row}
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        self.done.add(rel)


def _rel(s, name):
    return f"images/{s['split']}/{s['group']}/{name}.png"


def _base_row(s, cls, kind, mask=True):
    return {"group": s["group"], "split": s["split"], "class": cls, "edit_kind": kind,
            "mask_file": f"sources/{s['group']}_mask.png" if mask else None, "source_licence": s["licence"]}


# ------------------------------------------------------------------------------------------------ stage 2: A and N (CPU)
def stage_AN(out, log=print):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import nonai                                   # copy of ai_detection_module/data/nonai.py (unchanged)
    S = load_sources(out); W = Writer(out)
    by_split = {}
    for s in S:
        by_split.setdefault(s["split"], []).append(s)
    for s in S:
        canvas, mask = _img(out, s["group"], "canvas"), _img(out, s["group"], "mask")
        if not W.has(_rel(s, "A")):
            W.put(_rel(s, "A"), canvas, _base_row(s, "A", "authentic", mask=False))
        rel = _rel(s, "N")
        if not W.has(rel):
            method = nonai.choose_method(s["group"]); peers = [p for p in by_split[s["split"]] if p["group"] != s["group"]]
            donor = _img(out, peers[seed_of(s["group"], "donor") % len(peers)]["group"], "canvas") if peers else None
            if method == "splice" and donor is None:
                method = "telea"
            fallback = None
            try:
                img = nonai.make_edit(method, canvas, mask, seed_of(s["group"], "N"), donor=donor)
            except ValueError as e:                    # e.g. copy_move: no non-overlapping source for a large mask
                fallback, method = f"{method} failed ({e}); telea used", "telea"
                img = nonai.make_edit(method, canvas, mask, seed_of(s["group"], "N"))
            img = img[0] if isinstance(img, tuple) else img
            W.put(rel, img, {**_base_row(s, "N", "non_ai"), "method": method, "seed": seed_of(s["group"], "N"), "fallback": fallback,
                             "donor_group": peers[seed_of(s["group"], "donor") % len(peers)]["group"] if method == "splice" else None})
    log(f"[A/N] done: {len(S)} sources")


# ------------------------------------------------------------------------------------------------ stage 3: GPU generation
def _pipe(key, dry):
    if dry:
        return None
    import torch
    from diffusers import AutoPipelineForInpainting, StableDiffusionXLPipeline, AutoencoderKL
    repo, rev, _ = MODELS[key]
    kw = {"revision": rev, "torch_dtype": torch.float16}
    if key in ("vae_mse", "vae_sdxl"):
        return AutoencoderKL.from_pretrained(repo, **kw).to("cuda").eval()
    if key == "sdxl_base":
        return StableDiffusionXLPipeline.from_pretrained(repo, variant="fp16", add_watermarker=False, **kw).to("cuda")
    if key == "sdxl":
        return AutoPipelineForInpainting.from_pretrained(repo, variant="fp16", add_watermarker=False, **kw).to("cuda")
    if key == "kandinsky":
        return kandinsky_combined(torch.float16).to("cuda")
    return AutoPipelineForInpainting.from_pretrained(repo, **kw).to("cuda")


def kandinsky_combined(dtype):
    """Kandinsky 2.2 inpainting = prior (text -> image embedding) + decoder-inpaint, each loaded from ITS OWN pinned revision and
    assembled into diffusers' KandinskyV22InpaintCombinedPipeline (same call interface as AutoPipelineForInpainting returned)."""
    from diffusers import KandinskyV22InpaintCombinedPipeline, KandinskyV22InpaintPipeline, KandinskyV22PriorPipeline
    p_repo, p_rev, _ = MODELS["kandinsky_prior"]; d_repo, d_rev, _ = MODELS["kandinsky"]
    prior = KandinskyV22PriorPipeline.from_pretrained(p_repo, revision=p_rev, torch_dtype=dtype)
    dec = KandinskyV22InpaintPipeline.from_pretrained(d_repo, revision=d_rev, torch_dtype=dtype)
    return KandinskyV22InpaintCombinedPipeline(
        unet=dec.unet, scheduler=dec.scheduler, movq=dec.movq,
        prior_prior=prior.prior, prior_image_encoder=prior.image_encoder, prior_text_encoder=prior.text_encoder,
        prior_tokenizer=prior.tokenizer, prior_scheduler=prior.scheduler, prior_image_processor=prior.image_processor)


def verify_revisions(keys=None, log=print):
    """Every pinned (repository, revision) must resolve on the Hugging Face Hub before generation starts."""
    from huggingface_hub import HfApi
    api, ok = HfApi(), {}
    for k in keys or MODELS:
        repo, rev, lic = MODELS[k]
        try:
            ok[k] = api.model_info(repo, revision=rev).sha == rev
        except Exception as e:  # noqa: BLE001
            ok[k] = f"{type(e).__name__}"
    log(f"[revisions] {ok}")
    if not all(v is True for v in ok.values()):
        raise RuntimeError(f"pinned revision not resolvable: {ok}")
    return ok


def _gen_inpaint(key, pipe, canvas, mask, prompt, seed, dry):
    import cv2
    from PIL import Image
    if dry:                                       # laptop dry run: classical fill + blur stand-in (NOT AI; never for training)
        g = cv2.inpaint(canvas, (mask >= 128).astype(np.uint8), 5, cv2.INPAINT_TELEA)
        return cv2.GaussianBlur(g, (0, 0), 0.6)
    import torch
    gen = torch.Generator("cuda").manual_seed(seed)
    if key == "sdxl":
        im = cv2.resize(canvas, (1024, 1024), interpolation=cv2.INTER_CUBIC); mk = cv2.resize(mask, (1024, 1024), interpolation=cv2.INTER_NEAREST)
        r = pipe(prompt=prompt, image=Image.fromarray(im), mask_image=Image.fromarray(mk), num_inference_steps=GEN["steps"],
                 guidance_scale=GEN["guidance"], strength=GEN["sdxl_strength"], generator=gen, height=1024, width=1024).images[0]
        return cv2.resize(np.asarray(r.convert("RGB")), (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    r = pipe(prompt=prompt, image=Image.fromarray(canvas), mask_image=Image.fromarray(mask), num_inference_steps=GEN["steps"],
             guidance_scale=GEN["guidance"], generator=gen, height=SIDE, width=SIDE).images[0]
    r = np.asarray(r.convert("RGB"))
    return r if r.shape[:2] == (SIDE, SIDE) else cv2.resize(r, (SIDE, SIDE), interpolation=cv2.INTER_AREA)


def _unload(p):
    try:
        import torch
        del p; torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def stage_P(out, editors=("sd2", "sdxl", "kandinsky"), dry=False, log=print):
    S = load_sources(out); W = Writer(out)
    for key in editors:
        todo = [s for s in S if not (W.has(_rel(s, f"P_{key}_fr")) and W.has(_rel(s, f"P_{key}_sp")))]
        if not todo:
            continue
        pipe = _pipe(key, dry); t0 = time.time(); n_black = 0
        for s in todo:
            canvas, mask = _img(out, s["group"], "canvas"), _img(out, s["group"], "mask")
            prompt = f"a photo of a {s['mask_label'].lower()}"; seed = seed_of(s["group"], key)
            g = _gen_inpaint(key, pipe, canvas, mask, prompt, seed, dry)
            if g.max() < 8:                        # safety-checker black output -> discarded, recorded
                n_black += 1; continue
            meta = {"editor": key, "model": MODELS[key][0], "revision": MODELS[key][1], "model_licence": MODELS[key][2], "prompt": prompt,
                    "seed": seed, **{k: v for k, v in GEN.items() if k != "sdxl_strength" or key == "sdxl"},
                    "held_out_editor": key in HELD_OUT_EDITORS, "dry_run_fake": bool(dry)}
            if key == "kandinsky":
                meta.update({"prior_model": MODELS["kandinsky_prior"][0], "prior_revision": MODELS["kandinsky_prior"][1],
                             "prior_licence": MODELS["kandinsky_prior"][2]})
            W.put(_rel(s, f"P_{key}_fr"), g, {**_base_row(s, "P", "ai_regenerated"), **meta})
            W.put(_rel(s, f"P_{key}_sp"), composite(g, canvas, mask), {**_base_row(s, "P", "ai_spliced"), **meta})
        _unload(pipe)
        log(f"[P] {key}: {len(todo)} sources in {round(time.time() - t0)} s; black outputs discarded {n_black}")


def stage_F(out, dry=False, log=print):
    import cv2
    S = load_sources(out); W = Writer(out)
    todo = [s for s in S if not W.has(_rel(s, "F"))]
    if not todo:
        return
    pipe = _pipe("sdxl_base", dry); t0 = time.time()
    for s in todo:
        labs = [l.lower() for l in s["image_labels"]][:3]
        prompt = "a photograph of " + (", ".join(f"a {l}" for l in labs) if labs else "an everyday scene")
        seed = seed_of(s["group"], "F")
        if dry:
            img = cv2.GaussianBlur(_img(out, s["group"], "canvas")[::-1].copy(), (0, 0), 2.0)
        else:
            import torch
            r = pipe(prompt=prompt, num_inference_steps=GEN["steps"], guidance_scale=GEN["guidance"], height=1024, width=1024,
                     generator=torch.Generator("cuda").manual_seed(seed)).images[0]
            img = cv2.resize(np.asarray(r.convert("RGB")), (SIDE, SIDE), interpolation=cv2.INTER_AREA)
        W.put(_rel(s, "F"), img, {**_base_row(s, "F", "fully_ai", mask=False), "model": MODELS["sdxl_base"][0], "revision": MODELS["sdxl_base"][1],
                                  "model_licence": MODELS["sdxl_base"][2], "prompt": prompt, "seed": seed, "steps": GEN["steps"],
                                  "guidance": GEN["guidance"], "dry_run_fake": bool(dry)})
    _unload(pipe)
    log(f"[F] {len(todo)} sources in {round(time.time() - t0)} s")


def stage_V(out, dry=False, log=print):
    S = load_sources(out); W = Writer(out)
    for key in ("vae_mse", "vae_sdxl"):
        todo = [s for s in S if not W.has(_rel(s, f"V_{key}"))]
        if not todo:
            continue
        vae = _pipe(key, dry)
        for s in todo:
            canvas = _img(out, s["group"], "canvas")
            if dry:
                img = canvas.copy()
            else:
                import torch
                x = torch.from_numpy(canvas).permute(2, 0, 1)[None].half().cuda() / 127.5 - 1
                with torch.no_grad():
                    y = vae.decode(vae.encode(x).latent_dist.mean).sample
                img = ((y[0].float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
            W.put(_rel(s, f"V_{key}"), img, {**_base_row(s, "V", "vae_recon", mask=False), "model": MODELS[key][0], "revision": MODELS[key][1],
                                             "model_licence": MODELS[key][2], "dry_run_fake": bool(dry)})
        _unload(vae)
    log("[V] done")


# ------------------------------------------------------------------------------------------------ stage 4: QC and export
def finalize(out, batch=None, n_expected=None, log=print):
    """QC + zip. The batch label is derived from the ACTUAL number of recorded sources, never from the requested N_SOURCES:
    devgen_<actual> when every requested source and all its images exist; otherwise devgen_<actual>_of_<requested>_INCOMPLETE.
    Earlier qc.json files are archived (qc_history/), and an existing zip is never overwritten."""
    import platform
    st = source_status(out, n_expected)
    complete = st["sources_complete"] and st["images_complete"]
    label = f"devgen_{st['sources_recorded']}" + ("" if complete else f"_of_{n_expected or st['sources_recorded']}_INCOMPLETE")
    rows = {}
    for l in open(os.path.join(out, "manifest.jsonl"), encoding="utf-8"):
        r = json.loads(l); rows[r["file"]] = r                    # last write wins (resume-safe)
    bad = [f for f, r in rows.items() if not os.path.exists(os.path.join(out, f)) or
           hashlib.sha256(open(os.path.join(out, f), "rb").read()).hexdigest() != r["sha256"]]
    counts = {}
    for r in rows.values():
        k = f"{r['split']}|{r['class']}|{r.get('editor') or r.get('method') or r['edit_kind']}"
        counts[k] = counts.get(k, 0) + 1
    groups_per_split = {}
    for r in rows.values():
        groups_per_split.setdefault(r["group"], set()).add(r["split"])
    qc = {"batch": label, "requested_batch_name": batch, "complete": complete, "n_sources": st["sources_recorded"],
          "n_sources_requested": n_expected, "sources_per_split": st["sources_per_split"], "images_expected": st["images_expected"],
          "sources_with_missing_images": st["sources_with_missing_images"], "missing_examples": st["missing_examples"],
          "n_images": len(rows), "hash_failures": bad, "counts": dict(sorted(counts.items())),
          "groups_in_multiple_splits": sum(len(v) > 1 for v in groups_per_split.values()),
          "models": MODELS, "gen": GEN, "held_out_editors": HELD_OUT_EDITORS, "python": platform.python_version()}
    try:
        import importlib.metadata as md
        qc["versions"] = {p: md.version(p) for p in ("torch", "diffusers", "transformers", "numpy", "opencv-python-headless", "pillow")
                          if _has(md, p)}
    except Exception:  # noqa: BLE001
        pass
    qp = os.path.join(out, "qc.json")
    if os.path.exists(qp):                                         # keep every earlier QC record
        os.makedirs(os.path.join(out, "qc_history"), exist_ok=True)
        old = json.load(open(qp))
        hp = os.path.join(out, "qc_history", f"qc_{old.get('batch', 'unknown')}_{int(os.path.getmtime(qp))}.json")
        if not os.path.exists(hp):
            json.dump(old, open(hp, "w"), indent=1)
    json.dump(qc, open(qp, "w"), indent=1)
    zp = os.path.join(os.path.dirname(out), f"{label}.zip"); k = 2
    while os.path.exists(zp):                                      # never overwrite an earlier export
        zp = os.path.join(os.path.dirname(out), f"{label}_v{k}.zip"); k += 1
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
        for root, _, files in os.walk(out):
            for fn in files:
                p = os.path.join(root, fn); z.write(p, os.path.relpath(p, os.path.dirname(out)))
    log(f"[final] {label} (complete={complete}): {st['sources_recorded']} sources (requested {n_expected}) {st['sources_per_split']}; "
        f"{qc['n_images']} images; hash failures {len(bad)}; groups in >1 split {qc['groups_in_multiple_splits']}; zip {zp}")
    return qc


def _has(md, p):
    try:
        md.version(p); return True
    except Exception:  # noqa: BLE001
        return False
