"""AAWF V3 Day 2 data builders (PROTOCOL_V3_DEV.md §5, §9; rules: config/v3_dataset_rules.json, frozen 2026-12-14).

Pilot (built and sealed FIRST):  Pilot(base, ...).access() .audit_openfake() .sources() .prompts_and_pa() .graphic_sources() .gpu()
                                 .pf_unseen() .seal()
Development data:                Dev(base, ...).access() .sources() .prompts() .openfake() .smoke() .full(confirm) .gates() .summary()

Every count, salt, model pin and rule comes from the frozen rules file; its sha256, and the pilot design's, must match
config/approvals_v3.json (require()). Reused V1/V2 code is imported unchanged (v1_datagen.py, v2data.py, eval/check_candidate.py:
byte-exact copies, V2_REUSE.json). Every stage is resumable: each stored image gets one manifest row (written after its files), so a
re-run skips finished items. dry=True replaces every download and every generator with deterministic synthetic stand-ins (Synth) for
the laptop tests; dry rows are flagged and dry overrides of the frozen counts are refused outside dry mode.

Access rules: V2 sealed data are never read; only the owner's identifier-only list (v3guard.read_id_list). The pilot folder is
written only by Pilot, which refuses to run once PILOT_SEALED.json exists; Dev never reads it (it reads the identifier-only
config/v3_pilot_exclusions.json). No content of either identifier list is printed: only counts."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import sys
import time

import numpy as np

V3 = os.path.dirname(os.path.abspath(__file__))
if V3 not in sys.path:
    sys.path.insert(0, V3)
import v3guard  # noqa: E402
from processing.normalise import normalise, match_native_size, png_bytes, TooSmall  # noqa: E402
from eval.families import unseen_family, row_family, UNSEEN_FAMILIES  # noqa: E402

CFG = os.path.join(V3, "config")
PILOT_DIR = "v3_pilot_sealed"
PILOT_PLAN = {"PA": {"authentic": 120}, "PF_seen": {"sdxl": 30, "flux_schnell": 30}, "PF_unseen": {"z-image-turbo": 30, "gpt-image-1.5": 30},
              "PP": {"sdxl": 30, "kandinsky": 30}, "GH": {"cgl": 30}, "GM": {"sdxl-inpaint": 30}}
LN_URL = "https://storage.googleapis.com/localized-narratives/annotations/open_images_{split}_localized_narratives.jsonl"


# ------------------------------------------------------------------------------------------------------------ basics
def _sha(b):
    return hashlib.sha256(b).hexdigest()


def file_sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rules():
    return json.load(open(os.path.join(CFG, "v3_dataset_rules.json"), encoding="utf-8"))


def seed_of(salt, *parts):
    return int(_sha("|".join([salt, *map(str, parts)]).encode())[:8], 16)


def rank(salt, *parts):
    return _sha("|".join([salt, *map(str, parts)]).encode())


def role_of(group, R=None):
    R = R or rules(); v = int(_sha(f"{R['salts']['role']}|{group}".encode())[:8], 16) % 100; r = R["roles"]
    return "train" if v < r["train"] else ("calibration" if v < r["train"] + r["calibration"] else "dev_eval")


def require(*items):
    """Every named item must be APPROVED in config/approvals_v3.json with the sha256 of its current file."""
    A = json.load(open(os.path.join(CFG, "approvals_v3.json"), encoding="utf-8"))["items"]; out = {}
    for k in items:
        e = A[k]; cur = file_sha(os.path.join(V3, *e["file"].split("/")))
        if e["status"] != "APPROVED":
            raise PermissionError(f"{k} ({e['file']}) is {e['status']}: not approved by the owner yet; this step waits")
        if cur != e["sha256"]:
            raise PermissionError(f"{k}: {e['file']} differs from the approved version (sha256 {cur[:12]} != {e['sha256'][:12]})")
        out[k] = f"APPROVED {cur[:12]}"
    return out


def _write(path, b):
    os.makedirs(os.path.dirname(path), exist_ok=True); tmp = path + ".part"
    with open(tmp, "wb") as f:
        f.write(b)
    os.replace(tmp, path)


def _append(path, row):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n"); f.flush(); os.fsync(f.fileno())


def _jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()] if os.path.exists(path) else []


def _dump(path, obj):
    _write(path, json.dumps(obj, indent=1, default=str).encode())


def phash_bits(rgb):
    from eval.check_candidate import phash_bits as pb
    return pb(rgb)


def bits_str(b):
    return "".join("1" if x else "0" for x in b)


def v1():
    import importlib
    return importlib.import_module("v1_datagen")


def v2d():
    import importlib
    return importlib.import_module("v2data")


def file_info(b):
    """Processing-history facts of a stored file (used by history matching and the G2 probe)."""
    from PIL import Image, JpegImagePlugin
    im = Image.open(io.BytesIO(b)); fmt = (im.format or "UNKNOWN").upper(); w, h = im.size; q = sub = None
    if fmt == "JPEG":
        q = v2d().jpeg_quality_estimate(im)
        try:
            sub = int(JpegImagePlugin.get_sampling(im))
        except Exception:  # noqa: BLE001
            sub = None
    try:
        ex = im.getexif(); orient = ex.get(0x0112); has_exif = len(ex) > 0
    except Exception:  # noqa: BLE001
        orient, has_exif = None, False
    return {"orig_format": fmt, "orig_size": [w, h], "orig_mode": im.mode, "jpeg_quality": q, "jpeg_subsampling": sub,
            "exif_orientation": orient, "has_exif": bool(has_exif), "has_icc": bool(im.info.get("icc_profile")),
            "progressive": bool(im.info.get("progressive") or im.info.get("progression"))}


def decode_rgb(b):
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))


def encode_like_source(rgb, src_bytes, resize=True):
    """History matching (rules.history_matching): the source's stored size, then JPEG with the SOURCE'S OWN quantisation tables and
    chroma subsampling (a non-JPEG source gives PNG)."""
    from PIL import Image, JpegImagePlugin
    src = Image.open(io.BytesIO(src_bytes)); w, h = src.size
    if resize and (rgb.shape[1], rgb.shape[0]) != (w, h):
        rgb = match_native_size(rgb, (w, h))
    b = io.BytesIO()
    if (src.format or "").upper() == "JPEG":
        kw = {"qtables": src.quantization}
        try:
            s = JpegImagePlugin.get_sampling(src)
            if s in (0, 1, 2):
                kw["subsampling"] = s
        except Exception:  # noqa: BLE001
            pass
        Image.fromarray(np.ascontiguousarray(rgb)).save(b, "JPEG", **kw); return b.getvalue(), "jpg"
    Image.fromarray(np.ascontiguousarray(rgb)).save(b, "PNG"); return b.getvalue(), "png"


def mask_512(mask):
    """Centre-square 512 version of a native mask (same geometry as processing.normalise)."""
    from PIL import Image
    h, w = mask.shape[:2]; s = min(h, w); y, x = (h - s) // 2, (w - s) // 2
    return np.asarray(Image.fromarray(mask[y:y + s, x:x + s]).resize((512, 512), Image.NEAREST))


def bucket(wh, R):
    a = np.log(wh[0] / wh[1])
    return min(R["resolution_buckets"], key=lambda b: abs(np.log(b[0] / b[1]) - a))


_LEAD = re.compile(r"^\s*(?:in|on)\s+(?:this|the)\s+(?:image|picture|photo(?:graph)?|pic)\s*,?\s*(?:(?:we|i|you)\s+(?:can\s+)?(?:see|observe)\s+|"
                   r"there\s+(?:is|are)\s+|it\s+is\s+)?", re.I)
_SEE = re.compile(r"\b(?:we|i|you)\s+can\s+(?:see|observe)\s+", re.I)


def caption_prompt(c, max_words=60):
    c = " ".join(str(c or "").split()); c = _SEE.sub("", _LEAD.sub("", c)); words = c.split()[:max_words]
    c = " ".join(words).strip(" ,.;")
    if len(words) < 3:
        return None
    return "a photograph of " + c[0].lower() + c[1:]


def label_prompt(labels, k=3):
    labs = [str(l).lower() for l in labels][:k]
    return "a photograph of " + (", ".join(f"a {l}" for l in labs) if labs else "an everyday scene")


def prompt_hash(p):
    return _sha(str(p).strip().lower().encode())[:16]


# ------------------------------------------------------------------------------------------------------------ storage
class Store:
    """Original file + V2-normalised 512 PNG (+ native and 512 masks, + raw generator output) and one manifest row per item,
    written after the files. Resumable; never overwrites a recorded item."""

    def __init__(self, root, allow_pilot=False):
        v3guard.check(root if os.path.exists(root) else os.path.dirname(root), allow_pilot=allow_pilot)
        self.root = root; os.makedirs(root, exist_ok=True); self.mp = os.path.join(root, "manifest.jsonl")
        self.rows = {r["key"]: r for r in _jsonl(self.mp)}

    def has(self, key):
        return key in self.rows

    def count(self, cell, **kv):
        return sum(r["cell"] == cell and all(r.get(k) == v for k, v in kv.items()) for r in self.rows.values())

    def put(self, key, cell, orig_bytes, ext, row, mask=None, raw=None):
        if key in self.rows:
            return self.rows[key]
        from PIL import Image
        stem = key.replace(":", "_").replace("/", "__")
        info = file_info(orig_bytes); rgb = normalise(Image.open(io.BytesIO(orig_bytes))); nb = png_bytes(rgb)
        o_rel, n_rel = f"orig/{cell}/{stem}.{ext}", f"norm/{cell}/{stem}.png"
        _write(os.path.join(self.root, o_rel), orig_bytes); _write(os.path.join(self.root, n_rel), nb)
        r = {"key": key, "cell": cell, "orig_file": o_rel, "orig_sha256": _sha(orig_bytes), "norm_file": n_rel, "norm_sha256": _sha(nb),
             "phash": bits_str(phash_bits(rgb)), **info, **row}
        if mask is not None:
            m = ((np.asarray(mask) >= 128) * 255).astype(np.uint8); m5 = mask_512(m)
            for rel, arr in ((f"masks/{cell}/{stem}_mask.png", m), (f"masks/{cell}/{stem}_mask512.png", m5)):
                _write(os.path.join(self.root, rel), png_bytes(np.dstack([arr] * 3)))
            r.update({"mask_file": f"masks/{cell}/{stem}_mask.png", "mask512_file": f"masks/{cell}/{stem}_mask512.png",
                      "ai_area_native": round(float((m >= 128).mean()), 5), "ai_area_512": round(float((m5 >= 128).mean()), 5)})
        if raw is not None:
            rb = png_bytes(raw); _write(os.path.join(self.root, f"raw/{cell}/{stem}.png"), rb)
            r.update({"raw_file": f"raw/{cell}/{stem}.png", "raw_sha256": _sha(rb)})
        _append(self.mp, r); self.rows[key] = r
        return r

    def read(self, key, which="orig"):
        return open(os.path.join(self.root, self.rows[key][f"{which}_file"]), "rb").read()


# ------------------------------------------------------------------------------------------------------------ exclusion gate
def sealed_ids_into(gate, rec):
    """Register the owner's V2 sealed identifier list (never printed). Group ids are also mapped to the V3 source-id forms."""
    ids = rec.get("ids", {}); n = 0
    for v in ids.get("sha256", []):
        gate.sha.add(v); n += 1
    for k, vals in ids.items():
        if k == "sha256":
            continue
        for v in vals:
            v = str(v); gate.ids.add(v); n += 1
            if k == "group" and v.startswith(("oit_", "oi_")):
                gate.ids.add("openimages:" + v.split("_", 1)[1])
            elif k == "row_id":
                gate.ids.add("openfake:" + v)
            elif k == "prompt_hash":
                gate.ids.add("ofprompt:" + v)
            elif k in ("image_id", "oi_id"):
                gate.ids.add("openimages:" + v)
            elif k == "cgl_id":
                gate.ids.add("cgl:" + v)
    return n


def pilot_ids_into(gate, rec):
    if not rec.get("sealed"):
        raise PermissionError("config/v3_pilot_exclusions.json is not marked sealed: build and seal the pilot first (V3_Day2_Pilot)")
    gate.sha.update(rec["sha256"]); gate.ids.update(rec["source_ids"]); gate.ids.update(rec["prompt_ids"])
    ph = np.array([[c == "1" for c in p] for p in rec["phash"]], bool).reshape(-1, 64)
    gate.ph = np.vstack([gate.ph, ph]) if len(ph) else gate.ph
    return {"sha256": len(rec["sha256"]), "source_ids": len(rec["source_ids"]), "prompt_ids": len(rec["prompt_ids"]), "phash": len(ph)}


def v2_traindev_registry(folder, cache_json, log=print):
    """ids / sha256 / pHash / generator names of every V2 training/development image (read-only; cached by manifest sha256)."""
    from PIL import Image
    v3guard.check(folder); mp = os.path.join(folder, "manifest.jsonl"); msha = file_sha(mp)
    if os.path.exists(cache_json):
        c = json.load(open(cache_json, encoding="utf-8"))
        if c.get("manifest_sha256") == msha and c.get("format") == 2:
            return c
    ids, sha, ph, gens, n, rows = set(), set(), [], {}, 0, []
    for r in _jsonl(mp):
        f = os.path.join(folder, r["file"])
        if not os.path.exists(f):
            continue
        for i in filter(None, [r.get("group"), r.get("row_id") and f"openfake:{r['row_id']}"] + (r.get("roots") or [])):
            ids.add(i)
        if r.get("sha256"):
            sha.add(r["sha256"])
        ph.append(bits_str(phash_bits(np.asarray(Image.open(f).convert("RGB"))))); n += 1
        g = r.get("generator") or r.get("editor") or r.get("model")
        if g:
            gens[str(g)] = gens.get(str(g), 0) + 1
        rows.append([r.get("group"), r.get("cell"), str(g) if g else None])
        if n % 500 == 0:
            log(f"[v2 traindev] {n} images registered")
    c = {"format": 2, "manifest_sha256": msha, "images": n, "ids": sorted(ids), "sha256": sorted(sha), "phash": ph, "generators": gens, "rows": rows}
    _dump(cache_json, c); return c


def make_gate(base, v2_traindev=None, include_pilot=False, work=None, log=print, dry=False):
    from eval.check_candidate import Gate
    g = Gate(os.path.join(CFG, "v2_test_exclusions.json")); n = {"v2_test_exclusions": {"sha256": len(g.sha), "ids": len(g.ids), "phash": len(g.ph)}}
    n["v2_sealed_identifiers"] = sealed_ids_into(g, v3guard.read_id_list(os.path.join(base, "config", "v2_sealed_exclusions.json")))
    reg = None
    if v2_traindev:
        reg = v2_traindev_registry(v2_traindev, os.path.join(work, "v2_traindev_registry.json"), log)
        g.ids.update(reg["ids"]); g.sha.update(reg["sha256"])
        if reg["phash"]:
            g.ph = np.vstack([g.ph, np.array([[c == "1" for c in p] for p in reg["phash"]], bool)])
        n["v2_traindev"] = {"images": reg["images"], "ids": len(reg["ids"])}
    elif not dry:
        raise ValueError("v2_traindev is required: V3 data must be checked against the V2 training/development images")
    if include_pilot:
        n["v3_pilot"] = pilot_ids_into(g, v3guard.read_id_list(os.path.join(base, "config", "v3_pilot_exclusions.json")))
    log(f"[gate] {json.dumps(n)}")
    return g, n, reg


# ------------------------------------------------------------------------------------------------------------ synthetic sources
class Synth:
    """Deterministic stand-ins for every external source (laptop tests only)."""
    VOCAB = ["dog", "car", "tree", "person", "chair", "boat", "house", "flower", "bicycle", "cup", "lamp", "horse", "bench", "kite"]

    def __init__(self, n_oi=700, n_of=900, n_cgl=120):
        self.n_oi, self.n_of, self.n_cgl = n_oi, n_of, n_cgl

    @staticmethod
    def _field(seed, w, h, smooth=6):
        from PIL import Image
        r = np.random.default_rng(seed); base = r.integers(0, 255, (smooth, smooth + 2, 3)).astype(np.uint8)
        img = np.asarray(Image.fromarray(base).resize((w, h), Image.BICUBIC)).astype(np.int16)
        return np.clip(img + r.integers(-6, 7, img.shape), 0, 255).astype(np.uint8)

    def oi_meta(self, split):
        info, by = {}, {}
        for i in range(self.n_oi):
            iid = f"{split[:2]}{i:05d}"
            info[iid] = {"ImageID": iid, "License": "https://creativecommons.org/licenses/by/2.0/", "Author": "synthetic",
                         "OriginalURL": f"https://farm.example/{i}/{9000 + i}_x.jpg", "OriginalLandingURL": "", "Title": f"synthetic {i}"}
            by[iid] = [{"ImageID": iid, "LabelName": f"/m/{k}", "MaskPath": f"{iid}_{k}.png", "_area": a}
                       for k, a in enumerate((0.03, 0.10, 0.25))]
        names = {f"/m/{k}": self.VOCAB[k] for k in range(3)}
        return info, by, names

    def labels(self, iid):
        i, V = int(iid[2:]), self.VOCAB; return sorted({V[i % 14], V[(i // 14) % 14], V[(i // 196 + 3) % 14]})

    def oi_image(self, iid):
        from PIL import Image
        i = int(iid[2:]); w, h = [(768, 576), (576, 768), (800, 600), (704, 528)][i % 4]
        q = [75, 85, 92][i % 3]; b = io.BytesIO(); Image.fromarray(self._field(seed_of("synth_oi", iid), w, h)).save(b, "JPEG", quality=q)
        return b.getvalue()

    def oi_mask(self, iid, ann, wh):
        w, h = wh; s = min(w, h); y0, x0 = (h - s) // 2, (w - s) // 2; m = np.zeros((h, w), np.uint8)
        r = np.sqrt(ann["_area"] * s * s / np.pi); yy, xx = np.mgrid[:h, :w]
        m[((yy - (y0 + s / 2)) ** 2 + (xx - (x0 + s / 2)) ** 2) <= r * r] = 255
        return m

    def ln(self, split):
        return {f"{split[:2]}{i:05d}": f"In this image we can see a {self.VOCAB[i % 14]} next to a {self.VOCAB[(i * 3) % 14]} on a sunny day, item {i}."
                for i in range(self.n_oi)}

    def of_index(self, split):
        rows = []; plan = [("fake", "z-image-turbo", 80), ("fake", "gpt-image-1.5", 80), ("fake", "flux.1-dev", 300), ("fake", "sdxl-turbo", 300),
                           ("fake", "reddit", 20), ("fake", "midjourney-7", 20), ("real", "laion", 260), ("real", "pexels", 260)]
        k = 0
        for lab, m, n in plan:
            for j in range(n):
                p = (f"a poster for a bakery sale {k}" if j % 25 == 0 else f"a photo of a {self.VOCAB[k % 14]} in a garden, view {k}")
                rows.append({"file": f"synthetic/{split}", "rg": 0, "pos": k, "label": lab, "model": m, "prompt": p, "row_id": f"{split[:2]}r{k:05d}"}); k += 1
        return rows

    def of_fetch(self, cands):
        from PIL import Image
        out = {}
        for c in cands:
            k = int(c["row_id"][3:]); b = io.BytesIO()
            if c["label"] == "fake":
                Image.fromarray(self._field(seed_of("synth_of", c["row_id"]), 1024, 1024)).save(b, "PNG")
            else:
                w, h = [(900, 600), (640, 800), (1024, 768)][k % 3]; im = Image.fromarray(self._field(seed_of("synth_of", c["row_id"]), w, h))
                im.save(b, "PNG") if k % 10 == 0 else im.save(b, "JPEG", quality=88)
            out[c["row_id"]] = ({"bytes": b.getvalue()}, _sha(b.getvalue()))
        return out

    def cgl_rows(self, n):
        for i in range(n):
            yield i, self._field(seed_of("synth_cgl", i), 500, 750, smooth=4)


# ------------------------------------------------------------------------------------------------------------ shared context
class _Ctx:
    def __init__(self, base, *, v2_traindev=None, local_cache="/content/cache_v3", dry=False, overrides=None, log=print, synth=None):
        if overrides and not dry:
            raise PermissionError("count overrides are allowed in dry (synthetic) runs only; the frozen rules apply otherwise")
        self.R = rules(); self.base = base; self.dry = dry; self.ov = overrides or {}; self.v2_traindev = v2_traindev
        self.meta = os.path.join(base, "cache_meta"); self.cache = local_cache; self._log = log; self.synth = synth or (Synth() if dry else None)
        os.makedirs(self.meta, exist_ok=True); os.makedirs(self.cache, exist_ok=True); self._oi = {}

    def log(self, *a):
        s = " ".join(map(str, a)); self._log(s)
        try:
            _append(os.path.join(self.out, "log.jsonl"), {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "msg": s[:2000]})
        except Exception:  # noqa: BLE001
            pass

    def timing(self, stage, seconds, gpu, **kw):
        _append(os.path.join(self.out, "timings.jsonl"), {"stage": stage, "seconds": round(seconds, 1), "gpu": gpu,
                                                          "t": time.strftime("%Y-%m-%dT%H:%M:%S"), **kw})

    # ---- Open Images
    def oi_meta(self, split):
        if split in self._oi:
            return self._oi[split]
        if self.dry:
            self._oi[split] = self.synth.oi_meta(split); return self._oi[split]
        V1 = v1(); U = self.oi_urls(split)
        rows = csv.DictReader(open(V1.fetch(U["images"], os.path.join(self.cache, f"oi_{split}_images.csv")), encoding="utf-8"))
        info = {r["ImageID"]: r for r in rows if r["License"].strip() == V1.CC_BY_20}
        by = {}
        for r in csv.DictReader(open(V1.fetch(U["seg"], os.path.join(self.cache, f"oi_{split}_seg.csv")), encoding="utf-8")):
            if r["ImageID"] in info:
                by.setdefault(r["ImageID"], []).append(r)
        names = {r["LabelName"]: r["DisplayName"] for r in csv.DictReader(open(V1.fetch(V1.OI_CLASSES, os.path.join(self.cache, "oi_classes.csv")), encoding="utf-8"))}
        self._oi[split] = (info, by, names); return self._oi[split]

    def oi_urls(self, split):
        V1 = v1(); T = v2d().OI_TEST
        return {"validation": {"images": V1.OI_IMAGES, "seg": V1.OI_SEG, "maskzip": V1.OI_MASKZIP, "img": V1.OI_IMG},
                "test": {"images": T["images"], "seg": T["seg"], "maskzip": T["maskzip"], "img": T["img"]}}[split]

    def coco_ids(self):
        if self.dry:
            return set()
        p = os.path.join(self.meta, "coco2017_flickr_ids.json")
        if os.path.exists(p):
            return set(json.load(open(p)))
        ids = v1().coco_flickr_ids(self.cache); _dump(p, sorted(ids)); return ids

    def oi_image(self, split, iid, img_dir):
        if self.dry:
            p = os.path.join(img_dir, f"{iid}.jpg")
            if not os.path.exists(p):
                _write(p, self.synth.oi_image(iid))
            return open(p, "rb").read()
        return open(v1().fetch(self.oi_urls(split)["img"].format(id=iid), os.path.join(img_dir, f"{iid}.jpg")), "rb").read()

    def prefetch(self, split, iids, img_dir, workers=16):
        if self.dry:
            return
        from concurrent.futures import ThreadPoolExecutor
        V1 = v1(); U = self.oi_urls(split)

        def one(i):
            try:
                V1.fetch(U["img"].format(id=i), os.path.join(img_dir, f"{i}.jpg"))
            except Exception:  # noqa: BLE001
                pass
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(one, iids))

    def oi_masks(self, split, iid, anns, wh):
        """Native-size masks of every annotation of an image (generator)."""
        from PIL import Image
        if self.dry:
            for a in anns:
                yield a, self.synth.oi_mask(iid, a, wh)
            return
        import zipfile
        c = iid[0]; zp = v1().fetch(self.oi_urls(split)["maskzip"].format(c=c), os.path.join(self.cache, f"masks_{split}", f"{split}-masks-{c}.zip"))
        with zipfile.ZipFile(zp) as z:
            for a in anns:
                try:
                    with Image.open(io.BytesIO(z.read(a["MaskPath"]))) as mi:
                        yield a, (np.asarray(mi.convert("L").resize(wh, Image.NEAREST)) > 0).astype(np.uint8) * 255
                except KeyError:
                    continue

    def ln(self, split):
        if self.dry:
            return self.synth.ln(split)
        p = os.path.join(self.meta, f"ln_{split}_captions.json")
        if os.path.exists(p):
            return json.load(open(p, encoding="utf-8"))
        import urllib.request
        caps, n = {}, 0; t0 = time.time()
        req = urllib.request.Request(LN_URL.format(split=split), headers={"User-Agent": "research-client"})
        with urllib.request.urlopen(req, timeout=600) as r:
            for line in r:
                n += 1
                if not line.strip():
                    continue
                d = json.loads(line); caps.setdefault(str(d["image_id"]), d.get("caption") or "")
                if n % 20000 == 0:
                    self.log(f"[ln {split}] {n} narratives read")
        _dump(p, caps); self.log(f"[ln {split}] {len(caps)} captions from {n} narratives in {round(time.time() - t0)} s (traces discarded)")
        return caps

    def oi_select(self, split, n, salt, tag, gate, src_jsonl, img_dir, mask_dir=None, strata_cycle=None):
        """Append-only, hash-ordered source selection (rules.open_images). strata_cycle=None: no mask needed."""
        from PIL import Image
        prev = [s for s in _jsonl(src_jsonl) if s["tag"] == tag]
        if len(prev) >= n:
            return prev
        info, by, names = self.oi_meta(split); coco = self.coco_ids(); V1 = v1() if not self.dry else None
        S = self.R["open_images"]["strata"]; chosen = list(prev); have = {s["image_id"] for s in _jsonl(src_jsonl)}
        rej = {}
        cands = [i for i in sorted(by, key=lambda i: rank(salt, i)) if i not in have]
        for k in range(0, len(cands), 64):
            if len(chosen) >= n:
                break
            batch = cands[k:k + 64]; self.prefetch(split, batch, img_dir)
            for iid in batch:
                if len(chosen) >= n:
                    break
                r = info[iid]
                if not self.dry and V1.flickr_id(r["OriginalURL"]) in coco:
                    rej["coco"] = rej.get("coco", 0) + 1; continue
                try:
                    b = self.oi_image(split, iid, img_dir); fi = file_info(b)
                except Exception:  # noqa: BLE001
                    rej["download"] = rej.get("download", 0) + 1; continue
                w, h = fi["orig_size"]
                if min(w, h) < self.R["open_images"]["min_side"]:
                    rej["small"] = rej.get("small", 0) + 1; continue
                if fi["orig_format"] != "JPEG" or fi["orig_mode"] != "RGB":
                    rej["not_rgb_jpeg"] = rej.get("not_rgb_jpeg", 0) + 1; continue
                if fi["exif_orientation"] not in (None, 1):
                    rej["exif_orientation"] = rej.get("exif_orientation", 0) + 1; continue
                rgb512 = normalise(Image.open(io.BytesIO(b)))
                st = mask = best = None
                if strata_cycle:
                    st = strata_cycle[len(chosen) % len(strata_cycle)]; lo, hi = S[st]
                    s_ = min(w, h); y0, x0 = (h - s_) // 2, (w - s_) // 2
                    for a, mf in self.oi_masks(split, iid, by[iid], (w, h)):
                        sq = np.zeros_like(mf); sq[y0:y0 + s_, x0:x0 + s_] = mf[y0:y0 + s_, x0:x0 + s_]
                        fr = float((sq[y0:y0 + s_, x0:x0 + s_] > 0).mean())
                        if lo <= fr < hi and (best is None or abs(fr - (lo + hi) / 2) < abs(best[1] - (lo + hi) / 2)):
                            best = (a, fr, sq)
                    if best is None:
                        rej[f"no_mask_{st}"] = rej.get(f"no_mask_{st}", 0) + 1; continue
                ok, why = gate.check(rgb=rgb512, source_id=f"openimages:{iid}", source_dataset=f"openimages_{split}", register=True)
                if not ok:
                    rej[why] = rej.get(why, 0) + 1; continue
                rec = {"group": f"oi:{iid}", "image_id": iid, "split": split, "tag": tag, "licence": r["License"], "author": r.get("Author"),
                       "original_url": r.get("OriginalURL"), "landing_url": r.get("OriginalLandingURL"), "title": r.get("Title"),
                       "image_labels": self.synth.labels(iid) if self.dry else sorted({names.get(x["LabelName"], x["LabelName"]) for x in by[iid]}),
                       "orig_file": f"{iid}.jpg", "orig_sha256": _sha(b), "orig_size": [w, h], "jpeg_quality": fi["jpeg_quality"],
                       "phash": bits_str(phash_bits(rgb512)), "dry_run_fake": self.dry}
                if best is not None:
                    a, fr, sq = best; mrel = f"{iid}_mask.png"; _write(os.path.join(mask_dir, mrel), png_bytes(np.dstack([sq] * 3)))
                    rec.update({"stratum": st, "mask_area_square": round(fr, 5), "mask_label": (self.synth.VOCAB[int(a['LabelName'][3:])] if self.dry
                                else names.get(a["LabelName"], a["LabelName"])), "mask_file": mrel})
                _append(src_jsonl, rec); chosen.append(rec)
        _dump(os.path.join(os.path.dirname(src_jsonl), f"selection_stats_{tag}.json"), {"tag": tag, "requested": n, "selected": len(chosen), "rejected": rej})
        self.log(f"[sources {tag}] {len(chosen)}/{n}; rejected {rej}")
        if len(chosen) < n:
            raise RuntimeError(f"SHORTFALL {tag}: {len(chosen)} of {n} sources (pool exhausted); reported, not padded")
        return chosen

    def src_bytes(self, s, img_dir):
        return open(os.path.join(img_dir, s["orig_file"]), "rb").read()

    def src_mask(self, s, mask_dir):
        from PIL import Image
        return np.asarray(Image.open(os.path.join(mask_dir, s["mask_file"])).convert("L"))

    # ---- prompts
    def assign_full_ai(self, sources, gens, per_gen, salt, caps, used_prompts, out_jsonl, gate):
        """Generator and prompt per source (rules.prompts); append-only. Returns the assignment rows."""
        prev = _jsonl(out_jsonl)
        if len(prev) >= per_gen * len(gens):
            return prev
        done = {a["group"] for a in prev}; rows = list(prev); cnt = {g: sum(a["generator"] == g for a in prev) for g in gens}
        own = {f"v3prompt:{a['prompt_hash']}" for a in prev}
        banned = {i for i in gate.ids if i.startswith("v3prompt:")} - own          # prompts of the OTHER set (the sealed pilot)
        used = set(used_prompts) | {a["prompt_hash"] for a in prev if a["prompt_type"] == "caption"}; rej = 0
        order = sorted([s for s in sources if s["group"] not in done], key=lambda s: rank(salt, s["group"]))
        for s in order:
            open_g = [g for g in gens if cnt[g] < per_gen]
            if not open_g:
                break
            g = min(open_g, key=lambda x: (cnt[x], gens.index(x)))
            want = "label" if cnt[g] % 2 == 0 else "caption"
            p = label_prompt(s["image_labels"]) if want == "label" else caption_prompt(caps.get(s["image_id"]))
            # captions unique within the set; label prompts may repeat (V1); nothing shared with the other set. A source whose planned
            # prompt is not allowed is skipped (the next source takes the slot), so every generator keeps an exact 50/50 type balance.
            if not p or f"v3prompt:{prompt_hash(p)}" in banned or (want == "caption" and prompt_hash(p) in used):
                rej += 1; continue
            pick = (want, p)
            typ, p = pick; ph = prompt_hash(p); gate.ids.add(f"v3prompt:{ph}")
            if typ == "caption":
                used.add(ph)
            a = {"group": s["group"], "image_id": s["image_id"], "generator": g, "prompt_type": typ, "prompt": p,
                 "prompt_hash": ph, "seed": seed_of(self.R["salts"]["dev_seed" if self.kind == "dev" else "pilot_seed"], s["group"], g),
                 "gen_size": bucket(s["orig_size"], self.R)}
            _append(out_jsonl, a); rows.append(a); cnt[g] += 1
        self.log(f"[assign] {cnt}; sources skipped (planned prompt missing, shared with the other set, or a duplicate caption) {rej}")
        if any(cnt[g] < per_gen for g in gens):
            raise RuntimeError(f"SHORTFALL in prompt assignment {cnt} (need {per_gen} each): more sources are needed")
        return rows

    # ---- generators
    def gen_spec(self, key):
        return self.R["generators"][key]

    def load_gen(self, key):
        if self.dry:
            return None
        import torch
        G = self.gen_spec(key); tok = os.environ.get("HF_TOKEN"); kw = {"revision": G["revision"], "token": tok}
        if key == "sdxl":
            from diffusers import StableDiffusionXLPipeline
            return StableDiffusionXLPipeline.from_pretrained(G["repo"], torch_dtype=torch.float16, variant="fp16", add_watermarker=False, **kw).to("cuda")
        if key == "playground_v25":
            from diffusers import DiffusionPipeline
            return DiffusionPipeline.from_pretrained(G["repo"], torch_dtype=torch.float16, variant="fp16", add_watermarker=False, **kw).to("cuda")
        if key == "pixart_sigma":
            from diffusers import PixArtSigmaPipeline
            return PixArtSigmaPipeline.from_pretrained(G["repo"], torch_dtype=torch.float16, **kw).to("cuda")
        if key == "sd35_medium":
            from diffusers import StableDiffusion3Pipeline
            return StableDiffusion3Pipeline.from_pretrained(G["repo"], torch_dtype=torch.bfloat16, **kw).to("cuda")
        if key == "flux_schnell":
            from diffusers import FluxPipeline
            p = FluxPipeline.from_pretrained(G["repo"], torch_dtype=torch.bfloat16, **kw)
            p.transformer.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16)
            p.enable_model_cpu_offload(); return p
        raise ValueError(key)

    def run_gen(self, pipe, key, prompt, seed, wh):
        w, h = int(wh[0]), int(wh[1])
        if self.dry:
            return Synth._field(seed, w, h, smooth=5)
        import torch
        G = self.gen_spec(key); kw = dict(prompt=prompt, width=w, height=h, num_inference_steps=G["steps"], guidance_scale=G["guidance"],
                                         generator=torch.Generator("cpu").manual_seed(int(seed)))
        if key == "flux_schnell":
            kw["max_sequence_length"] = 256
        return np.asarray(pipe(**kw).images[0].convert("RGB"))

    def load_editor(self, key):
        return v1()._pipe(key, self.dry)

    def inpaint_native(self, key, pipe, src_rgb, mask_full, prompt, seed):
        """Inpaint the centre square at the editor's working size, resize the output back to native and composite it with V1's
        feathered alpha; outside the square the stored pixels are unchanged. None = black (safety-checker) output."""
        import cv2
        V1 = v1(); h, w = src_rgb.shape[:2]; s = min(h, w); y, x = (h - s) // 2, (w - s) // 2
        sq, msq = src_rgb[y:y + s, x:x + s], mask_full[y:y + s, x:x + s]; ws = int(self.R["editors"][key]["work_size"])
        im = cv2.resize(sq, (ws, ws), interpolation=cv2.INTER_AREA if s > ws else cv2.INTER_CUBIC)
        mk = cv2.resize(msq, (ws, ws), interpolation=cv2.INTER_NEAREST)
        if self.dry:
            g = cv2.GaussianBlur(cv2.inpaint(im, (mk >= 128).astype(np.uint8), 5, cv2.INPAINT_TELEA), (0, 0), 0.6)
        else:
            import torch
            from PIL import Image
            kw = dict(prompt=prompt, image=Image.fromarray(im), mask_image=Image.fromarray(mk), num_inference_steps=V1.GEN["steps"],
                      guidance_scale=V1.GEN["guidance"], generator=torch.Generator("cuda").manual_seed(int(seed)), height=ws, width=ws)
            if key == "sdxl":
                kw["strength"] = V1.GEN["sdxl_strength"]
            r = np.asarray(pipe(**kw).images[0].convert("RGB"))
            g = r if r.shape[:2] == (ws, ws) else cv2.resize(r, (ws, ws), interpolation=cv2.INTER_AREA)
        if g.max() < 8:
            return None
        gs = cv2.resize(g, (s, s), interpolation=cv2.INTER_CUBIC if s > ws else cv2.INTER_AREA)
        out = src_rgb.copy(); out[y:y + s, x:x + s] = V1.composite(gs, sq, msq)
        return out

    def _partial_one(self, pipe, ed, s, cell, store, img_dir, mask_dir, seed_key, ids, extra=None):
        b = self.src_bytes(s, img_dir); rgb = decode_rgb(b); m = self.src_mask(s, mask_dir); prompt = f"a photo of a {s['mask_label'].lower()}"
        seed = seed_of(self.R["salts"][seed_key], s["group"], ed); out = self.inpaint_native(ed, pipe, rgb, m, prompt, seed); retry = False
        if out is None:
            seed += 1; retry = True; out = self.inpaint_native(ed, pipe, rgb, m, prompt, seed)
        if out is None:
            _append(os.path.join(self.out, "black_outputs.jsonl"), {"group": s["group"], "editor": ed, "cell": cell}); return None
        ob, ext = encode_like_source(out, b, resize=False); E = self.R["editors"][ed]
        return store.put(f"{cell}/{s['group']}", cell, ob, ext, {"domain": "photo", "group": s["group"], "subgroup": ed, "editor": f"{ed}-inpaint",
                         "model": E["repo"], "revision": E["revision"], "prompt": prompt, "seed": seed, "black_retry": retry, "stratum": s["stratum"],
                         "mask_area_square": s["mask_area_square"], "history_source": s["group"], "ai_involved": 1, "manipulation": 0,
                         "ids": ids, "dry_run_fake": self.dry, **(extra or {})}, mask=m)

    @staticmethod
    def editor_plan(sources, salt, editors):
        """Editor per source, balanced WITHIN each mask stratum (rank order, alternating editors)."""
        plan = {}
        for st in sorted({x["stratum"] for x in sources}):
            for i, x in enumerate(sorted([x for x in sources if x["stratum"] == st], key=lambda x: rank(salt, "editor", x["group"]))):
                plan[x["group"]] = editors[i % len(editors)]
        return plan

    @staticmethod
    def free():
        v2d().free()

    # ---- OpenFake
    def of_index(self, split):
        if self.dry:
            return self.synth.of_index(split)
        p = os.path.join(self.meta, f"openfake_core_{split}_index.json")
        if os.path.exists(p):
            return json.load(open(p, encoding="utf-8"))
        idx = v2d().openfake_index(split, "core", log=self.log); _dump(p, idx); return idx

    def of_fetch(self, cands):
        if self.dry:
            return self.synth.of_fetch(cands)
        return v2d().openfake_fetch(cands)

    @staticmethod
    def of_bytes(x):
        if isinstance(x, dict):
            return x.get("bytes")
        if isinstance(x, (bytes, bytearray)):
            return bytes(x)
        b = io.BytesIO(); x.save(b, format=x.format or "PNG"); return b.getvalue()

    def access(self, keys, required, editors=()):
        """Licence/revision/access check BEFORE any GPU work: model_info (revision, gating, licence) and a download of the repository's
        model_index.json with the owner's token (fails with 401/403 when a gated licence has not been accepted)."""
        rep = {}
        specs = [(k, self.gen_spec(k)) for k in keys] + [(f"editor:{e}", self.R["editors"][e]) for e in editors]
        if "kandinsky" in editors:
            P = v1().MODELS["kandinsky_prior"]; specs.append(("editor:kandinsky_prior", {"repo": P[0], "revision": P[1]}))
        for k, G in specs:
            if self.dry:
                rep[k] = {"repo": G["repo"], "revision_ok": True, "access": True, "gated": False, "licence": G.get("licence"), "dry": True}; continue
            from huggingface_hub import HfApi, hf_hub_download
            tok = os.environ.get("HF_TOKEN"); e = {"repo": G["repo"], "revision": G["revision"]}
            try:
                mi = HfApi().model_info(G["repo"], revision=G["revision"], token=tok); cd = mi.card_data or {}
                e.update({"revision_ok": mi.sha == G["revision"], "gated": mi.gated,
                          "licence": (cd.get("license_name") or cd.get("license")) if hasattr(cd, "get") else None})
            except Exception as ex:  # noqa: BLE001
                e.update({"revision_ok": False, "error": f"{type(ex).__name__}: {str(ex)[:200]}"})
            try:
                hf_hub_download(G["repo"], "model_index.json", revision=G["revision"], token=tok, cache_dir=os.path.join(self.cache, "hf_probe")); e["access"] = True
            except Exception as ex:  # noqa: BLE001
                e["access"] = False; e["access_error"] = f"{type(ex).__name__}"[:80]
            if "licence" in G and e.get("licence") and str(G["licence"]) not in str(e["licence"]):
                e["licence_note"] = f"rules say {G['licence']}"
            rep[k] = e
        missing = [k for k in required if not (rep[k].get("access") and rep[k].get("revision_ok"))]
        _dump(os.path.join(self.out, "access_report.json"), {"checked": time.strftime("%Y-%m-%dT%H:%M:%S"), "models": rep, "required_missing": missing})
        for k, e in rep.items():
            self.log(f"[access] {k:24s} {e['repo']:52s} revision {'ok' if e.get('revision_ok') else 'NOT OK'}  access "
                     f"{'ok' if e.get('access') else 'NO'}  gated {e.get('gated')}  licence {e.get('licence')}")
        if missing:
            raise PermissionError(f"no access to required models {missing}: accept their licence on Hugging Face with the account of HF_TOKEN")
        return rep


# ------------------------------------------------------------------------------------------------------------ pilot
class Pilot(_Ctx):
    kind = "pilot"

    def __init__(self, base, **kw):
        super().__init__(base, **kw)
        self.dir = os.path.join(base, PILOT_DIR)
        if os.path.exists(os.path.join(self.dir, "PILOT_SEALED.json")):
            raise PermissionError("the V3 pilot is SEALED: it is not reopened or extended before the V3 freeze (Day 7 scorer only)")
        self.approval = require("pilot_design", "dataset_rules")
        self.design = json.load(open(os.path.join(CFG, "v3_pilot_design.json"), encoding="utf-8"))
        assert {c["cell"]: c["n"] for c in self.design["cells"]} == {c: sum(v.values()) for c, v in PILOT_PLAN.items()}, "PILOT_PLAN != design"
        self.out = os.path.join(self.dir, "work"); os.makedirs(self.out, exist_ok=True)
        self.store = Store(os.path.join(self.dir, "store"), allow_pilot=True)
        self.img_dir = os.path.join(self.out, "oi_test_images"); self.mask_dir = os.path.join(self.out, "oi_test_masks")
        self.src = os.path.join(self.out, "sources.jsonl")
        self.gate, self.gate_counts, self.v2reg = make_gate(base, self.v2_traindev, False, self.out, self.log, self.dry)
        self._register_own()

    def _register_own(self):
        """On resume: earlier accepted pilot sources/images keep de-duplicating."""
        for s in _jsonl(self.src):
            self.gate.add(phash=np.array([c == "1" for c in s["phash"]]), source_id=f"openimages:{s['image_id']}")
        for r in self.store.rows.values():
            self.gate.add(phash=np.array([c == "1" for c in r["phash"]]), sha256=r["orig_sha256"])
            for i in r.get("ids", []):
                self.gate.ids.add(i)
        for a in _jsonl(os.path.join(self.out, "pf_assign.jsonl")):
            self.gate.ids.add(f"v3prompt:{a['prompt_hash']}")

    def access(self):
        return super().access(["sdxl", "flux_schnell"], ["sdxl", "flux_schnell", "editor:sdxl", "editor:kandinsky", "editor:kandinsky_prior"],
                              editors=("sdxl", "kandinsky"))

    def _of_cands(self, idx, sub, models):
        D = v2d()
        return sorted([c for c in idx if c["label"] == "fake" and c["model"] in models and D.prompt_domain(c["prompt"]) == "photo"],
                      key=lambda c: rank(self.R["salts"]["openfake_rank"], "PF_unseen", sub, c["row_id"]))

    def audit_openfake(self):
        """Metadata only (no image): eligible PF_unseen candidates per generator after the V2 sealed / training prompt and row-id
        exclusions. A shortfall stops the build here."""
        D = v2d(); idx = self.of_index("test"); rep = {}
        for sub, models in self.R["pilot"]["openfake"]["models"].items():
            c = self._of_cands(idx, sub, models)
            ok = [x for x in c if f"ofprompt:{D._prompt_hash(x['prompt'], x['row_id'])}" not in self.gate.ids and f"openfake:{x['row_id']}" not in self.gate.ids]
            rep[sub] = {"strict_photo_candidates": len(c), "after_exclusions": len(ok), "unique_prompts": len({D._prompt_hash(x["prompt"], x["row_id"]) for x in ok}),
                        "needed": PILOT_PLAN["PF_unseen"][sub]}
        _dump(os.path.join(self.out, "openfake_audit.json"), rep)
        for k, v in rep.items():
            self.log(f"[openfake audit] {k}: {v}")
        short = {k: v for k, v in rep.items() if v["unique_prompts"] < v["needed"]}
        if short:
            raise RuntimeError(f"PF_unseen SHORTFALL {short}: stop; the replacement generator needs the owner's approval")
        return rep

    def sources(self):
        t0 = time.time(); salt = self.R["salts"]["pilot_sources"]
        pp = self.oi_select("test", PILOT_PLAN["PP"]["sdxl"] + PILOT_PLAN["PP"]["kandinsky"], salt + "|PP", "PP", self.gate, self.src, self.img_dir,
                            self.mask_dir, strata_cycle=["medium", "large"])
        pa = self.oi_select("test", PILOT_PLAN["PA"]["authentic"], salt + "|PA", "PA", self.gate, self.src, self.img_dir)
        pf = self.oi_select("test", int(1.1 * sum(PILOT_PLAN["PF_seen"].values())), salt + "|PF", "PF", self.gate, self.src, self.img_dir)
        self.timing("pilot_sources", time.time() - t0, False)
        return {"PP": len(pp), "PA": len(pa), "PF_prompt_sources": len(pf)}

    def prompts_and_pa(self):
        caps = self.ln("test"); n_pf = int(1.1 * sum(PILOT_PLAN["PF_seen"].values()))
        for attempt in range(4):                 # top-up: more prompt sources if skipped sources left a slot open
            S = _jsonl(self.src); pf = [s for s in S if s["tag"] == "PF"]
            try:
                self.assign = self.assign_full_ai(pf, ["sdxl", "flux_schnell"], PILOT_PLAN["PF_seen"]["sdxl"], self.R["salts"]["pilot_assign"], caps, set(),
                                                  os.path.join(self.out, "pf_assign.jsonl"), self.gate)
                break
            except RuntimeError:
                if attempt == 3:
                    raise
                n_pf += 30; self.oi_select("test", n_pf, self.R["salts"]["pilot_sources"] + "|PF", "PF", self.gate, self.src, self.img_dir)
        S = _jsonl(self.src)
        for s in [s for s in S if s["tag"] == "PA"]:
            self.store.put(f"PA/{s['group']}", "PA", self.src_bytes(s, self.img_dir), "jpg",
                           {"domain": "photo", "group": s["group"], "subgroup": "authentic", "source": "openimages_test", "licence": s["licence"],
                            "ai_involved": 0, "manipulation": 0, "generator": None, "ids": [f"openimages:{s['image_id']}"], "dry_run_fake": self.dry})
        self.log(f"[PA] {self.store.count('PA')}/120")
        return {"PF_assigned": len(self.assign), "PA": self.store.count("PA")}

    def graphic_sources(self):
        """CGL test designs (V2 human_graphics; V2 sealed graphics excluded by id): GH = first 30, GM sources = next 30."""
        D = v2d(); W2 = D.Writer(os.path.join(self.out, "graphic"))
        if W2.count("G_src") < 60:
            if self.dry:
                for i, rgb in self.synth.cgl_rows(80):
                    if W2.count("G_src") >= 60:
                        break
                    rgb5 = normalise(rgb); ok, _ = self.gate.check(rgb=rgb5, source_id=f"cgl:syn{i}", source_dataset="cgl", register=True)
                    if ok and not W2.has(f"G_src/cgl_syn{i}.png"):
                        W2.put(f"G_src/cgl_syn{i}.png", rgb5, {"cell": "G_src", "domain": "graphic", "group": f"cgl:syn{i}", "source": "cgl",
                                                               "native_size": [500, 750], "ai_involved": 0, "manipulation": 0, "generator": None})
            else:
                D.human_graphics(W2, self.gate, "G_src", 60, [("cgl", "test")], D._split_rule("test"), "v3pilot", log=self.log)
        rows = sorted([r for r in W2.rows.values() if r["cell"] == "G_src"], key=lambda r: r["file"])
        if len(rows) < 60:
            raise RuntimeError(f"SHORTFALL graphics: {len(rows)} of 60 CGL test designs")
        for r in rows[:30]:
            self.store.put(f"GH/{r['group']}", "GH", open(os.path.join(W2.out, r["file"]), "rb").read(), "png",
                           {"domain": "graphic", "group": r["group"], "subgroup": "cgl", "source": "cgl_test", "native_size": r.get("native_size"),
                            "ai_involved": 0, "manipulation": 0, "generator": None, "ids": [r["group"]], "dry_run_fake": self.dry})
        self.W2, self.gm_src = W2, rows[30:60]
        return {"GH": self.store.count("GH"), "GM_sources": len(self.gm_src)}

    def gpu(self):
        """PF_seen (SDXL, FLUX.1-schnell), PP (SDXL-inpaint, Kandinsky), GM (SDXL-inpaint in designs). Resumable per image."""
        D = v2d(); S = {s["group"]: s for s in _jsonl(self.src)}; A = _jsonl(os.path.join(self.out, "pf_assign.jsonl"))
        if not hasattr(self, "W2"):
            self.graphic_sources()
        for g in ("sdxl", "flux_schnell"):
            todo = [a for a in A if a["generator"] == g and not self.store.has(f"PF_seen/{a['group']}")]
            if not todo:
                continue
            t0 = time.time(); pipe = self.load_gen(g); tl = time.time() - t0; t1 = time.time()
            for a in todo:
                s = S[a["group"]]; b = self.src_bytes(s, self.img_dir); img = self.run_gen(pipe, g, a["prompt"], a["seed"], a["gen_size"])
                ob, ext = encode_like_source(img, b); rgb5 = normalise(decode_rgb(ob))
                ok, why = self.gate.check(rgb=rgb5, register=True)
                if not ok:
                    self.log(f"[PF_seen] {a['group']} rejected by gate: {why}"); continue
                G = self.gen_spec(g)
                self.store.put(f"PF_seen/{a['group']}", "PF_seen", ob, ext, {"domain": "photo", "group": a["group"], "subgroup": g, "generator": g,
                               "model": G["repo"], "revision": G["revision"], "prompt": a["prompt"], "prompt_type": a["prompt_type"], "prompt_hash": a["prompt_hash"],
                               "seed": a["seed"], "gen_size": a["gen_size"], "history_source": a["group"], "ai_involved": 1, "manipulation": 0,
                               "ids": [f"openimages:{s['image_id']}", f"v3prompt:{a['prompt_hash']}"], "dry_run_fake": self.dry}, raw=img)
            self.timing(f"pilot_PF_seen_{g}", time.time() - t1, True, n=len(todo), load_s=round(tl, 1)); pipe = None; self.free()
        pp = sorted([s for s in S.values() if s["tag"] == "PP"], key=lambda s: rank(self.R["salts"]["pilot_assign"], "PP", s["group"]))
        plan = self.editor_plan(pp, self.R["salts"]["pilot_assign"], ("sdxl", "kandinsky"))
        for ed in ("sdxl", "kandinsky"):
            todo = [s for s in pp if plan[s["group"]] == ed and not self.store.has(f"PP/{s['group']}")]
            gm_todo = ed == "sdxl" and self.store.count("GM") < 30
            if not todo and not gm_todo:
                continue
            t0 = time.time(); pipe = self.load_editor(ed) if todo else None; tl = time.time() - t0; t1 = time.time()
            for s in todo:
                self._partial_one(pipe, ed, s, "PP", self.store, self.img_dir, self.mask_dir, "pilot_seed",
                                  ids=[f"openimages:{s['image_id']}"], extra={"source": "openimages_test"})
            if gm_todo:
                pipe = None; self.free()            # V2 mixed_inpaint loads its own SDXL-inpaint pipeline
                D.mixed_inpaint(self.W2, "GM", self.gm_src, self.W2.out, 30, ["medium", "large"], "sdxl", self.dry, self.log)
                for r in sorted([r for r in self.W2.rows.values() if r["cell"] == "GM"], key=lambda r: r["file"]):
                    from PIL import Image
                    m = np.asarray(Image.open(os.path.join(self.W2.out, r["mask_file"])).convert("L"))
                    self.store.put(f"GM/{r['group']}", "GM", open(os.path.join(self.W2.out, r["file"]), "rb").read(), "png",
                                   {"domain": "graphic", "group": r["group"], "subgroup": "sdxl-inpaint", "editor": "sdxl-inpaint", "source": "cgl_test",
                                    "stratum": r.get("stratum"), "ai_involved": 1, "manipulation": 0, "ids": [r["group"]], "dry_run_fake": self.dry}, mask=m)
            self.timing(f"pilot_inpaint_{ed}", time.time() - t1, True, n=len(todo) + (30 if gm_todo else 0), load_s=round(tl, 1)); pipe = None; self.free()
        c = {k: self.store.count(k) for k in ("PF_seen", "PP", "GM")}; self.log(f"[pilot gpu] {c}")
        return c

    def pf_unseen(self):
        D = v2d(); idx = self.of_index("test"); short = {}
        for sub, models in self.R["pilot"]["openfake"]["models"].items():
            need = PILOT_PLAN["PF_unseen"][sub] - self.store.count("PF_unseen", subgroup=sub); pos = 0; cands = self._of_cands(idx, sub, models)
            while need > 0 and pos < len(cands):
                batch = cands[pos:pos + max(2 * need, 16)]; pos += len(batch); todo = []
                for c in batch:
                    ph = D._prompt_hash(c["prompt"], c["row_id"])
                    if self.store.has(f"PF_unseen/{c['row_id']}") or f"ofprompt:{ph}" in self.gate.ids or f"openfake:{c['row_id']}" in self.gate.ids:
                        continue
                    todo.append((c, ph))
                imgs = self.of_fetch([c for c, _ in todo]) if todo else {}
                for c, ph in todo:
                    if need <= 0:
                        break
                    if f"ofprompt:{ph}" in self.gate.ids:
                        continue
                    try:
                        b = self.of_bytes(imgs[c["row_id"]][0]); rgb5 = normalise(decode_rgb(b)); fi = file_info(b)
                    except Exception:  # noqa: BLE001
                        continue
                    ok, why = self.gate.check(rgb=rgb5, source_id=f"ofprompt:{ph}", source_dataset="openfake", register=True)
                    if not ok:
                        continue
                    self.gate.ids.add(f"openfake:{c['row_id']}")
                    self.store.put(f"PF_unseen/{c['row_id']}", "PF_unseen", b, {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}.get(fi["orig_format"], "bin"),
                                   {"domain": "photo", "group": f"ofprompt:{ph}", "subgroup": sub, "generator": c["model"], "row_id": c["row_id"],
                                    "prompt_hash": ph, "prompt": c["prompt"], "source": "openfake_core_test", "ai_involved": 1, "manipulation": 0,
                                    "openfake_image_sha256": imgs[c["row_id"]][1], "ids": [f"ofprompt:{ph}", f"openfake:{c['row_id']}"], "dry_run_fake": self.dry})
                    need -= 1
            if need > 0:
                short[sub] = need
        self.log(f"[PF_unseen] {self.store.count('PF_unseen')}/60; shortfall {short or 'none'}")
        if short:
            raise RuntimeError(f"PF_unseen SHORTFALL {short}: not sealed; the owner decides the replacement")
        return self.store.count("PF_unseen")

    def verify(self):
        cnt = {}
        for r in self.store.rows.values():
            cnt.setdefault(r["cell"], {}); cnt[r["cell"]][r["subgroup"]] = cnt[r["cell"]].get(r["subgroup"], 0) + 1
        problems = []
        for cell, subs in PILOT_PLAN.items():
            for sg, n in subs.items():
                if cnt.get(cell, {}).get(sg, 0) != n:
                    problems.append(f"{cell}/{sg}: {cnt.get(cell, {}).get(sg, 0)} != {n}")
        for ed in ("sdxl", "kandinsky"):
            for st in ("medium", "large"):
                k = sum(r["cell"] == "PP" and r["subgroup"] == ed and r["stratum"] == st for r in self.store.rows.values())
                if k != 15:
                    problems.append(f"PP/{ed}/{st}: {k} != 15")
        keys = [r["orig_sha256"] for r in self.store.rows.values()]
        if len(set(keys)) != len(keys):
            problems.append("duplicate files inside the pilot")
        groups = {}
        for r in self.store.rows.values():
            groups.setdefault(r["group"], set()).add(r["cell"])
        if any(len(v) > 1 for v in groups.values()):
            problems.append("a source group appears in two pilot cells")
        fam = [r for r in self.store.rows.values() if r["cell"] == "PF_unseen" and not unseen_family(r["generator"])]
        if fam:
            problems.append("PF_unseen row outside the unseen families")
        return {"counts": cnt, "total": len(self.store.rows), "problems": problems, "pass": not problems}

    def seal(self, package_sha=None):
        v = self.verify()
        if not v["pass"]:
            raise RuntimeError(f"pilot NOT sealed: {v['problems']}")
        S = _jsonl(self.src); rows = list(self.store.rows.values())
        ids = set()
        for r in rows:
            ids.update(r.get("ids", []))
        ids.update(f"openimages:{s['image_id']}" for s in S)                         # every Open Images test source the pilot used
        A = _jsonl(os.path.join(self.out, "pf_assign.jsonl"))
        excl = {"sealed": True, "sealed_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "manifest_sha256": file_sha(self.store.mp),
                "sha256": sorted({r["orig_sha256"] for r in rows} | {r["norm_sha256"] for r in rows} | {s["orig_sha256"] for s in S}),
                "source_ids": sorted(ids), "prompt_ids": sorted({f"v3prompt:{a['prompt_hash']}" for a in A} | {i for i in ids if i.startswith("ofprompt:")}),
                "phash": sorted({r["phash"] for r in rows} | {s["phash"] for s in S}),
                "unseen_families": sorted({unseen_family(r.get("generator") or r.get("editor") or "") for r in rows} - {None} | {"kandinsky"}),
                "note": "identifiers only (no image, no score); for excluding the pilot from V3 development data"}
        indep0 = pilot_independence(excl, self.base, self.v2reg)          # before anything is written: a failure leaves the pilot unsealed
        if not indep0["pass"]:
            raise RuntimeError(f"pilot NOT sealed: independence check failed {indep0['counts']}")
        ep = os.path.join(self.base, "config", "v3_pilot_exclusions.json"); _dump(ep, excl)
        tim = _jsonl(os.path.join(self.out, "timings.jsonl")); gpu_s = sum(t["seconds"] + t.get("load_s", 0) for t in tim if t["gpu"])
        size = sum(os.path.getsize(os.path.join(r_, f)) for r_, _, fs in os.walk(self.dir) for f in fs)
        pub = os.path.join(self.base, "day2_pilot_public"); os.makedirs(pub, exist_ok=True)      # counts only: no image, no identifier
        import shutil
        for f in ["access_report.json", "openfake_audit.json", "timings.jsonl"] + [f"selection_stats_{t}.json" for t in ("PP", "PA", "PF")]:
            if os.path.exists(os.path.join(self.out, f)):
                shutil.copy(os.path.join(self.out, f), pub)
        marker = {"sealed_at": excl["sealed_at"], "manifest_sha256": excl["manifest_sha256"], "images": len(rows), "package_sha256": package_sha,
                  "approvals": self.approval, "rule": "not opened before the V3 freeze; Day-7 scorer only"}
        _dump(os.path.join(self.dir, "PILOT_SEALED.json"), marker)
        rec = {"pilot_sealed": True, "independence": indep0, **{k: marker[k] for k in ("sealed_at", "manifest_sha256", "images", "package_sha256", "approvals")},
               "counts": v["counts"], "exclusions_file_sha256": file_sha(ep), "exclusion_counts": {k: len(excl[k]) for k in ("sha256", "source_ids", "prompt_ids", "phash")},
               "gpu_hours_measured": round(gpu_s / 3600, 3), "storage_gb": round(size / 1e9, 3), "gate_counts": self.gate_counts, "dry_run": self.dry}
        _dump(os.path.join(self.base, "day2_pilot_record.json"), rec)
        self.log(f"PILOT SEALED: {len(rows)} images, manifest sha256 {excl['manifest_sha256']}")
        return rec


# ------------------------------------------------------------------------------------------------------------ development data
class Dev(_Ctx):
    kind = "dev"

    def __init__(self, base, **kw):
        super().__init__(base, **kw)
        self.approval = require("dataset_rules", "pilot_design")
        ex = os.path.join(base, "config", "v3_pilot_exclusions.json")
        if not os.path.exists(ex) or not os.path.exists(os.path.join(base, PILOT_DIR, "PILOT_SEALED.json")):
            raise PermissionError("the V3 pilot must be built and SEALED before development data are generated (run V3_Day2_Pilot first)")
        self.out = os.path.join(base, "day2_dev"); os.makedirs(self.out, exist_ok=True)
        self.store = Store(os.path.join(self.out, "store"))
        self.img_dir = os.path.join(self.out, "oi_validation_images"); self.mask_dir = os.path.join(self.out, "oi_validation_masks")
        self.src = os.path.join(self.out, "sources.jsonl"); self.assign_p = os.path.join(self.out, "assignments.jsonl")
        self.gate, self.gate_counts, self.v2reg = make_gate(base, self.v2_traindev, True, self.out, self.log, self.dry)
        D = self.R["development"]
        self.n_pairs = self.ov.get("pairs", D["pairs"]); self.n_partial = self.ov.get("partial", D["partial"])
        self.n_of = self.ov.get("openfake", D["openfake"]["fakes"])
        for s in _jsonl(self.src):
            self.gate.add(phash=np.array([c == "1" for c in s["phash"]]), source_id=f"openimages:{s['image_id']}")
        for r in self.store.rows.values():
            self.gate.add(phash=np.array([c == "1" for c in r["phash"]]), sha256=r["orig_sha256"])
            for i in r.get("ids", []):
                self.gate.ids.add(i)
        for a in _jsonl(self.assign_p):
            self.gate.ids.add(f"v3prompt:{a['prompt_hash']}")

    def access(self):
        D = self.R["development"]; rep = super().access(D["pair_generators"], ["sdxl", "flux_schnell", "pixart_sigma", "playground_v25", "editor:sd2",
                                                                              "editor:sdxl"], editors=("sd2", "sdxl"))
        pp = os.path.join(self.out, "generator_plan.json")
        if not os.path.exists(pp):          # decided ONCE, before any generation; never changed afterwards
            sd35 = rep["sd35_medium"].get("access") and rep["sd35_medium"].get("revision_ok")
            plan = ({"pair_generators": D["pair_generators"], "per_generator": D["per_generator"]} if sd35 else dict(D["fallback_without_sd35"]))
            if self.dry and "pairs" in self.ov:
                plan["per_generator"] = self.n_pairs // len(plan["pair_generators"])
            plan.update({"decided": time.strftime("%Y-%m-%dT%H:%M:%S"), "sd35_access": bool(sd35)}); _dump(pp, plan)
        plan = json.load(open(pp)); self.log(f"[generator plan] {plan['pair_generators']} x {plan['per_generator']} (fixed)")
        return plan

    def plan(self):
        p = os.path.join(self.out, "generator_plan.json")
        if not os.path.exists(p):
            raise RuntimeError("run the access check (Dev.access) first: it fixes the generator plan")
        return json.load(open(p))

    def sources(self):
        t0 = time.time(); salt = self.R["salts"]["dev_sources"]
        part = self.oi_select("validation", self.n_partial, salt + "|partial", "partial", self.gate, self.src, self.img_dir, self.mask_dir,
                              strata_cycle=self.R["development"]["partial_strata_cycle"])
        pairs = self.oi_select("validation", int(np.ceil(self.n_pairs * 1.05)), salt + "|pair", "pair", self.gate, self.src, self.img_dir)
        self.timing("dev_sources", time.time() - t0, False)
        return {"partial": len(part), "pair_candidates": len(pairs)}

    def prompts(self):
        """Prompts + generator assignment (fixed, append-only), then the authentic originals: A (pairs and partial sources) and
        A_reenc (partial sources)."""
        P = self.plan(); caps = self.ln("validation"); n_c = int(np.ceil(self.n_pairs * 1.05))
        for attempt in range(4):                 # top-up: more pair sources if skipped sources left slots open
            S = _jsonl(self.src); pairs = [s for s in S if s["tag"] == "pair"]
            try:
                A = self.assign_full_ai(pairs, P["pair_generators"], P["per_generator"], self.R["salts"]["dev_assign"], caps, set(), self.assign_p, self.gate)
                break
            except RuntimeError:
                if attempt == 3:
                    raise
                n_c = len(pairs) + max(10, int(0.05 * self.n_pairs))
                self.oi_select("validation", n_c, self.R["salts"]["dev_sources"] + "|pair", "pair", self.gate, self.src, self.img_dir)
        S = _jsonl(self.src)
        used = {a["group"] for a in A}
        for s in S:
            if s["tag"] == "pair" and s["group"] not in used:
                continue                                                  # spare source: not used (recorded in sources.jsonl only)
            b = self.src_bytes(s, self.img_dir); base = {"domain": "photo", "group": s["group"], "source": "openimages_validation", "licence": s["licence"],
                                                        "role": role_of(s["group"], self.R), "tag": s["tag"], "ai_involved": 0, "manipulation": 0,
                                                        "generator": None, "ids": [f"openimages:{s['image_id']}"], "dry_run_fake": self.dry}
            self.store.put(f"A/{s['group']}", "A", b, "jpg", base)
            if s["tag"] == "partial":
                ob, ext = encode_like_source(decode_rgb(b), b, resize=False)
                self.store.put(f"A_reenc/{s['group']}", "A_reenc", ob, ext, {**base, "history": "decoded and re-encoded once with its own tables"})
        c = {"assignments": len(A), "A": self.store.count("A"), "A_reenc": self.store.count("A_reenc")}; self.log(f"[prompts] {c}")
        return c

    def openfake(self):
        """OpenFake core VALIDATION pairs (rules.development.openfake): reals first (JPEG originals), then fakes history-matched to
        the paired real. CPU only."""
        D = v2d(); O = self.R["development"]["openfake"]; idx = self.of_index("validation"); salt = self.R["salts"]["openfake_rank"]
        n_real = self.ov.get("openfake", O["reals"]); n_fake = self.n_of
        reals = sorted([c for c in idx if c["label"] == "real" and (not (c["prompt"] or "").strip() or D.prompt_domain(c["prompt"]) == "photo")],
                       key=lambda c: rank(salt, "of_real", c["row_id"]))
        fakes = sorted([c for c in idx if c["label"] == "fake" and c["model"] != "reddit" and not unseen_family(c["model"])
                        and D.prompt_domain(c["prompt"]) == "photo"], key=lambda c: rank(salt, "of_fake", c["row_id"]))
        stats = {"real_candidates": len(reals), "fake_candidates": len(fakes), "rejected": {}}
        rej = lambda k: stats["rejected"].__setitem__(k, stats["rejected"].get(k, 0) + 1)

        def take(cands, cell, need, cap_key, cap, accept):
            per = {}
            for r in self.store.rows.values():
                if r["cell"] == cell:
                    per[r[cap_key]] = per.get(r[cap_key], 0) + 1
            got = self.store.count(cell); pos = 0
            while got < need and pos < len(cands):
                batch = cands[pos:pos + 64]; pos += len(batch); todo = []
                for c in batch:
                    ph = D._prompt_hash(c["prompt"], c["row_id"])
                    if self.store.has(f"{cell}/{c['row_id']}"):
                        continue
                    if per.get(c["model"], 0) >= cap:
                        rej(f"{cell}_cap"); continue
                    if f"ofprompt:{ph}" in self.gate.ids or f"openfake:{c['row_id']}" in self.gate.ids:
                        rej(f"{cell}_excluded_prompt_or_row"); continue
                    todo.append((c, ph))
                imgs = self.of_fetch([c for c, _ in todo]) if todo else {}
                for c, ph in todo:
                    if got >= need:
                        break
                    if f"ofprompt:{ph}" in self.gate.ids or per.get(c["model"], 0) >= cap:
                        continue
                    if accept(c, ph, imgs[c["row_id"]], got):
                        per[c["model"]] = per.get(c["model"], 0) + 1; got += 1
            return got

        def acc_real(c, ph, img, i):
            b = self.of_bytes(img[0])
            try:
                fi = file_info(b); rgb5 = normalise(decode_rgb(b))
            except Exception:  # noqa: BLE001
                rej("real_decode_or_small"); return False
            if fi["orig_format"] != "JPEG" or fi["orig_mode"] != "RGB":
                rej("real_not_rgb_jpeg"); return False
            ok, why = self.gate.check(rgb=rgb5, source_id=f"ofprompt:{ph}", source_dataset="openfake", register=True)
            if not ok:
                rej(f"real_gate_{why}"); return False
            self.gate.ids.add(f"openfake:{c['row_id']}"); g = f"ofprompt:{ph}"
            self.store.put(f"of_real/{c['row_id']}", "of_real", b, "jpg", {"domain": "photo", "group": g, "role": role_of(g, self.R), "real_source": c["model"],
                           "model": c["model"], "row_id": c["row_id"], "prompt_hash": ph, "source": "openfake_core_validation", "pair_index": i,
                           "ai_involved": 0, "manipulation": 0, "generator": None, "ids": [g, f"openfake:{c['row_id']}"], "dry_run_fake": self.dry})
            return True

        got_r = take(reals, "of_real", n_real, "model", O.get("per_real_source_cap", 300) if not self.dry else 10 ** 6, acc_real)
        R_by_i = {r["pair_index"]: r for r in self.store.rows.values() if r["cell"] == "of_real"}

        def acc_fake(c, ph, img, i):
            if i not in R_by_i:
                return False
            b = self.of_bytes(img[0])
            try:
                rgb = decode_rgb(b)
                if min(rgb.shape[:2]) < 320:
                    raise TooSmall("small")
            except Exception:  # noqa: BLE001
                rej("fake_decode_or_small"); return False
            real = R_by_i[i]; ob, ext = encode_like_source(rgb, self.store.read(real["key"])); rgb5 = normalise(decode_rgb(ob))
            ok, why = self.gate.check(rgb=rgb5, source_id=f"ofprompt:{ph}", source_dataset="openfake", register=True)
            if not ok:
                rej(f"fake_gate_{why}"); return False
            self.gate.ids.add(f"openfake:{c['row_id']}"); g = f"ofprompt:{ph}"
            self.store.put(f"of_fake/{c['row_id']}", "of_fake", ob, ext, {"domain": "photo", "group": g, "role": role_of(g, self.R), "generator": c["model"],
                           "model": c["model"], "row_id": c["row_id"], "prompt_hash": ph, "prompt": c["prompt"], "source": "openfake_core_validation",
                           "history_pair": real["key"], "pair_index": i, "openfake_raw_sha256": _sha(b), "ai_involved": 1, "manipulation": 0,
                           "ids": [g, f"openfake:{c['row_id']}"], "dry_run_fake": self.dry})
            return True

        got_f = take(fakes, "of_fake", min(n_fake, got_r), "model", O.get("per_model_cap", 60) if not self.dry else 10 ** 6, acc_fake)
        stats.update({"reals": got_r, "fakes": got_f, "fake_models": sorted({r["model"] for r in self.store.rows.values() if r["cell"] == "of_fake"}),
                      "real_sources": sorted({r["model"] for r in self.store.rows.values() if r["cell"] == "of_real"})})
        _dump(os.path.join(self.out, "openfake_stats.json"), stats); self.log(f"[openfake] reals {got_r}, fakes {got_f}; rejected {stats['rejected']}")
        if got_r < n_real or got_f < n_fake:
            self.log(f"[openfake] SHORTFALL reals {n_real - got_r}, fakes {n_fake - got_f}: reported, not padded")
        return stats

    # ---- generation
    def _gen(self, g, limit=None):
        S = {s["group"]: s for s in _jsonl(self.src)}
        todo = [a for a in _jsonl(self.assign_p) if a["generator"] == g and not self.store.has(f"F/{a['group']}")]
        todo = todo[:limit] if limit is not None else todo
        if not todo:
            return {"generator": g, "n": 0}
        t0 = time.time(); pipe = self.load_gen(g); tl = time.time() - t0; per = []; G = self.gen_spec(g)
        for a in todo:
            s = S[a["group"]]; b = self.src_bytes(s, self.img_dir); t1 = time.time()
            img = self.run_gen(pipe, g, a["prompt"], a["seed"], a["gen_size"])
            if not self.dry:
                import torch
                torch.cuda.synchronize()
            per.append(time.time() - t1)
            ob, ext = encode_like_source(img, b); rgb5 = normalise(decode_rgb(ob))
            ok, why = self.gate.check(rgb=rgb5, register=True)
            if not ok:
                _append(os.path.join(self.out, "rejected_generated.jsonl"), {"group": a["group"], "generator": g, "why": why}); continue
            self.store.put(f"F/{a['group']}", "F", ob, ext, {"domain": "photo", "group": a["group"], "role": role_of(a["group"], self.R), "generator": g,
                           "model": G["repo"], "revision": G["revision"], "steps": G["steps"], "guidance": G["guidance"], "prompt": a["prompt"],
                           "prompt_type": a["prompt_type"], "prompt_hash": a["prompt_hash"], "seed": a["seed"], "gen_size": a["gen_size"],
                           "history_source": a["group"], "source": "openimages_validation", "ai_involved": 1, "manipulation": 0,
                           "ids": [f"v3prompt:{a['prompt_hash']}"], "dry_run_fake": self.dry}, raw=img)
        pipe = None; self.free()
        self.timing(f"dev_F_{g}", sum(per), True, n=len(per), load_s=round(tl, 1))
        return {"generator": g, "n": len(per), "load_s": round(tl, 1), "s_cold": round(per[0], 2), "s_warm_median": round(float(np.median(per[1:] or per)), 2)}

    def _partial(self, ed, limit=None):
        S = sorted([s for s in _jsonl(self.src) if s["tag"] == "partial"], key=lambda s: rank(self.R["salts"]["dev_assign"], "partial", s["group"]))
        plan = self.editor_plan(S, self.R["salts"]["dev_assign"], tuple(self.R["development"]["partial_editors"]))
        todo = [s for s in S if plan[s["group"]] == ed and not self.store.has(f"P/{s['group']}")]
        todo = todo[:limit] if limit is not None else todo
        if not todo:
            return {"editor": ed, "n": 0}
        t0 = time.time(); pipe = self.load_editor(ed); tl = time.time() - t0; per = []
        for s in todo:
            t1 = time.time()
            self._partial_one(pipe, ed, s, "P", self.store, self.img_dir, self.mask_dir, "dev_seed", ids=[f"openimages:{s['image_id']}"],
                              extra={"role": role_of(s["group"], self.R), "source": "openimages_validation", "tag": "partial"})
            per.append(time.time() - t1)
        pipe = None; self.free()
        self.timing(f"dev_P_{ed}", sum(per), True, n=len(per), load_s=round(tl, 1))
        return {"editor": ed, "n": len(per), "load_s": round(tl, 1), "s_cold": round(per[0], 2), "s_warm_median": round(float(np.median(per[1:] or per)), 2)}

    def smoke(self, n=8, cu_per_hour=None, plan_gpu_h=4.5):
        """Timed smoke: the first n assigned items of every generator and editor (kept as data). Projects GPU hours, storage and
        compute units for the remaining full run; nothing larger runs until the owner sets CONFIRM_FULL_RUN."""
        P = self.plan(); meas = {}
        for g in P["pair_generators"]:
            done_before = self.store.count("F", generator=g); m = self._gen(g, limit=max(0, n - done_before))
            meas[g] = m if m["n"] else meas.get(g, {"generator": g, "n": 0, "note": "already generated"})
        for ed in self.R["development"]["partial_editors"]:
            done_before = self.store.count("P", subgroup=ed); m = self._partial(ed, limit=max(0, n - done_before))
            meas[f"editor:{ed}"] = m if m["n"] else {"editor": ed, "n": 0, "note": "already generated"}
        tim = {t["stage"]: t for t in _jsonl(os.path.join(self.out, "timings.jsonl"))}
        proj, tot_h = {}, 0.0
        for k, m in meas.items():
            if "s_warm_median" not in m:
                st = tim.get(f"dev_F_{k}") or tim.get(f"dev_P_{k.split(':')[-1]}")
                if not st or not st.get("n"):
                    proj[k] = {"note": "no timing available"}; continue
                m = {**m, "s_warm_median": st["seconds"] / st["n"], "load_s": st.get("load_s", 0)}
            if k.startswith("editor:"):
                total = self.R["development"]["partial_editors"][k.split(":")[1]] if not self.dry else self.n_partial // 2
                done = self.store.count("P", subgroup=k.split(":")[1])
            else:
                total, done = P["per_generator"], self.store.count("F", generator=k)
            h = (m.get("load_s", 0) + m["s_warm_median"] * max(0, total - done)) / 3600; tot_h += h
            proj[k] = {"s_per_image_warm": round(m["s_warm_median"], 2), "load_s": m.get("load_s"), "remaining": max(0, total - done), "gpu_hours": round(h, 2)}
        rows = list(self.store.rows.values())

        def mean_bytes(cell):
            xs = [os.path.getsize(os.path.join(self.store.root, r[f])) for r in rows if r["cell"] == cell
                  for f in ("orig_file", "norm_file", "raw_file", "mask_file", "mask512_file") if r.get(f)]
            n_ = sum(r["cell"] == cell for r in rows)
            return (sum(xs) / n_) if n_ else 0.0
        n_F, n_P = P["per_generator"] * len(P["pair_generators"]), (self.n_partial if self.dry else sum(self.R["development"]["partial_editors"].values()))
        cur = sum(os.path.getsize(os.path.join(r_, f)) for r_, _, fs in os.walk(self.out) for f in fs)
        add = mean_bytes("F") * (n_F - self.store.count("F")) + mean_bytes("P") * (n_P - self.store.count("P"))
        rep = {"measured": meas, "projection": proj, "generation_gpu_hours_remaining": round(tot_h, 2), "plan_gpu_hours": plan_gpu_h,
               "ratio_to_plan": round(tot_h / plan_gpu_h, 2), "within_1_5x_plan": tot_h <= 1.5 * plan_gpu_h,
               "storage_gb_now": round(cur / 1e9, 2), "storage_gb_projected_total": round((cur + add) / 1e9, 2),
               "cu_per_hour": cu_per_hour, "compute_units_projected": round(tot_h * cu_per_hour, 1) if cu_per_hour else None,
               "decision": "owner: set CONFIRM_FULL_RUN = True in the next cell to start the full run, or stop", "dry_run": self.dry}
        _dump(os.path.join(self.out, "smoke_report.json"), rep)
        self.log(f"[smoke] extrapolated generation {rep['generation_gpu_hours_remaining']} GPU-h (plan {plan_gpu_h}, ratio {rep['ratio_to_plan']}); "
                 f"storage projected {rep['storage_gb_projected_total']} GB; compute units "
                 f"{rep['compute_units_projected'] if cu_per_hour else 'n/a (enter CU_PER_HOUR from Colab > Resources)'}")
        return rep

    def full(self, confirm=False):
        if confirm is not True:
            raise PermissionError("CONFIRM_FULL_RUN is not True: the full generation needs the owner's explicit confirmation after the smoke review")
        sp = os.path.join(self.out, "smoke_report.json")
        if not os.path.exists(sp):
            raise PermissionError("no smoke_report.json: run the timed smoke first")
        cp = os.path.join(self.out, "full_run_confirmation.json")
        if not os.path.exists(cp):
            _dump(cp, {"confirmed_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "smoke_report_sha256": file_sha(sp), "by": "owner (CONFIRM_FULL_RUN = True)"})
        res = [self._gen(g) for g in self.plan()["pair_generators"]] + [self._partial(ed) for ed in self.R["development"]["partial_editors"]]
        c = {"F": self.store.count("F"), "P": self.store.count("P")}; self.log(f"[full] {c}")
        return {"counts": c, "runs": res}

    # ---- gates
    def gates(self):
        """G1 (data integrity) and G2 (processing-history shortcut), exactly as defined in config/v3_dev_criteria.json. Needs the
        owner's approval of the criteria. Writes gates/G1.json, gates/G2.json; returns pass flags. A FAIL stops the pipeline."""
        self.criteria = require("dev_criteria")
        g1 = gate_g1(self); g2 = gate_g2(self)
        os.makedirs(os.path.join(self.out, "gates"), exist_ok=True)
        _dump(os.path.join(self.out, "gates", "G1.json"), g1); _dump(os.path.join(self.out, "gates", "G2.json"), g2)
        self.log(f"G1 {'PASS' if g1['pass'] else 'FAIL'}: {g1['failures'] or 'no overlap'}")
        self.log(f"G2 {'PASS' if g2['pass'] else 'FAIL'}: " + ", ".join(f"{k} max(AUC,1-AUC) {v.get('max_auc_1_minus_auc')} (control {v.get('positive_control')})" for k, v in g2["probe"].items()))
        return {"G1": g1["pass"], "G2": g2["pass"]}

    def summary(self, package_sha=None):
        rows = list(self.store.rows.values()); cnt = {}
        for r in rows:
            k = f"{r['cell']}|{r.get('generator') or r.get('subgroup') or r.get('real_source') or '-'}"; cnt[k] = cnt.get(k, 0) + 1
        roles = {}
        for r in rows:
            k = f"{r['cell']}|{r.get('role')}"; roles[k] = roles.get(k, 0) + 1
        tim = _jsonl(os.path.join(self.out, "timings.jsonl")); gpu_s = sum(t["seconds"] + t.get("load_s", 0) for t in tim if t["gpu"])
        size = sum(os.path.getsize(os.path.join(r_, f)) for r_, _, fs in os.walk(self.out) for f in fs)
        neg = {"open_images": 0, "openfake_real": 0, "community_forensics": 0}
        for r in rows:
            if r.get("role") == "dev_eval" and r["cell"] == "A":
                neg["open_images"] += 1
            elif r.get("role") == "dev_eval" and r["cell"] == "of_real":
                neg["openfake_real"] += 1
        for g, cell, _ in (self.v2reg or {}).get("rows", []):
            if g and role_of(g, self.R) == "dev_eval":
                if cell == "cf_real":
                    neg["community_forensics"] += 1
                elif cell == "of_real":
                    neg["openfake_real"] += 1
        v1 = [i.split(":", 1)[1] for i in json.load(open(os.path.join(CFG, "v2_test_exclusions.json")))["excluded_source_ids"]]
        neg["open_images"] += 2 * sum(role_of(f"oi_{i}", self.R) == "dev_eval" for i in v1)          # V1 A + N per source
        g6 = {k: {"n_dev_eval": n, "allowed_false_positives": g6_allowed_fp(n) if n else None} for k, n in neg.items()}
        s = {"written": time.strftime("%Y-%m-%dT%H:%M:%S"), "package_sha256": package_sha, "images": len(rows),
             "g6_dev_eval_negatives_projected": g6, "counts": dict(sorted(cnt.items())),
             "roles": dict(sorted(roles.items())), "gpu_hours_measured": round(gpu_s / 3600, 3), "storage_gb": round(size / 1e9, 3),
             "generator_plan": self.plan(), "gate_counts": self.gate_counts, "approvals": self.approval, "dry_run": self.dry}
        _dump(os.path.join(self.out, "day2_summary.json"), s)
        lines = ["# V3 Day 2 development data: summary", "", f"Images: {len(rows)}; GPU hours measured: {s['gpu_hours_measured']}; storage {s['storage_gb']} GB", "",
                 "| cell | generator / source | n |", "|---|---|---|"] + [f"| {k.split('|')[0]} | {k.split('|')[1]} | {v} |" for k, v in s["counts"].items()]
        for g in ("G1", "G2"):
            p = os.path.join(self.out, "gates", f"{g}.json")
            lines += ["", f"{g}: " + (("PASS" if json.load(open(p))["pass"] else "FAIL") if os.path.exists(p) else "not evaluated")]
        _write(os.path.join(self.out, "DAY2_SUMMARY.md"), ("\n".join(lines) + "\n").encode())
        return s


# ------------------------------------------------------------------------------------------------------------ gates G1, G2
def _ph_matrix(strs):
    return np.array([[c == "1" for c in s] for s in strs], np.float32).reshape(-1, 64)


def _min_hamming(A, B, chunk=2048):
    """Minimum Hamming distance of every row of A to the rows of B (pHash bit matrices)."""
    if not len(A) or not len(B):
        return np.full(len(A), 64)
    out = np.empty(len(A))
    for i in range(0, len(A), chunk):
        a = A[i:i + chunk]; d = a @ (1 - B).T + (1 - a) @ B.T; out[i:i + chunk] = d.min(1)
    return out


def pilot_independence(pilot, base, v2reg):
    """Criteria draft 4, G1 part B: the pilot (its images AND the source photos it used) against every data set used to train or evaluate
    V3 or its comparators: V1 data and external cases (V2 test-exclusion list), V2 training/development images (the V2 comparator's
    training data), the V2 sealed test (identifier list). Counts must all be 0."""
    from eval.check_candidate import Gate
    t = Gate(os.path.join(CFG, "v2_test_exclusions.json")); s = Gate(os.path.join(CFG, "v2_test_exclusions.json")); s.sha, s.ids = set(), set()
    sealed_ids_into(s, v3guard.read_id_list(os.path.join(base, "config", "v2_sealed_exclusions.json")))
    P = _ph_matrix(pilot["phash"]); pid = set(pilot["source_ids"]) | set(pilot["prompt_ids"]); psha = set(pilot["sha256"])
    reg = v2reg or {"ids": [], "sha256": [], "phash": []}
    c = {"v1_and_external_sha256": len(psha & t.sha), "v1_and_external_ids": len(pid & t.ids),
         "v1_and_external_phash_le_8": int((_min_hamming(P, t.ph.astype(np.float32)) <= 8).sum()),
         "v2_traindev_sha256": len(psha & set(reg["sha256"])), "v2_traindev_ids": len(pid & set(reg["ids"])),
         "v2_traindev_phash_le_8": int((_min_hamming(P, _ph_matrix(reg["phash"])) <= 8).sum()),
         "v2_sealed_sha256": len(psha & s.sha), "v2_sealed_ids": len(pid & s.ids)}
    return {"counts": c, "pass": not any(c.values()), "v2_traindev_checked": bool(v2reg),
            "note": "permitted: reuse of V2 DEVELOPMENT data and features for V3 training; prohibited: any pilot image or pilot source in any training, "
                    "development or evaluation set of V3 or its comparators, and any V2 sealed test item in V3 data"}


def cp_upper(k, n, conf=0.95):
    """Exact two-sided Clopper-Pearson upper bound: Beta quantile (1 + conf) / 2 with (k + 1, n - k); 1 when k = n."""
    from scipy.stats import beta
    return 1.0 if k >= n else float(beta.ppf((1 + conf) / 2, k + 1, n - k))


def g6_allowed_fp(n, rate=0.05, upper=0.10):
    """Largest false-positive count k with k / n <= rate AND CP upper <= upper; None if even k = 0 fails (n < 36)."""
    ks = [k for k in range(int(np.floor(rate * n)) + 1) if cp_upper(k, n) <= upper]
    return max(ks) if ks else None


def ece(p, y, bins=10):
    """Expected calibration error: 10 equal-width bins of the calibrated probability on [0, 1] (bin b holds b/10 < p <= (b+1)/10;
    p = 0 goes to the first bin); ECE = sum over non-empty bins of (n_b / N) * |mean(p in b) - mean(y in b)|."""
    p, y = np.asarray(p, float), np.asarray(y, float); b = np.clip(np.ceil(p * bins) - 1, 0, bins - 1).astype(int); e = 0.0
    for i in range(bins):
        m = b == i
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def gate_g1(dev):
    """G1 (criteria draft 3, calculation rule): counts that must all be 0."""
    rows = list(dev.store.rows.values())
    sealed = v3guard.read_id_list(os.path.join(dev.base, "config", "v2_sealed_exclusions.json"))
    pilot = v3guard.read_id_list(os.path.join(dev.base, "config", "v3_pilot_exclusions.json"))
    from eval.check_candidate import Gate
    sg = Gate(os.path.join(CFG, "v2_test_exclusions.json")); sg.sha, sg.ids = set(), set(); sealed_ids_into(sg, sealed)
    row_ids = lambda r: set(r.get("ids", [])) | {r["group"]} | ({f"openfake:{r['row_id']}"} if r.get("row_id") else set())
    shas = lambda r: {r["orig_sha256"], r["norm_sha256"]}
    pids, psha = set(pilot["source_ids"]) | set(pilot["prompt_ids"]), set(pilot["sha256"])
    ph_dev = _ph_matrix([r["phash"] for r in rows]); ph_pilot = _ph_matrix(pilot["phash"])
    near_pilot = int((_min_hamming(ph_dev, ph_pilot) <= 8).sum()) if len(rows) else 0
    fam_rows = [r for r in rows if row_family(r)]
    v2gen = (dev.v2reg or {}).get("generators", {}); fam_v2 = {g: n for g, n in v2gen.items() if unseen_family(g)}
    roles = {}
    for r in rows:
        roles.setdefault(r["group"], set()).add(r.get("role") or role_of(r["group"], dev.R))
    groups = [r["group"] for r in rows]; cross = 0
    if len(rows):
        for i in range(0, len(rows), 1024):
            a = ph_dev[i:i + 1024]; d = a @ (1 - ph_dev).T + (1 - a) @ ph_dev.T
            for k, j in zip(*np.nonzero(d <= 8)):
                if i + k < j and groups[i + k] != groups[j]:
                    cross += 1
    checks = {"v2_sealed_sha256": sum(bool(shas(r) & sg.sha) for r in rows),
              "v2_sealed_ids": sum(bool(row_ids(r) & sg.ids) for r in rows),
              "pilot_sha256": sum(bool(shas(r) & psha) for r in rows),
              "pilot_ids_or_prompts": sum(bool(row_ids(r) & pids) for r in rows),
              "pilot_phash_le_8": near_pilot,
              "unseen_family_rows_v3": len(fam_rows), "unseen_family_rows_v2_traindev": sum(fam_v2.values()),
              "groups_in_more_than_one_role": sum(len(v) > 1 for v in roles.values()),
              "cross_group_near_duplicates_phash_le_8": cross,
              "rows_without_role": sum(not r.get("role") for r in rows if r["cell"] in ("A", "A_reenc", "F", "P", "of_real", "of_fake"))}
    indep = pilot_independence(pilot, dev.base, dev.v2reg)
    checks.update({f"pilot_vs_{k}": v for k, v in indep["counts"].items()})
    fails = {k: v for k, v in checks.items() if v}
    return {"gate": "G1", "part_A": "V3 development data vs V2 sealed test, the pilot and unseen families", "part_B": "pilot vs V1, V2 development "
            "(comparator training data) and V2 sealed", "permitted_reuse": indep["note"], "rows_checked": len(rows), "v2_traindev_images_checked": (dev.v2reg or {}).get("images"),
            "checks": checks, "failures": fails, "pass": not fails, "criteria": dev.criteria,
            "note": "pHash near-duplicate check against V2 sealed is not possible (hash/id-only list); V2 sealed sources are excluded by id, sha256 and prompt hash"}


G2_FEATURES = ("width", "height", "aspect", "area", "format", "jpeg_quality", "subsampling")


def _g2_X(rows):
    fmts = sorted({r["orig_format"] for r in rows})
    return np.array([[r["orig_size"][0], r["orig_size"][1], r["orig_size"][0] / r["orig_size"][1], r["orig_size"][0] * r["orig_size"][1],
                      fmts.index(r["orig_format"]), -1 if r.get("jpeg_quality") is None else r["jpeg_quality"],
                      -1 if r.get("jpeg_subsampling") is None else r["jpeg_subsampling"]] for r in rows], float)


def _grouped_auc(X, y, groups, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    if len(set(y)) < 2 or len(set(groups)) < 5:
        return None
    p = np.zeros(len(y)); g = np.asarray(groups)
    for tr, te in GroupKFold(5).split(X, y, g):
        if len(set(y[tr])) < 2:
            p[te] = y[tr].mean(); continue
        m = HistGradientBoostingClassifier(max_iter=200, random_state=seed).fit(X[tr], y[tr]); p[te] = m.predict_proba(X[te])[:, 1]
    return round(float(roc_auc_score(y, p)), 4)


def g2_decision(auc, limit=0.60):
    """Direction-independent G2 statistic max(AUC, 1 - AUC): an inverted shortcut (e.g. AUC 0.125) fails like a direct one. None = not evaluable = FAIL."""
    if auc is None:
        return None, False
    stat = round(max(auc, 1 - auc), 4)
    return stat, stat <= limit


def _probe_groups(rs):
    """Probe group: the source group; an OpenFake fake and the real whose history it carries form one group."""
    return [r.get("history_pair") or r["group"] if r["cell"] == "of_fake" else (r["key"] if r["cell"] == "of_real" else r["group"]) for r in rs]


def gate_g2(dev):
    """G2 (criteria draft 4, calculation rule): processing-history probe per V3 source family and pooled; metadata probe and
    composition descriptive."""
    rows = list(dev.store.rows.values())
    fam = {"oi_pairs": [r for r in rows if (r["cell"] == "A" and r.get("tag") == "pair") or r["cell"] == "F"],
           "oi_partial": [r for r in rows if (r["cell"] == "A" and r.get("tag") == "partial") or r["cell"] == "P"],
           "oi_partial_reenc": [r for r in rows if r["cell"] in ("A_reenc", "P")],
           "openfake_pairs": [r for r in rows if r["cell"] in ("of_real", "of_fake")]}
    fam["photo_pooled"] = [r for r in rows if r["cell"] in ("A", "F", "P", "of_real", "of_fake")]
    probe, meta = {}, {}
    for k, rs in fam.items():
        if not rs:
            probe[k] = {"n": 0, "auc": None, "pass": False, "note": "no rows"}; continue
        y = np.array([r["ai_involved"] for r in rs]); g = _probe_groups(rs); X = _g2_X(rs)
        a = _grouped_auc(X, y, g)
        stat, ok = g2_decision(a)
        Xc = X.copy(); Xc[:, 5] = np.where(y == 1, 95, 70)                 # positive control: JPEG quality made to reveal the label
        ctl = g2_decision(_grouped_auc(Xc, y, g))[0]
        sensitive = ctl is not None and ctl >= 0.95
        probe[k] = {"n": len(rs), "positives": int(y.sum()), "auc": a, "max_auc_1_minus_auc": stat, "positive_control": ctl,
                    "probe_sensitive": sensitive, "pass": ok and sensitive}
        if not sensitive:
            probe[k]["note"] = "not evaluable: the probe did not detect a planted label-revealing property (too few rows or groups) = FAIL"
        Xm = np.array([[r.get("has_exif", False), r.get("has_icc", False), r.get("progressive", False)] for r in rs], float)
        meta[k] = {"auc": _grouped_auc(Xm, y, g), "exif_rate_authentic": round(float(np.mean([r.get("has_exif", False) for r in rs if not r["ai_involved"]] or [0])), 3),
                   "exif_rate_ai": round(float(np.mean([r.get("has_exif", False) for r in rs if r["ai_involved"]] or [0])), 3)}
    comp = {}
    for r in rows:
        k = f"{'AI' if r['ai_involved'] else 'authentic'}|{r.get('source')}|{r.get('real_source') or r.get('generator') or r.get('subgroup') or '-'}|{r.get('role')}"
        comp[k] = comp.get(k, 0) + 1
    return {"gate": "G2", "features": list(G2_FEATURES), "statistic": "max(AUC, 1 - AUC) of grouped 5-fold out-of-fold predictions; pass <= 0.60, valid only "
            "if the positive control (same rows, JPEG quality replaced by a label-revealing value) reaches >= 0.95",
            "limitation": "Passing tests FILE PROPERTIES only. It does not show that content, semantic or frequency/pixel shortcuts are absent; those "
                          "are examined separately (Day 3, descriptive: forensic16 / frequency probe per source family; per-source results).",
            "probe": probe, "pass": all(v["pass"] for v in probe.values()),
            "metadata_probe_descriptive": meta, "composition": dict(sorted(comp.items())), "criteria": dev.criteria,
            "note": "reused V2 development data passed the V2 A2 shortcut audit (V2 record); this gate covers the new V3 data"}
