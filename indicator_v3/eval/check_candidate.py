"""Exclusion gate for V2 sealed-test (and training) candidates (PROTOCOL_V2.md §0).
A candidate is rejected if
  (a) its sha256 (file bytes or normalised-PNG bytes) is listed in config/test_exclusions.json,
  (b) its source id is listed (e.g. 'openimages:<id>'),
  (c) its 64-bit pHash (V1 definition: 32x32 grey DCT, top-left 8x8 > median) is within Hamming 8 of a listed pHash
      (V1 sources; EXT-001 is covered via (a) and its pHash, added at load time from external_cases), or
  (d) its declared source dataset is in the excluded list (COCO-derived, SuSy, CIFAKE, protected F-series sets),
  (e) for the TEST set only: its generator/editor family appears in the training generator register (seen/unseen separation is
      checked separately by eval/seal.py against data_registry/manifests/training_generators.json).
check(..., register=True) also registers every ACCEPTED candidate, so near-duplicates inside the test set (templates, re-uploads,
re-encodings) are rejected as well; add_manifest() registers a whole training/dev folder before the test is built."""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXCL = os.path.join(ROOT, "config", "test_exclusions.json")
EXCLUDED_DATASET_KEYS = ("coco", "tgif", "susy", "cifake", "f1_", "f2_", "f3_", "flux_x", "tier_a", "tier_b")


def phash_bits(rgb) -> np.ndarray:
    import cv2
    g = cv2.resize(cv2.cvtColor(np.asarray(rgb, np.uint8), cv2.COLOR_RGB2GRAY), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(g)[:8, :8]
    return (d > np.median(d)).flatten()


class Gate:
    def __init__(self, path=EXCL, extra_rgb=()):
        E = json.load(open(path, encoding="utf-8"))
        self.sha = set(E["excluded_sha256"]); self.ids = set(E["excluded_source_ids"])
        self.ph = np.array([[c == "1" for c in v] for v in E["excluded_phash"].values()], bool).reshape(-1, 64)
        extra = [phash_bits(x) for x in extra_rgb]
        if extra:
            self.ph = np.vstack([self.ph, np.array(extra)])
        self.datasets = list(E["excluded_source_datasets"])

    def add(self, *, rgb=None, phash=None, source_id=None, sha256=None):
        """Register an accepted image so later candidates that duplicate it (same id, same bytes, pHash <= 8) are rejected."""
        if rgb is not None:
            phash = phash_bits(rgb)
        if phash is not None:
            self.ph = np.vstack([self.ph, np.asarray(phash, bool).reshape(1, 64)])
        if source_id:
            self.ids.add(source_id)
        if sha256:
            self.sha.add(sha256)

    def add_manifest(self, folder, log=print):
        """Register every image of a Writer folder (manifest.jsonl): used (1) to keep the sealed test disjoint from the training/dev
        data by id, sha256 and pHash, and (2) on resume, so within-test de-duplication also covers images written in earlier sessions."""
        import json as _j
        from PIL import Image
        mp = os.path.join(folder, "manifest.jsonl"); n = 0
        if not os.path.exists(mp):
            return 0
        for l in open(mp, encoding="utf-8"):
            r = _j.loads(l); f = os.path.join(folder, r["file"])
            if not os.path.exists(f):
                continue
            ids = [r.get("group"), r.get("row_id") and f"openfake:{r['row_id']}"] + (r.get("roots") or [])
            for i in filter(None, ids):
                self.ids.add(i)
            self.add(rgb=np.asarray(Image.open(f).convert("RGB")), sha256=r.get("sha256")); n += 1
        log(f"[gate] registered {n} images from {folder}")
        return n

    def check(self, *, file_bytes=None, rgb=None, source_id=None, source_dataset="", register=False) -> tuple[bool, str]:
        ok, why = self._check(file_bytes=file_bytes, rgb=rgb, source_id=source_id, source_dataset=source_dataset)
        if ok and register:
            self.add(rgb=rgb, source_id=source_id)
        return ok, why

    def _check(self, *, file_bytes=None, rgb=None, source_id=None, source_dataset="") -> tuple[bool, str]:
        if file_bytes is not None and hashlib.sha256(file_bytes).hexdigest() in self.sha:
            return False, "sha256_listed"
        if source_id and source_id in self.ids:
            return False, "source_id_listed"
        sd = (source_dataset or "").lower()
        if any(k in sd for k in EXCLUDED_DATASET_KEYS):
            return False, f"excluded_dataset:{source_dataset}"
        if rgb is not None:
            from processing.normalise import png_bytes
            if hashlib.sha256(png_bytes(np.asarray(rgb, np.uint8))).hexdigest() in self.sha:
                return False, "normalised_sha256_listed"
            if len(self.ph) and int(np.min(np.sum(self.ph != phash_bits(rgb), 1))) <= 8:
                return False, "phash_near_duplicate"
        return True, "ok"


def ext001_rgb():
    """EXT-001 is excluded by sha256 already; this also adds its pHash (normalised) so re-encoded copies are caught."""
    p = os.path.join(ROOT, "..", "external_cases", "EXT-001_scooter_rental_kandy", "v1_app_output", "Scooter_rental_kandy.png")
    if not os.path.exists(p):
        return []
    from PIL import Image
    from processing.normalise import normalise
    return [normalise(Image.open(p))]
