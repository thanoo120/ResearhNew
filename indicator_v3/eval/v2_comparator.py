"""Frozen V2 photo comparator for G3 (d) and (e) (config/v3_dev_criteria.json). Read-only; numpy only.

The V2 deployed bundle (MyDrive/AAWF_indicator_v2/models/v2_bundle/, hashes from the V2 model freeze, freeze_v2.json 2026-12-10) is
loaded and verified by sha256; nothing in it is changed or refitted. Photo branch as deployed: global head = linear head on the pooled
CLIP L/14 multicrop embedding [mean, max] (1536-d, C = 0.01), p = sigmoid(x . w + b); photo fusion = SingleDetector(j = 0), i.e.
s = (p - mu_0) / sd_0, decision "AI detected" iff s > t_detect (V2 app/v2_bundle.Bundle.decide, line by line for the photo domain).

  scores(X)            p (the frozen global photo probability) -> G3 (d): the same nested threshold procedure is applied to these
                       scores (no fitting: the "inner out-of-fold" scores of a frozen model are its scores).
  original_decision(X) the V2 bundle's own decision at its ORIGINAL frozen threshold -> G3 (e), reported only."""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

import v3guard

BUNDLE_SHA = {"bundle.json": "7c09d65b1632051684b496bfbb9f1ad326e1ccf43a98a8474410323194ecd65a",
              "bundle.npz": "10bd30b367c666913e957079fa0eec7f51b07793556cdf6eb2797fce84a5ed64"}


class V2Photo:
    def __init__(self, folder, verify=True):
        v3guard.check(folder)
        if verify:
            for f, want in BUNDLE_SHA.items():
                got = hashlib.sha256(open(os.path.join(folder, f), "rb").read()).hexdigest()
                if got != want:
                    raise ValueError(f"V2 bundle {f} sha256 {got[:12]} differs from the V2 model freeze {want[:12]}: not the frozen V2 bundle")
        self.spec = json.load(open(os.path.join(folder, "bundle.json"), encoding="utf-8"))
        if self.spec.get("format") != "aawf_v2_bundle/1":
            raise ValueError("not a V2 bundle")
        with np.load(os.path.join(folder, "bundle.npz")) as z:
            self.w = np.asarray(z["global/w"], np.float64)
            self.mu0 = float(np.asarray(z["fusion/photo/std_mu"], np.float64)[0]); self.sd0 = float(np.asarray(z["fusion/photo/std_sd"], np.float64)[0])
        self.b = float(self.spec["linear"]["global"]["b"])
        P = self.spec["fusion"]["photo"]
        if P["deployed"].get("kind") != "SingleDetector" or int(P["deployed"].get("j", -1)) != 0:
            raise ValueError(f"V2 photo deployment is {P['deployed']}, expected SingleDetector j=0 (single_global)")
        if self.spec["global"]["chosen"] != "clip_l14__multicrop__emb":
            raise ValueError("V2 global head input is not clip_l14 multicrop")
        self.t_detect = float(P["t_detect"]); self.feature = "clip_l14__multicrop__emb"

    def scores(self, X):
        """X: pooled [mean, max] clip_l14 multicrop features (n, 1536), float32 from the float16 stored arrays (as V2)."""
        z = np.asarray(X, np.float64) @ self.w + self.b
        return 0.5 * (1.0 + np.tanh(0.5 * z))            # = 1 / (1 + exp(-z)), without overflow

    def original_decision(self, X):
        return (self.scores(X) - self.mu0) / self.sd0 > self.t_detect

    def info(self):
        return {"bundle_sha256": BUNDLE_SHA, "t_detect": self.t_detect, "p_threshold_equivalent": self.mu0 + self.sd0 * self.t_detect,
                "deployed": "single_global (SingleDetector j=0)", "global": self.spec["global"]}
