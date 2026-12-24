"""Fixed statistical procedures of PROTOCOL_V2.md §3 (one implementation, used by sample_size.py, the dev reports and score_sealed.py).

  cp(k, n)                         exact Clopper-Pearson two-sided 95% interval (each bound is a one-sided 2.5% test)
  binom_p_above(k, n, p0)          exact one-sided p for H0: rate <= p0   (used for S3: p0 = 0.10)
  clusters(rows)                   source clusters: union-find over every root id a row derives from (root, roots, source_file ...)
  paired_cluster_bootstrap(...)    paired source-cluster bootstrap of a statistic difference (B = 2000, seed 20261205)
  worst_condition_tpr(...)         S5 primary metric
  fixed_sequence(results, order)   gatekeeping of PROTOCOL §3.3 (stop at the first unmet hypothesis; later ones exploratory)
"""
from __future__ import annotations

import numpy as np
from scipy.stats import beta, binom

B_DEFAULT, SEED = 2000, 20261205


def cp(k, n):
    lo = 0.0 if k <= 0 else float(beta.ppf(0.025, k, n - k + 1))
    up = 1.0 if k >= n else float(beta.ppf(0.975, k + 1, n - k))
    return lo, up


def binom_p_above(k, n, p0):
    """One-sided exact p for H0: rate <= p0 vs H1: rate > p0. p < 0.025  <=>  CP95 lower bound > p0."""
    return float(binom.sf(k - 1, n, p0))


class _UF:
    def __init__(self):
        self.p = {}

    def f(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x

    def u(self, a, b):
        self.p[self.f(a)] = self.f(b)


ROOT_KEYS = ("group", "roots", "source_file", "ai_source", "human_source")


def clusters(rows):
    """Cluster id per row. Two rows share a cluster if they share ANY root id (source photo, human design, AI poster, prompt).
    Example: an M-overlay image joins the cluster of its AI poster (G_seen) and of the human design (H/Ng/M-inpaint) it borrows from,
    so all images that share any pixels or any source are resampled together."""
    uf = _UF(); ids = []
    file_group = {r["file"]: r["group"] for r in rows if "file" in r and "group" in r}
    for r in rows:
        keys = [f"g:{r['group']}"] if r.get("group") else []
        for k in ROOT_KEYS[1:]:
            v = r.get(k)
            for x in (v if isinstance(v, list) else [v]):
                if x and k == "roots":
                    keys.append(f"g:{x}")
                elif x:
                    keys.append(f"g:{file_group[x]}" if x in file_group else f"{k}:{x}")
        keys = keys or [f"row:{id(r)}"]
        for k in keys[1:]:
            uf.u(keys[0], k)
        ids.append(keys[0])
    roots = [uf.f(k) for k in ids]; lut = {k: i for i, k in enumerate(dict.fromkeys(roots))}
    return np.array([lut[k] for k in roots])


def paired_cluster_bootstrap(stat, cl, B=B_DEFAULT, seed=SEED):
    """stat(idx) -> float on a resample of row indices. Clusters are resampled with replacement; all rows of a drawn cluster enter.
    Returns (point, lo95, hi95, p_one_sided_le0, draws). p = (1 + #{draw <= 0}) / (B + 1)."""
    cl = np.asarray(cl); uniq = np.unique(cl); members = {c: np.where(cl == c)[0] for c in uniq}
    rng = np.random.default_rng(seed); point = float(stat(np.arange(len(cl)))); d = np.empty(B)
    for b in range(B):
        pick = rng.choice(uniq, len(uniq), replace=True); d[b] = stat(np.concatenate([members[c] for c in pick]))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return point, float(lo), float(hi), float((1 + np.sum(d <= 0)) / (B + 1)), d


def worst_condition_tpr(detected, cond, positive, idx=None):
    """detected: bool per (image, condition) row at the method's own frozen threshold; cond: condition name per row;
    positive: bool (AI-involved) per row. Returns min over conditions of TPR (positives pooled over the domain's positive cells)."""
    detected, cond, positive = map(np.asarray, (detected, cond, positive))
    if idx is not None:
        detected, cond, positive = detected[idx], cond[idx], positive[idx]
    t = [detected[(cond == c) & positive].mean() for c in np.unique(cond) if ((cond == c) & positive).any()]
    return float(min(t)) if t else float("nan")


def fixed_sequence(met: dict, order):
    """met: {hypothesis: bool}. Returns {hypothesis: 'confirmed' | 'not met' | 'not met (sequence stopped)' | 'exploratory: met'}.
    All are reported; only an unbroken prefix of met hypotheses is confirmatory."""
    out, open_ = {}, True
    for h in order:
        if open_:
            out[h] = "confirmed" if met[h] else "not met"; open_ = bool(met[h])
        else:
            out[h] = "exploratory: met" if met[h] else "not met (exploratory, sequence stopped earlier)"
    return out
