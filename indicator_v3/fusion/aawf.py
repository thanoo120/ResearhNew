"""Attack-adaptive weighted fusion (AAWF) and its pre-specified comparators (PROTOCOL_V2.md §5.4).

Inputs per image: detector scores Z (n x d; e.g. global, local, conventional, forensic), context statistics C (n x 14,
fusion/context_features.py), condition family labels (only for FITTING the context estimator and the per-family weights; never at
inference), AI-involvement labels y, groups (source ids) and domain.

  SingleDetector(j)  score = z_j
  EqualWeight        score = mean_j z_j            (z standardised on not-AI training rows)
  FixedWeight        one L2 logistic regression on pooled conditions
  AAWF               s(x) = sum_k c_k(x) * (w_k . z(x) + b_k)
                     c(x): multinomial LR on context statistics -> P(condition family | x)
                     w_k, b_k: L2 LR fitted on the rows of family k (falls back to the pooled fit if family k has < MIN_ROWS
                     rows or a single class)
  AAWF_oracle        same weights, true family one-hot: DIAGNOSTIC ONLY, never reported as a result.
All models share fit(Z, C, fam, y) / score(Z, C) so the evaluation code treats them identically."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

MIN_ROWS = 40


class _Std:
    def fit(self, Z, y):
        neg = Z[y == 0] if (y == 0).sum() > 1 else Z
        self.mu, self.sd = neg.mean(0), neg.std(0) + 1e-9
        return self

    def __call__(self, Z):
        return (Z - self.mu) / self.sd


class SingleDetector:
    def __init__(self, j, name=None):
        self.j, self.name = j, name or f"single_{j}"

    def fit(self, Z, C, fam, y):
        self.std = _Std().fit(Z, y); return self

    def score(self, Z, C):
        return self.std(Z)[:, self.j]


class EqualWeight:
    name = "equal_weight"

    def fit(self, Z, C, fam, y):
        self.std = _Std().fit(Z, y); return self

    def score(self, Z, C):
        return self.std(Z).mean(1)


class FixedWeight:
    name = "fixed_weight"

    def __init__(self, C_reg=1.0):
        self.C_reg = C_reg

    def fit(self, Z, C, fam, y):
        self.std = _Std().fit(Z, y); self.lr = LogisticRegression(C=self.C_reg, max_iter=5000).fit(self.std(Z), y); return self

    def score(self, Z, C):
        return self.lr.decision_function(self.std(Z))

    @property
    def weights(self):
        return {"w": self.lr.coef_[0].tolist(), "b": float(self.lr.intercept_[0])}


class AAWF:
    name = "aawf"

    def __init__(self, C_reg=1.0, C_ctx=1.0, oracle=False):
        self.C_reg, self.C_ctx, self.oracle = C_reg, C_ctx, oracle

    def fit(self, Z, C, fam, y):
        fam = np.asarray(fam); self.fams = sorted(set(fam)); self.std = _Std().fit(Z, y); Zs = self.std(Z)
        self.ctx_scaler = StandardScaler().fit(C)
        self.ctx = LogisticRegression(C=self.C_ctx, max_iter=5000).fit(self.ctx_scaler.transform(C), fam)
        pooled = LogisticRegression(C=self.C_reg, max_iter=5000).fit(Zs, y)
        self.W, self.fallback = {}, {}
        for k in self.fams:
            m = fam == k
            if m.sum() >= MIN_ROWS and len(set(y[m])) == 2:
                lr = LogisticRegression(C=self.C_reg, max_iter=5000).fit(Zs[m], y[m]); self.W[k] = (lr.coef_[0], float(lr.intercept_[0]))
                self.fallback[k] = False
            else:
                self.W[k] = (pooled.coef_[0], float(pooled.intercept_[0])); self.fallback[k] = True
        return self

    def context_probs(self, C, fam_true=None):
        if self.oracle:
            if fam_true is None:
                raise ValueError("oracle variant needs the true family (diagnostic only)")
            P = np.zeros((len(fam_true), len(self.fams))); idx = {k: i for i, k in enumerate(self.fams)}
            for r, k in enumerate(fam_true):
                P[r, idx[k]] = 1.0
            return P
        P = self.ctx.predict_proba(self.ctx_scaler.transform(C)); cols = list(self.ctx.classes_)
        return P[:, [cols.index(k) for k in self.fams]]

    def score(self, Z, C, fam_true=None):
        Zs = self.std(Z); P = self.context_probs(C, fam_true)
        per = np.stack([Zs @ self.W[k][0] + self.W[k][1] for k in self.fams], 1)
        return (P * per).sum(1)

    def explain(self, Z, C):
        """Per-image context probabilities and EFFECTIVE weights actually used (reported in the V2 output 'attack_context')."""
        P = self.context_probs(C); Wm = np.stack([self.W[k][0] for k in self.fams])
        return [{"context": dict(zip(self.fams, map(float, p))), "effective_weights": (p @ Wm).tolist()} for p in P]


def standard_set(n_detectors, names=None):
    names = names or [f"d{j}" for j in range(n_detectors)]
    return [SingleDetector(j, f"single_{names[j]}") for j in range(n_detectors)] + [EqualWeight(), FixedWeight(), AAWF()]
