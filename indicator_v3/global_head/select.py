"""Global AI-involvement head: candidate comparison and selection (PROTOCOL_V2.md §4, §5.1). Development data only.

Input: one or more feature folders written by features/run_extract.py (index.jsonl + <backbone>__<mode>__<emb>.npy + forensic16.npy).
Candidates: every backbone x view mode x embedding array found; multi-crop arrays are pooled to [mean, max] over views; the concatenation
of the best CLIP and the best DINOv2 candidate ("combined"); forensic16 as a comparator.

Selection metric (fixed): mean leave-one-generator-FAMILY-out (LOGO; see family()) AUC, AI-involved vs not, averaged over generators within each domain and
then over domains with equal weight. LOGO fold for generator g:
  for each grouped fold i (5 folds by source group):  test = fold-i rows that are positives of g or negatives of g's domain;
  train = rows of the other folds, family g removed. No source group is on both sides; g is never trained on.
  Training rows: K_TRAIN conditions only. Test rows: all K_TRAIN + K_UNK rows of the held-out images.
Head: StandardScaler + L2 logistic regression, C chosen once per candidate by grouped 5-fold CV AUC over the pool (C in {0.01, 0.1, 1}).
Tie rule: candidates within 0.01 of the best score -> the cheapest (parameter count x views). Model size is never a criterion itself.

Outputs (out folder): selection_report.json (every candidate, per-generator LOGO AUC, per-domain means, grouped-CV AUC, chosen) and,
for the chosen candidate, global_oof.npy (grouped 5-fold out-of-fold probabilities for every row; input to fusion fitting).
Run:  python global_head/select.py --features F1 [F2 ...] --out OUT"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT)
PARAMS_M = {"clip_b32": 88, "clip_l14": 304, "dino_s": 22, "dino_b": 86, "forensic16": 1}
CS = (0.01, 0.1, 1.0)
MIN_GEN_ROWS = 20


def family(g):
    """Generator FAMILY for LOGO (an SDXL inpaint editor and SDXL full generation are one family, so holding out 'sdxl' removes both)."""
    g = (g or "").lower()
    for key, fam in (("stable-diffusion-xl", "sdxl"), ("sdxl", "sdxl"), ("stable-diffusion-2", "sd2"), ("sd2", "sd2"), ("pixart", "pixart"),
                     ("flux", "flux"), ("stable-diffusion-3", "sd3"), ("sd3", "sd3")):
        if key in g:
            return fam
    return g


def load_folders(folders):
    """Concatenate index rows and arrays of several run_extract folders (arrays present in ALL folders only)."""
    idx, arrs = [], {}
    keys = None
    for f in folders:
        k = {os.path.basename(p)[:-4] for p in glob.glob(os.path.join(f, "*.npy")) if not os.path.basename(p).startswith(("local_", "context"))}
        keys = k if keys is None else keys & k
    for f in folders:
        rows = [json.loads(l) for l in open(os.path.join(f, "index.jsonl"), encoding="utf-8")]
        idx += rows
        for k in keys:
            arrs.setdefault(k, []).append(np.load(os.path.join(f, k + ".npy")))
    return idx, {k: np.concatenate(v) for k, v in arrs.items()}


def pool(a):
    a = a.astype(np.float32)
    if a.ndim == 2:
        return a
    return a[:, 0] if a.shape[1] == 1 else np.concatenate([a.mean(1), a.max(1)], 1)


def candidates(arrs):
    c = {}
    for k, a in arrs.items():
        if k == "local_rows":
            continue
        bb = k.split("__")[0]
        views = 6 if "__multicrop__" in k else 1
        c[k] = {"X": pool(a), "cost": PARAMS_M.get(bb, 100) * views, "parts": [k]}
    return c


class TorchLR:
    """L2-regularised logistic regression with the SAME objective as sklearn's LogisticRegression(C) on standardised features
    (sum of log-losses + ||w||^2 / (2C), intercept unpenalised), solved by full-batch L-BFGS on the GPU. Used when CUDA is available,
    because grouped-CV x LOGO selection needs ~190 fits per candidate on ~10^5 rows (hours on CPU). tests_v2 checks equivalence."""

    def __init__(self, C=1.0, device=None, max_iter=200):
        self.C, self.device, self.max_iter = C, device, max_iter

    def fit(self, X, y):
        import torch
        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        X = np.asarray(X, np.float32); self.mu = X.mean(0); self.sd = X.std(0) + 1e-6
        Xt = torch.from_numpy((X - self.mu) / self.sd).to(dev); yt = torch.from_numpy(np.asarray(y, np.float32)).to(dev)
        w = torch.zeros(X.shape[1], device=dev, requires_grad=True); b = torch.zeros(1, device=dev, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=1, max_iter=self.max_iter, tolerance_grad=1e-6, tolerance_change=1e-9, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w + b, yt, reduction="sum") + (w @ w) / (2 * self.C)
            loss.backward(); return loss
        opt.step(closure)
        self.coef_ = (w.detach().cpu().numpy() / self.sd)[None]; self.intercept_ = np.array([float(b.detach().cpu()) - float((w.detach().cpu().numpy() / self.sd) @ self.mu)])
        self.classes_ = np.array([0, 1]); return self

    def decision_function(self, X):
        return np.asarray(X, np.float32) @ self.coef_[0] + self.intercept_[0]

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-self.decision_function(X))); return np.c_[1 - p, p]


def _lr(C):
    try:
        import torch
        if torch.cuda.is_available():
            return TorchLR(C)
    except ImportError:
        pass
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))


def grouped_folds(groups, k=5, seed=0):
    """Deterministic group -> fold map (hash of the group id; stable across runs and folders)."""
    import hashlib
    return np.array([int(hashlib.sha256(f"aawf_v2_fold|{seed}|{g}".encode()).hexdigest()[:8], 16) % k for g in groups])


def grouped_cv(X, y, groups, train_mask, C, k=5):
    """Out-of-fold probabilities: fit on K_TRAIN rows of the other folds, predict every row of the fold."""
    f = grouped_folds(groups, k); oof = np.full(len(y), np.nan)
    for i in range(k):
        tr = (f != i) & train_mask; te = f == i
        if len(np.unique(y[tr])) < 2 or not te.any():
            continue
        oof[te] = _lr(C).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return oof


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    m = ~np.isnan(p)
    return float(roc_auc_score(y[m], p[m])) if len(np.unique(y[m])) == 2 else float("nan")


def logo(X, y, groups, gen, dom, train_mask, C, k=5):
    """LOGO x grouped folds. For held-out family g and fold i: test = rows of fold i that are positives of g or negatives of g's domain;
    train = K_TRAIN rows of the other folds, excluding family g. No source group is ever on both sides, and g is never trained on.
    (Needed for matched designs, where every source has edits by every generator.) Predictions are pooled over folds per family."""
    nf = grouped_folds(groups, k); res = {}
    gens = sorted({g for g, yy in zip(gen, y) if yy == 1 and g})
    for g in gens:
        pos = (gen == g) & (y == 1)
        if pos.sum() < MIN_GEN_ROWS:
            continue
        d = dom[pos][0]; cand = pos | ((y == 0) & (dom == d)); p = np.full(len(y), np.nan)
        for i in range(k):
            te = cand & (nf == i); tr = train_mask & (nf != i) & (gen != g)
            if not te.any() or len(np.unique(y[tr])) < 2:
                continue
            p[te] = _lr(C).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        res[g] = {"domain": d, "auc": auc(y[cand], p[cand]), "n_pos_rows": int(pos.sum()), "n_neg_rows": int(((y == 0) & (dom == d)).sum())}
    per_dom = {}
    for d in sorted(set(v["domain"] for v in res.values())):
        per_dom[d] = float(np.nanmean([v["auc"] for v in res.values() if v["domain"] == d]))
    return res, per_dom, (float(np.mean(list(per_dom.values()))) if per_dom else float("nan"))


def evaluate_candidate(X, y, groups, gen, dom, train_mask):
    cv = {C: auc(y, grouped_cv(X, y, groups, train_mask, C)) for C in CS}
    C = max(cv, key=lambda c: (cv[c], -c))
    per_gen, per_dom, score = logo(X, y, groups, gen, dom, train_mask, C)
    return {"C": C, "grouped_cv_auc": cv, "logo_per_generator": per_gen, "logo_per_domain": per_dom, "score": score}


def select(folders, out, k_train=None, log=print):
    from processing.conditions import K_TRAIN
    k_train = set(k_train or K_TRAIN)
    idx, arrs = load_folders(folders)
    y = np.array([int(r["ai_involved"]) for r in idx]); groups = np.array([str(r["group"]) for r in idx])
    gen = np.array([family(str(r.get("generator") or "")) if r["ai_involved"] else "" for r in idx]); dom = np.array([r.get("domain", "photo") for r in idx])
    cond = np.array([r["condition"] for r in idx]); train_mask = np.isin(cond, list(k_train))
    from eval.families import assert_no_unseen
    assert_no_unseen(idx, "global selection")       # every unseen-test family (incl. Kandinsky, Z-Image), any name field
    cands = candidates(arrs); rep = {"folders": folders, "n_rows": len(idx), "n_images": len(set(r["sha256"] for r in idx)),
                                     "generators": sorted(set(gen) - {""}), "domains": sorted(set(dom)), "candidates": {}}
    for name, c in cands.items():
        rep["candidates"][name] = {**evaluate_candidate(c["X"], y, groups, gen, dom, train_mask), "cost": c["cost"], "parts": c["parts"]}
        log(f"[select] {name}: LOGO {rep['candidates'][name]['score']:.4f} {rep['candidates'][name]['logo_per_domain']}")
    best = lambda pre: max((n for n in rep["candidates"] if n.startswith(pre)), key=lambda n: rep["candidates"][n]["score"], default=None)
    bc, bd = best("clip"), best("dino")
    if bc and bd:
        X = np.concatenate([cands[bc]["X"], cands[bd]["X"]], 1)
        rep["candidates"]["combined"] = {**evaluate_candidate(X, y, groups, gen, dom, train_mask), "cost": cands[bc]["cost"] + cands[bd]["cost"],
                                         "parts": [bc, bd]}
        cands["combined"] = {"X": X}
        log(f"[select] combined {bc}+{bd}: LOGO {rep['candidates']['combined']['score']:.4f}")
    eligible = {n: v for n, v in rep["candidates"].items() if n != "forensic16" and not np.isnan(v["score"])}
    if not eligible:
        raise ValueError("no candidate has a LOGO score: too few generator families or rows")
    top = max(v["score"] for v in eligible.values())
    tied = [n for n, v in eligible.items() if v["score"] >= top - 0.01]
    chosen = min(tied, key=lambda n: (eligible[n]["cost"], -eligible[n]["score"]))
    rep.update({"best_score": top, "tied_within_0.01": tied, "chosen": chosen, "rule": "max mean LOGO AUC (domains equal); ties within 0.01 -> cheapest"})
    os.makedirs(out, exist_ok=True)
    oof = grouped_cv(cands[chosen]["X"], y, groups, train_mask, rep["candidates"][chosen]["C"])
    np.save(os.path.join(out, "global_oof.npy"), oof.astype(np.float32))
    json.dump(rep, open(os.path.join(out, "selection_report.json"), "w"), indent=1)
    log(f"[select] chosen {chosen} (tied: {tied})")
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--features", nargs="+", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); select(a.features, a.out)
