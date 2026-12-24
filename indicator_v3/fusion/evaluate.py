"""Development comparison of fusion strategies (PROTOCOL_V2.md §4 'Fusion').

Grouped K-fold by source (all conditions and classes of a source stay together). In each fold every model is fitted on the
training rows of K_TRAIN conditions only. The operating point is the largest per-negative-class 97.5th percentile of the TRAINING
scores (per domain when a domain vector is given). Out-of-fold metrics:
  * AUC (AI-involved vs not), per condition
  * TPR at the operating point, per condition; the WORST-condition TPR is the selection quantity
  * FPR per negative class, per condition
Leave-one-condition-family-out (LOFO): fit with one signal family removed from training, evaluate on that family.
K_UNK rows are only ever evaluation rows (asserted)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from fusion.aawf import standard_set


def operating_point(s, y, cls, neg_classes, q=97.5):
    return max(np.percentile(s[(y == 0) & (cls == c)], q) for c in neg_classes if ((y == 0) & (cls == c)).any())


def evaluate(Z, C, fam, cond, y, cls, groups, k_train, neg_classes, names=None, folds=5, seed=0, lofo=True):
    Z, C, fam, cond, y, cls, groups = map(np.asarray, (Z, C, fam, cond, y, cls, groups))
    trainable = np.isin(cond, k_train)
    ug = np.unique(groups); perm = {g: i for i, g in enumerate(np.random.default_rng(seed).permutation(ug))}
    gid = np.array([perm[g] for g in groups])
    models = standard_set(Z.shape[1], names)
    oof = {m.name: np.full(len(y), np.nan) for m in models}; flag = {m.name: np.zeros(len(y), bool) for m in models}
    for tr, te in GroupKFold(folds).split(Z, y, gid):
        tr = tr[trainable[tr]]
        assert not np.isin(cond[tr], [c for c in np.unique(cond) if c not in k_train]).any()
        for m in standard_set(Z.shape[1], names):
            m.fit(Z[tr], C[tr], fam[tr], y[tr]); s_tr = m.score(Z[tr], C[tr]); t = operating_point(s_tr, y[tr], cls[tr], neg_classes)
            s = m.score(Z[te], C[te]); oof[m.name][te] = s; flag[m.name][te] = s > t
    res = {}
    for name in oof:
        per = {}
        for c in np.unique(cond):
            mk = cond == c
            if len(set(y[mk])) == 2:
                per[c] = {"auc": float(roc_auc_score(y[mk], oof[name][mk])), "tpr": float(flag[name][mk & (y == 1)].mean()),
                          "fpr": {k: float(flag[name][mk & (cls == k)].mean()) for k in neg_classes if (mk & (cls == k)).any()}}
        kt = [c for c in per if c in k_train]
        res[name] = {"per_condition": per, "worst_k_train_tpr": min(per[c]["tpr"] for c in kt),
                     "mean_k_train_auc": float(np.mean([per[c]["auc"] for c in kt])),
                     "worst_k_unk_tpr": min([per[c]["tpr"] for c in per if c not in k_train] or [np.nan])}
    if lofo:
        from processing.conditions import family
        res["_lofo"] = {}
        for f in sorted({family(c) for c in k_train if family(c) != "clean"}):
            keep = np.array([family(c) != f for c in cond]) & trainable; ev = np.array([family(c) == f for c in cond])
            out = {}
            for tr, te in GroupKFold(folds).split(Z, y, gid):
                trk = tr[keep[tr]]; tek = te[ev[te]]
                for m in standard_set(Z.shape[1], names):
                    m.fit(Z[trk], C[trk], fam[trk], y[trk]); t = operating_point(m.score(Z[trk], C[trk]), y[trk], cls[trk], neg_classes)
                    out.setdefault(m.name, []).extend((m.score(Z[tek], C[tek]) > t)[y[tek] == 1].tolist())
            res["_lofo"][f] = {k: float(np.mean(v)) for k, v in out.items()}
    return res


def choose(res):
    """Pre-specified choice: C* = best non-adaptive comparator by worst K_TRAIN TPR (ties: higher mean AUC)."""
    cand = {k: v for k, v in res.items() if not k.startswith("_") and k != "aawf"}
    return max(cand, key=lambda k: (round(cand[k]["worst_k_train_tpr"], 3), cand[k]["mean_k_train_auc"]))
