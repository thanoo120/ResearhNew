"""V3 Day 3: global photo-head candidates, Community Forensics comparison, nested thresholds, gates G3 and G4.

Frozen rules: config/v3_dev_criteria.json (draft 4, approved 2026-12-14; never changed after results). Day-3 operationalisation
(candidate grid, staged selection, CF cap and decision rule, training-condition sampling, family mapping): config/v3_day3_spec.json,
which must be APPROVED by the owner before any model is fitted (require_spec_approval). Development data only: every path passes
v3guard (the V3 pilot, V2 sealed data and restricted folders are refused); unseen-test families are refused (eval/families).

Data (feature folders in the V2 format): V2 traindev_v1 + v1_250src (reused, 15 conditions), their V3 codec extension (6 conditions,
features/run_extract_v3 v2_ext) and the V3 development store (18 conditions, v3_dev). Rows: role (v3data.role_of of the group)
== train for G3/G4; outer fold = sha256('aawf_v3|fold|' + group) % 5, inner fold = sha256('aawf_v3|inner|' + group) % 5.

Nested threshold (criteria common.nested_threshold): for outer fold i, fit on 4 inner folds of the outer training set, score the 5th
(clean negatives; Community Forensics negatives are always scored, whatever the CF fitting mode); per photo negative source the 95th
percentile (numpy 'higher'); t = max over the three sources; refit on the whole outer training set; flag outer-test score >= t.

Stages (resumable: one JSON per candidate under OUT/candidates/; a finished candidate is never refitted):
  families  family table (eval/families_v3) and the modern / GAN family lists, before any fit
  stage1    features x LR C grid (CF included, photo head), then the best CLIP feature + DINOv2 combined
  stage2    best stage-1 candidate: classifier (LR / MLP / gradient boosting), then CF mode (include / exclude / cap 25 %) by the spec rule,
            then head scope (photo-only / shared with graphics)
  final     chosen candidate: G3 (a)-(e) incl. GAN-family LOGO (reported), G4 (all K_TRAIN_V3 conditions), per-source tables
  probes    descriptive shortcut probes (forensic16, context/frequency statistics per source family; real-source identity probe)
Selection measure (PROTOCOL §7, fixed): mean over modern families of LOGO TPR at the nested threshold; ties within 0.01 -> cheaper."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import v3guard  # noqa: E402

SPEC_PATH = os.path.join(ROOT, "config", "v3_day3_spec.json")
NEG_SOURCES = ("open_images", "openfake_real", "community_forensics")
PARAMS_M = {"clip_b32": 88, "clip_l14": 304, "dino_s": 22, "dino_b": 86}
CLF_RANK = {"lr": 0, "mlp": 1, "hgb": 2}


# ------------------------------------------------------------------------------------------------------------ spec / approvals
def file_sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def load_spec(path=None):
    path = path or SPEC_PATH
    return json.load(open(path, encoding="utf-8")), file_sha(path)


def require_spec_approval(out_base, spec_sha):
    """The Day-3 spec must be approved by the owner: an APPROVED entry with this sha in config/approvals_v3.json, or the notebook's
    owner confirmation record OUT_BASE/day3_spec_approval.json (APPROVE_DAY3_SPEC = True) naming this sha."""
    ap = json.load(open(os.path.join(ROOT, "config", "approvals_v3.json"), encoding="utf-8"))["items"].get("day3_spec")
    if ap and ap.get("status") == "APPROVED" and ap.get("sha256") == spec_sha:
        return f"APPROVED (approvals_v3.json) {spec_sha[:12]}"
    p = os.path.join(out_base, "day3_spec_approval.json")
    if os.path.exists(p):
        r = json.load(open(p))
        if r.get("spec_sha256") == spec_sha and r.get("approved") is True:
            return f"APPROVED by owner in notebook {r.get('at')} {spec_sha[:12]}"
        raise PermissionError(f"{p} names another spec version ({str(r.get('spec_sha256'))[:12]}); the spec changed: approve it again")
    raise PermissionError("config/v3_day3_spec.json is not approved: read it, then set APPROVE_DAY3_SPEC = True in the notebook (or approve in chat)")


AMENDMENT_PATH = os.path.join(ROOT, "config", "v3_criteria_amendment_A1.json")
PLANNED_FIVE = ("sdxl", "flux", "pixart", "playground", "sd3")


def criteria_check():
    """The frozen criteria (unchanged file) and the owner-approved amendment A1 (G3 b family eligibility) must be the approved files."""
    import v3data
    return v3data.require("dev_criteria", "criteria_amendment_A1")


def amendment():
    return json.load(open(AMENDMENT_PATH, encoding="utf-8"))


def families_valid(fam_rep, min_planned=30):
    """A family record is valid only if the modern list is non-empty and every planned V3 generator family has >= 30 distinct images
    (amendment A1 planned_generators_check). An invalid record means broken data or metadata, never a result: nothing may be fitted on it."""
    A = fam_rep.get("amendment_A1", {}); five = A.get("planned_five_distinct_images") or {}
    why = []
    if not fam_rep.get("modern"):
        why.append("modern family list empty")
    if not A.get("primary_g3b_families"):
        why.append("A1 primary family list empty")
    low = {f: five.get(f, 0) for f in PLANNED_FIVE if five.get(f, 0) < min_planned}
    if low:
        why.append(f"planned families below {min_planned}: {low}")
    return not why, why


TRAINING_ARTIFACTS = ("families.json", "selection.json", "probes.json", "chosen_outer_scores.npz", "preflight.json", "candidates", "gates")


def quarantine_invalid(out, incident_id, reason, log=print):
    """Documented recovery (incident D3-001): move the training artifacts of OUT into OUT/incidents/<incident_id>/ with a record (sha256
    of every file, reason, time). Allowed only when the persisted families.json is INVALID (families_valid); a valid record is never
    moved (eligibility is fixed before model fitting). Feature folders are never touched."""
    import shutil
    fp = os.path.join(out, "families.json")
    if not os.path.exists(fp):
        raise FileNotFoundError(f"{fp}: nothing to quarantine")
    ok, why = families_valid(json.load(open(fp)))
    if ok:
        raise PermissionError("families.json is valid: it is not quarantined (eligibility fixed before fitting)")
    dest = os.path.join(out, "incidents", incident_id)
    if os.path.exists(dest):
        raise FileExistsError(f"{dest} exists: incident already recorded")
    os.makedirs(dest); moved = {}
    for name in TRAINING_ARTIFACTS:
        p = os.path.join(out, name)
        if not os.path.exists(p):
            continue
        files = [p] if os.path.isfile(p) else [os.path.join(dp, f) for dp, _, fs in os.walk(p) for f in fs]
        for q in files:
            moved[os.path.relpath(q, out).replace(os.sep, "/")] = file_sha(q)
        shutil.move(p, os.path.join(dest, name))
    rec = {"incident": incident_id, "reason": reason, "invalid_because": why, "moved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "files_sha256": moved, "note": "evidence preserved unchanged; the training restarts from the families stage on validated data"}
    json.dump(rec, open(os.path.join(dest, "incident.json"), "w"), indent=1)
    log(f"[quarantine] {len(moved)} files -> {dest} ({'; '.join(why)})")
    return rec


_PROTECTED_FUNCS = ("threshold", "rate", "make_clf", "kind_of", "final", "probes", "pick", "cf_decision", "families_valid")
_PROTECTED_METHODS = ("__init__", "_check_conditions", "_aug_rows", "_cf_cap", "fit_base", "nested", "families", "logo", "candidate")


def code_integrity():
    """The trainer must run as shipped: refuse if a method or function was replaced in this session (e.g. a notebook monkey-patch)."""
    mod = sys.modules[__name__]
    bad = [f"Experiment.{m}" for m in _PROTECTED_METHODS if Experiment.__dict__.get(m) is not _ORIG_METHODS.get(m)]
    bad += [f for f in _PROTECTED_FUNCS if getattr(mod, f, None) is not _ORIG_FUNCS.get(f)]
    bad += [f"Table.{m}" for m in ("__init__", "feature", "array") if Table.__dict__.get(m) is not _ORIG_TABLE.get(m)]
    if bad:
        raise RuntimeError(f"trainer code replaced in this session: {sorted(set(bad))}; restart the runtime (Runtime -> Restart session) "
                           "and run the notebook unmodified")
    return {"v3_train_sha256": file_sha(__file__)}


# ------------------------------------------------------------------------------------------------------------ folds, roles, kinds
def h8(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def outer_fold(g):
    return h8(f"aawf_v3|fold|{g}") % 5


def inner_fold(g):
    return h8(f"aawf_v3|inner|{g}") % 5


def kind_of(r):
    """(kind, negative source): kind in full / partial / neg / g_pos / g_neg / other (criteria common.photo_*)."""
    cell = str(r.get("cell", "")); ai = int(r.get("ai_involved", 0))
    if r.get("origin") == "v3_dev":
        return {"A": ("neg", "open_images"), "of_real": ("neg", "openfake_real"), "F": ("full", ""), "of_fake": ("full", ""),
                "P": ("partial", ""), "A_reenc": ("other", "")}.get(cell, ("other", ""))
    if r.get("domain") == "graphic":
        return ("g_pos" if ai else "g_neg"), ""
    return {"cf_real": ("neg", "community_forensics"), "of_real": ("neg", "openfake_real"), "v1_A": ("neg", "open_images"),
            "v1_N": ("neg", "open_images"), "cf_fake": ("full", ""), "of_fake": ("full", ""), "v1_F": ("full", ""),
            "v1_P": ("partial", "")}.get(cell, ("other", ""))


def pos_source(r):
    o = r.get("origin"); c = str(r.get("cell", ""))
    if o == "v3_dev":
        return f"v3_F:{r.get('generator')}" if c == "F" else "v3_openfake"
    return {"cf_fake": "v2_cf", "of_fake": "v2_openfake", "v1_F": "v1_F"}.get(c, c)


# ------------------------------------------------------------------------------------------------------------ data table
class Table:
    """All index rows of the feature folders, with meta arrays; features are pooled on demand for a row subset (memory-mapped)."""

    def __init__(self, folders, log=print, amendment=None):
        from global_head.select import pool  # noqa: F401  (checked importable)
        from global_head.v3_preflight import e1_excluded
        import v3data
        from eval.families import assert_no_unseen
        from eval.families_v3 import row_family
        self.folders, self.off, rows = [], [], []
        for f in folders:
            v3guard.check(f); self.folders.append(f); self.off.append(len(rows))
            rows += [json.loads(l) for l in open(v3guard.check(os.path.join(f, "index.jsonl")), encoding="utf-8")]
        self.off.append(len(rows)); assert_no_unseen(rows, "Day-3 training rows")
        self.n = len(rows); self.rows = rows
        k = [kind_of(r) for r in rows]; fam = [row_family(r) for r in rows]
        self.kind = np.array([a for a, _ in k]); self.src = np.array([b for _, b in k])
        self.fam = np.array([a for a, _ in fam]); self.gan = np.array([b for _, b in fam], bool)
        self.group = np.array([str(r["group"]) for r in rows]); self.cond = np.array([r["condition"] for r in rows])
        self.cfam = np.array([r.get("family", "") for r in rows]); self.img = np.array([str(r["sha256"]) for r in rows])
        self.y = np.array([int(r.get("ai_involved", 0)) for r in rows]); self.dom = np.array([r.get("domain", "photo") for r in rows])
        self.cf = np.array([str(r.get("cell", "")).startswith("cf_") for r in rows]); self.origin = np.array([r.get("origin", "v2") for r in rows])
        self.cell = np.array([str(r.get("cell", "")) for r in rows]); self.possrc = np.array([pos_source(r) if self.kind[i] == "full" else "" for i, r in enumerate(rows)])
        self.v3F = (self.origin == "v3_dev") & (self.cell == "F")
        R = v3data.rules(); groups = sorted(set(self.group))
        rmap = {g: v3data.role_of(g, R) for g in groups}; fo = {g: outer_fold(g) for g in groups}; fi = {g: inner_fold(g) for g in groups}
        self.role = np.array([rmap[g] for g in self.group]); self.ofold = np.array([fo[g] for g in self.group]); self.ifold = np.array([fi[g] for g in self.group])
        bad = [r["key"] for r, ro in zip(rows, self.role) if r.get("origin") == "v3_dev" and r.get("role") not in (None, ro)]
        if bad:
            raise ValueError(f"store role differs from role_of(group) for {len(bad)} rows, e.g. {bad[:3]}")
        self.clean = self.cond == "clean"
        # owner-approved eligibility amendment E1 only (incident D3-002); without it no row is excluded
        self.excluded = np.fromiter((e1_excluded(r, amendment) for r in rows), dtype=bool, count=self.n)
        self.amendment_sha = (amendment or {}).get("_sha256")
        # identical content under two identities (duplicated sha256, e.g. 3,750 V2 image rows vs 3,749 distinct sha256): the preflight
        # stops on any label / role / fold conflict; otherwise only the first identity (sorted) enters the universe, so the picture is
        # weighted once. The rows stay in the table (184,047 rows under E1).
        from global_head.v3_preflight import identity as _ident
        ids = [_ident(r, os.path.basename(os.path.normpath(self.folders[self.folder_of(j)]))) for j, r in enumerate(rows)]
        first = {}
        for j in np.argsort(np.array(ids, dtype=object), kind="stable"):
            if not self.excluded[j]:
                first.setdefault(self.img[j], ids[j])
        self.dup_drop = np.fromiter(((not self.excluded[j]) and first.get(self.img[j]) != ids[j] for j in range(self.n)), dtype=bool, count=self.n)
        if self.dup_drop.any():
            log(f"[table] duplicated sha256: {int(self.dup_drop.sum())} rows of a second identity kept in the table, weighted once (not in the universe)")
        if self.excluded.any():
            log(f"[table] amendment E1 {str(self.amendment_sha)[:12]}: {int(self.excluded.sum())} rows of "
                f"{len(set(self.img[self.excluded]))} images excluded from every universe")
        log(f"[table] {self.n} rows from {len(folders)} folders; images {len(set(self.img))}; roles "
            f"{ {r: int((self.role == r).sum()) for r in ('train', 'calibration', 'dev_eval')} }")

    def folder_of(self, i):
        return int(np.searchsorted(self.off, i, side="right") - 1)

    def array(self, key, rows):
        """Raw stored array `key` for global row indices (sorted), concatenated over folders."""
        rows = np.asarray(rows); out = []
        for fi, f in enumerate(self.folders):
            a, b = self.off[fi], self.off[fi + 1]; sel = rows[(rows >= a) & (rows < b)] - a
            if len(sel):
                out.append(np.asarray(np.load(v3guard.check(os.path.join(f, key + ".npy")), mmap_mode="r")[sel]))
        return np.concatenate(out) if out else np.zeros((0,))

    def feature(self, spec_keys, rows):
        from global_head.select import pool
        return np.concatenate([pool(self.array(k, rows)) for k in spec_keys], 1).astype(np.float32)


# ------------------------------------------------------------------------------------------------------------ classifiers
class LRClf:
    """L2 logistic regression on standardised features (V2 objective): TorchLR on the GPU, sklearn otherwise. Score = logit."""
    name = "lr"

    def __init__(self, C, seed=0):
        self.C = C

    def fit(self, X, y):
        try:
            import torch
            cuda = torch.cuda.is_available()
        except ImportError:
            cuda = False
        if cuda:
            from global_head.select import TorchLR
            self.m = TorchLR(self.C).fit(X, y)
        else:
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            self.m = make_pipeline(StandardScaler(), LogisticRegression(C=self.C, max_iter=3000)).fit(X, y)
        return self

    def score(self, X):
        return np.asarray(self.m.decision_function(np.asarray(X, np.float32)), np.float64)


class MLPClf:
    """One hidden layer (256, ReLU, dropout 0.2) on standardised features; AdamW lr 1e-3, weight decay 1e-4, 30 epochs, batch 512,
    fixed seed. Score = logit."""
    name = "mlp"

    def __init__(self, seed=0, epochs=30, hidden=256):
        self.seed, self.epochs, self.hidden = seed, epochs, hidden

    def fit(self, X, y):
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.manual_seed(self.seed); g = torch.Generator().manual_seed(self.seed)
        X = np.asarray(X, np.float32); self.mu = X.mean(0); self.sd = X.std(0) + 1e-6
        Xt = torch.from_numpy((X - self.mu) / self.sd); yt = torch.from_numpy(np.asarray(y, np.float32))
        self.net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], self.hidden), torch.nn.ReLU(), torch.nn.Dropout(0.2),
                                       torch.nn.Linear(self.hidden, 1)).to(dev)
        opt = torch.optim.AdamW(self.net.parameters(), lr=1e-3, weight_decay=1e-4); n = len(Xt)
        self.net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n, generator=g)
            for i in range(0, n, 512):
                b = perm[i:i + 512]; opt.zero_grad()
                loss = torch.nn.functional.binary_cross_entropy_with_logits(self.net(Xt[b].to(dev))[:, 0], yt[b].to(dev)); loss.backward(); opt.step()
        self.net.eval(); self.dev = dev
        return self

    def score(self, X):
        import torch
        X = (np.asarray(X, np.float32) - self.mu) / self.sd; out = []
        with torch.no_grad():
            for i in range(0, len(X), 8192):
                out.append(self.net(torch.from_numpy(X[i:i + 8192]).to(self.dev))[:, 0].float().cpu().numpy())
        return np.concatenate(out).astype(np.float64) if out else np.zeros(0)


class HGBClf:
    """PCA to 64 dimensions (randomised, seed 0) on standardised features, then HistGradientBoostingClassifier(max_iter 200, learning rate
    0.1, 31 leaves, no early stopping, seed 0). Score = decision function."""
    name = "hgb"

    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, X, y):
        from sklearn.decomposition import PCA
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        k = int(min(64, X.shape[1], max(2, len(X) - 1)))
        self.m = make_pipeline(StandardScaler(), PCA(k, svd_solver="randomized", random_state=self.seed),
                               HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, early_stopping=False,
                                                              random_state=self.seed)).fit(np.asarray(X, np.float32), y)
        return self

    def score(self, X):
        return np.asarray(self.m.decision_function(np.asarray(X, np.float32)), np.float64)


def make_clf(c):
    return {"lr": lambda: LRClf(c["C"]), "mlp": lambda: MLPClf(), "hgb": lambda: HGBClf()}[c["clf"]]()


# ------------------------------------------------------------------------------------------------------------ the experiment
def threshold(scores, src, sources=NEG_SOURCES):
    """Criteria nested threshold from inner out-of-fold scores of clean negatives: max over sources of the 95th percentile ('higher')."""
    per = {}
    for s in sources:
        v = scores[src == s]
        if not len(v):
            raise ValueError(f"no inner out-of-fold scores for negative source {s}: the three sources always take part")
        per[s] = {"p95": float(np.percentile(v, 95, method="higher")), "n": int(len(v))}
    return max(p["p95"] for p in per.values()), per


def rate(flags):
    flags = np.asarray(flags, bool); n = int(flags.size); k = int(flags.sum())
    return {"k": k, "n": n, "rate": (k / n) if n else None, "evaluable": n >= 30}


class Experiment:
    def __init__(self, T, spec, out, log=print, v2=None):
        self.T, self.S, self.out, self.log, self.v2 = T, spec, out, log, v2
        os.makedirs(os.path.join(out, "candidates"), exist_ok=True); os.makedirs(os.path.join(out, "gates"), exist_ok=True)
        conds = set(spec["training"]["conditions"])
        heads = ("full", "neg", "g_pos", "g_neg")
        excl = getattr(T, "excluded", np.zeros(T.n, bool)) | getattr(T, "dup_drop", np.zeros(T.n, bool))
        self.U = np.where((T.role == "train") & np.isin(T.cond, list(conds)) & np.isin(T.kind, heads) & ~excl)[0]     # the universe, sorted
        self.u = {k: getattr(T, k)[self.U] for k in ("kind", "src", "fam", "gan", "group", "cond", "cfam", "img", "y", "dom", "cf", "ofold",
                                                     "ifold", "clean", "v3F", "possrc", "cell")}
        if not len(self.U) or not (self.u["kind"] == "full").any() or not (self.u["kind"] == "neg").any():
            raise RuntimeError(f"training universe has {len(self.U)} rows ({int((self.u['kind'] == 'full').sum())} full-AI, "
                               f"{int((self.u['kind'] == 'neg').sum())} negative): roles, conditions or kinds do not match the data; stop before any fit")
        self._check_conditions(conds)
        self.aug = self._aug_rows(spec["training"]["augment_per_image"], sorted(conds - {"clean"}))
        self._X = {}; self.cfkeep = self._cf_cap(spec["community_forensics"]["cap_fraction"])
        for k, v in (("aug", self.aug), ("cfkeep", self.cfkeep), *((k, self.u[k]) for k in ("gan", "cf", "clean", "v3F"))):
            if v.dtype != bool or v.shape != (len(self.U),):
                raise TypeError(f"mask {k}: dtype {v.dtype}, shape {v.shape}; expected bool ({len(self.U)},)")

    # -- data checks and fitting masks
    def _check_conditions(self, conds):
        u = self.u; per = {}
        for im, c in zip(u["img"], u["cond"]):
            per.setdefault(im, set()).add(c)
        miss = {im: sorted(conds - s) for im, s in per.items() if s != conds}
        if miss:
            raise ValueError(f"{len(miss)} train-role images lack some K_TRAIN_V3 conditions, e.g. {list(miss.items())[:2]}: extraction incomplete")

    def _aug_rows(self, k, nonclean):
        """Training rows per image: clean + the k non-clean K_TRAIN_V3 conditions with the smallest sha256('aawf_v3|aug|' + image + '|' + c)."""
        keep = {}
        for im in set(self.u["img"]):
            keep[im] = set(sorted(nonclean, key=lambda c: h8(f"aawf_v3|aug|{im}|{c}"))[:k]) | {"clean"}
        # np.fromiter with dtype bool: a list comprehension through np.array gives float64 when the list is empty (incident D3-001)
        return np.fromiter((c in keep[im] for im, c in zip(self.u["img"], self.u["cond"])), dtype=bool, count=len(self.u["img"]))

    def _cf_cap(self, q):
        """CF cap (spec): keep CF groups in sha256('aawf_v3|cfcap|' + group) order until CF negative images are at most q of the photo
        negative images in the train-role fitting pool; the same group cut applies to CF fake groups. Returns a keep mask over U."""
        u = self.u; neg_img = {im for im, k, c in zip(u["img"], u["kind"], u["cf"]) if k == "neg" and not c}
        cf_groups = sorted({g for g, c in zip(u["group"], u["cf"]) if c}, key=lambda g: h8(f"aawf_v3|cfcap|{g}"))
        cf_neg_by_g = {}
        for g, im, k, c in zip(u["group"], u["img"], u["kind"], u["cf"]):
            if c and k == "neg":
                cf_neg_by_g.setdefault(g, set()).add(im)
        allowed = int(np.floor(q / (1 - q) * len(neg_img))); kept, n = set(), 0
        for g in cf_groups:
            add = len(cf_neg_by_g.get(g, ()))
            if n + add > allowed:
                continue
            kept.add(g); n += add
        cf_fake_groups = [g for g in cf_groups if g not in cf_neg_by_g]
        frac = n / max(1, sum(len(v) for v in cf_neg_by_g.values()))
        kept |= set(cf_fake_groups[:int(round(frac * len(cf_fake_groups)))])
        self.cf_cap_info = {"cap_fraction": q, "non_cf_negative_images": len(neg_img), "cf_negative_images_kept": n,
                            "cf_negative_images_total": sum(len(v) for v in cf_neg_by_g.values()), "cf_fake_groups_kept": int(round(frac * len(cf_fake_groups))),
                            "cf_fake_groups_total": len(cf_fake_groups)}
        return ~u["cf"] | np.isin(u["group"], list(kept))

    def fit_base(self, c):
        u = self.u; m = np.asarray(self.aug, dtype=bool).copy() if self.aug.dtype == bool else None
        if m is None:
            raise TypeError(f"augmentation mask dtype {self.aug.dtype}: expected bool")
        m &= np.isin(u["kind"], ["full", "neg"] + (["g_pos", "g_neg"] if c["head"] == "shared" else []))
        if c["head"] == "photo":
            m &= u["dom"] == "photo"
        if c["cf"] == "exclude":
            m &= ~u["cf"]
        elif c["cf"] == "cap25":
            m &= self.cfkeep
        return m

    def X(self, feature):
        if feature not in self._X:
            keys = self.S["features"][feature] if not feature.startswith("combined:") else \
                sum((self.S["features"][f] for f in feature.split(":", 1)[1].split("+")), [])
            t = time.time(); self._X[feature] = self.T.feature(keys, self.U); self.log(f"[features] {feature} {self._X[feature].shape} in {time.time() - t:.0f} s")
        return self._X[feature]

    # -- nested procedure
    def nested(self, c, fam=None, degraded=False):
        u = self.u; X = self.X(c["feature"]); y = u["y"]; base = self.fit_base(c); neg_clean = (u["kind"] == "neg") & u["clean"]
        excl = np.isin(u["kind"], ["full", "g_pos"]) & (u["fam"] == fam) if fam else np.zeros(len(u["y"]), bool)
        res = {"t": [], "per_source": [], "rows": [], "scores": [], "fold": []}
        for i in range(5):
            otr = u["ofold"] != i; fit = base & otr & ~excl; thr = otr & neg_clean; inner = np.full(len(y), np.nan)
            for j in range(5):
                m = fit & (u["ifold"] != j); te = thr & (u["ifold"] == j)
                if len(np.unique(y[m])) < 2:
                    raise ValueError(f"fold {i}/{j}: one class in the fitting rows")
                inner[te] = make_clf(c).fit(X[m], y[m]).score(X[te])
            t, per = threshold(inner[thr], u["src"][thr])
            clf = make_clf(c).fit(X[fit], y[fit])
            test = (u["ofold"] == i) & (u["kind"] == "neg") | (u["ofold"] == i) & (u["kind"] == "full") & ((u["fam"] == fam) if fam else True)
            test &= (u["dom"] == "photo") & (True if degraded else u["clean"])
            idx = np.where(test)[0]; s = clf.score(X[idx])
            res["t"].append(float(t)); res["per_source"].append(per); res["rows"].append(idx); res["scores"].append(s); res["fold"].append(np.full(len(idx), i))
        for k in ("rows", "scores", "fold"):
            res[k] = np.concatenate(res[k])
        res["flag"] = res["scores"] >= np.array(res["t"])[res["fold"]]
        return res

    def metrics_main(self, r):
        u = self.u; rows, flag = r["rows"], r["flag"]; cl = u["clean"][rows]
        a = {s: rate(flag[cl & (u["src"][rows] == s) & (u["kind"][rows] == "neg")]) for s in NEG_SOURCES}
        pos = cl & (u["kind"][rows] == "full")
        c = rate(flag[pos & u["v3F"][rows]])
        per_pos = {p: rate(flag[pos & (u["possrc"][rows] == p)]) for p in sorted(set(u["possrc"][rows][pos]))}
        return {"a_fpr_per_source": a, "c_oi_pairs_tpr": c, "tpr_all_full": rate(flag[pos]), "tpr_per_positive_source": per_pos,
                "thresholds": r["t"], "threshold_per_source": r["per_source"]}

    def families(self):
        u = self.u; m = (u["kind"] == "full") & u["clean"] & (u["dom"] == "photo"); fams = {}
        for f, g, im in zip(u["fam"][m], u["gan"][m], u["img"][m]):
            d = fams.setdefault(f, {"images": set(), "gan": bool(g)}); d["images"].add(im)
        tab = {f: {"train_role_images": len(d["images"]), "gan": d["gan"]} for f, d in sorted(fams.items())}
        mn = self.S["selection"]["modern_min_images"]
        modern = sorted(f for f, d in tab.items() if not d["gan"] and d["train_role_images"] >= mn)
        gan = sorted(f for f, d in tab.items() if d["gan"] and d["train_role_images"] >= mn)
        return tab, modern, gan

    @staticmethod
    def amended_lists(tab, modern):
        """Amendment A1: primary G3 (b) families = modern families with >= 30 DISTINCT eligible images (counted above per sha256 of
        train-role clean photo full-AI rows, so augmented versions never count); the rest of the modern families are descriptive."""
        k = amendment()["rule"]["min_distinct_images"]
        prim = [f for f in modern if tab[f]["train_role_images"] >= k]; small = [f for f in modern if tab[f]["train_role_images"] < k]
        five = {f: tab.get(f, {}).get("train_role_images", 0) for f in PLANNED_FIVE}
        return prim, small, five, all(v >= k for v in five.values())

    def logo(self, c, fams):
        out = {}
        for f in fams:
            r = self.nested(c, fam=f); u = self.u; rows = r["rows"]
            pos = (u["kind"][rows] == "full") & (u["fam"][rows] == f)
            out[f] = rate(r["flag"][pos]) | {"thresholds": r["t"]}
        return out

    # -- one candidate (resumable)
    def candidate(self, c, modern):
        p = os.path.join(self.out, "candidates", re.sub(r"[^A-Za-z0-9._-]+", "_", c["name"]) + ".json")
        if os.path.exists(p):
            rep = json.load(open(p))
            if rep.get("spec_sha256") == self.S["_sha"] and rep.get("modern_families") == modern:
                return rep
        t0 = time.time(); main = self.nested(c); lg = self.logo(c, modern)
        tprs = [v["rate"] for v in lg.values()]
        rep = {"candidate": c, "spec_sha256": self.S["_sha"], "modern_families": modern, "main": self.metrics_main(main), "logo": lg,
               "M": float(np.mean(tprs)) if tprs else None, "logo_min": float(np.min(tprs)) if tprs else None,
               "cost": [self._cost_feature(c["feature"]), CLF_RANK[c["clf"]]], "seconds": round(time.time() - t0, 1)}
        json.dump(rep, open(p + ".part", "w"), indent=1, default=float); os.replace(p + ".part", p)
        self.log(f"[cand] {c['name']}: M {rep['M']:.4f} min {rep['logo_min']:.3f}; FPR " +
                 ", ".join(f"{s} {v['rate']:.3f}" for s, v in rep["main"]["a_fpr_per_source"].items()) + f"; V3-F TPR {rep['main']['c_oi_pairs_tpr']['rate']:.3f} ({rep['seconds']} s)")
        return rep

    @staticmethod
    def _cost_feature(feature):
        if feature.startswith("combined:"):
            return sum(Experiment._cost_feature(f) for f in feature.split(":", 1)[1].split("+"))
        bb = "_".join(feature.split("_")[:2]); return PARAMS_M.get(bb, 100) * (6 if "multi" in feature else 1)


def cand(feature, clf, C=None, cf="include", head="photo"):
    n = f"{feature}|{clf}" + (f"|C{C:g}" if clf == "lr" else "") + f"|cf-{cf}|{head}"
    return {"name": n, "feature": feature, "clf": clf, "C": C, "cf": cf, "head": head}


def pick(reps, tie=0.01):
    """Selection measure M (higher is better); candidates within `tie` of the best -> the cheapest (backbone cost, classifier rank)."""
    ok = [r for r in reps if r["M"] is not None]
    top = max(r["M"] for r in ok); tied = [r for r in ok if r["M"] >= top - tie]
    return min(tied, key=lambda r: (r["cost"][0], r["cost"][1], -r["M"])), [r["candidate"]["name"] for r in tied]


def cf_decision(reps_by_mode, rule):
    """CF rule (spec community_forensics.decision): a mode with CF in fitting (include / cap25) is admissible only if, against exclude,
    M is not lower by more than `m_tol` and no negative source's FPR is higher by more than `fpr_tol`; among exclude and the admissible
    modes the highest M wins, ties within `tie` go to the first in `tie_order` (less CF first)."""
    ex = reps_by_mode["exclude"]; adm = {"exclude": ex}; why = {}
    for m in ("cap25", "include"):
        r = reps_by_mode[m]; dM = r["M"] - ex["M"]
        dF = {s: r["main"]["a_fpr_per_source"][s]["rate"] - ex["main"]["a_fpr_per_source"][s]["rate"] for s in NEG_SOURCES}
        ok = dM >= -rule["m_tol"] and all(v <= rule["fpr_tol"] for v in dF.values())
        why[m] = {"delta_M": dM, "delta_fpr": dF, "admissible": ok}
        if ok:
            adm[m] = r
    top = max(r["M"] for r in adm.values())
    chosen = next(m for m in rule["tie_order"] if m in adm and adm[m]["M"] >= top - rule["tie"])
    return chosen, why


# ------------------------------------------------------------------------------------------------------------ stages
def run(folders, out, v2_bundle=None, stages=("families", "stage1", "stage2", "final", "probes"), log=print, approval_base=None,
        preflight_expected="spec", eligibility="approved"):
    S, sha = load_spec(); S["_sha"] = sha
    if preflight_expected == "spec":
        from global_head.v3_preflight import EXPECTED_ROWS as preflight_expected
    crit = criteria_check(); appr = require_spec_approval(approval_base or os.path.dirname(out), sha)
    log(f"[day3] criteria {crit}; spec {appr}")
    code = code_integrity()
    os.makedirs(out, exist_ok=True)
    from global_head import v3_preflight as PF
    fp = os.path.join(out, "families.json")
    if os.path.exists(fp) and not families_valid(json.load(open(fp)))[0]:
        raise RuntimeError(f"{fp} is INVALID ({families_valid(json.load(open(fp)))[1]}): preserve it with "
                           "VT.quarantine_invalid(out, 'D3-001', reason) (documented recovery), then rerun")
    # eligibility="approved": the owner-approved E1 (None if not approved); synthetic tests pass an amendment dict or None explicitly
    E1 = PF.eligibility_amendment(approval_base=approval_base or os.path.dirname(out)) if eligibility == "approved" else eligibility
    log(f"[day3] eligibility amendment E1: {'APPROVED ' + E1['_sha256'][:12] + ' (' + E1['_approved'] + ')' if E1 else 'not approved (no image excluded)'}")
    pf = PF.run(folders, out, conditions=S["training"]["conditions"], expected_rows=preflight_expected, log=log, amendment=E1)
    if not pf["pass"]:
        raise RuntimeError(f"preflight FAILED ({len(pf['problems'])} problems; {out}/preflight.json): no family list written, no model fitted")
    T = Table(folders, log, amendment=E1)
    v2 = None
    if v2_bundle:
        from eval.v2_comparator import V2Photo
        v2 = V2Photo(v2_bundle)
    E = Experiment(T, S, out, log, v2)
    tab, modern, gan = E.families()
    fam_rep = {"spec_sha256": sha, "criteria": crit, "code": code, "preflight": {"pass": True, "rows_by_origin": pf["rows_by_origin"]},
               "eligibility_amendment_E1": pf.get("amendment_E1"), "families": tab, "modern": modern, "gan": gan, "cf_cap": E.cf_cap_info,
               "universe_rows": int(len(E.U)), "fit_rows_per_image": 1 + S["training"]["augment_per_image"],
               "not_evaluable_modern_families_n_lt_30": [f for f in modern if tab[f]["train_role_images"] < 30]}
    prim, small, five, five_ok = E.amended_lists(tab, modern)
    fam_rep["amendment_A1"] = {"primary_g3b_families": prim, "descriptive_small_families": small, "planned_five_distinct_images": five,
                               "planned_five_each_ge_30": five_ok, "rule": amendment()["rule"]["primary_g3b_families"],
                               "fixed_before_any_model_result": True}
    ok, why = families_valid(fam_rep)
    if not ok:
        raise RuntimeError(f"family lists invalid ({why}): data or metadata error; families.json NOT written, no model fitted")
    if os.path.exists(fp):                       # eligibility is fixed from counts at the first run; a later run may not change it
        old = json.load(open(fp))
        if (old.get("eligibility_amendment_E1") or {}).get("sha256") != (fam_rep["eligibility_amendment_E1"] or {}).get("sha256"):
            raise RuntimeError("families.json was written under another eligibility amendment state: eligibility is fixed before fitting; stop")
        for k in ("modern", "gan"):
            if old.get(k) != fam_rep[k]:
                raise RuntimeError(f"families.json {k} differs from the first run: eligibility is fixed before model fitting; stop")
        if old.get("amendment_A1", {}).get("primary_g3b_families") not in (None, prim):
            raise RuntimeError("amended G3 (b) family list differs from the first run; stop")
        fam_rep["first_written"] = old.get("first_written", old.get("written"))
    fam_rep["written"] = time.strftime("%Y-%m-%dT%H:%M:%S"); fam_rep.setdefault("first_written", fam_rep["written"])
    json.dump(fam_rep, open(fp + ".part", "w"), indent=1); os.replace(fp + ".part", fp)
    log(f"[families] modern {[(f, tab[f]['train_role_images']) for f in modern]}; GAN {gan}; A1 primary {prim}; descriptive (10-29) {small}; "
        f"planned five {five}")
    if stages == ("families",):
        return fam_rep
    sel = {"spec_sha256": sha, "criteria": crit}
    sp = os.path.join(out, "selection.json")
    if "stage1" in stages:
        G = S["selection"]; reps = [E.candidate(cand(f, "lr", C), modern) for f in G["stage1_features"] for C in G["lr_C"]]
        clip = [r for r in reps if r["candidate"]["feature"].startswith("clip")]; best_clip, _ = pick(clip)
        comb = f"combined:{best_clip['candidate']['feature']}+{G['combine_with']}"
        reps += [E.candidate(cand(comb, "lr", C), modern) for C in G["lr_C"]]
        w1, tied1 = pick(reps); sel["stage1"] = {"candidates": [r["candidate"]["name"] for r in reps], "winner": w1["candidate"], "tied": tied1}
        json.dump(sel, open(sp, "w"), indent=1)
    if "stage2" in stages:
        sel = json.load(open(sp)); w1 = sel["stage1"]["winner"]; f, C = w1["feature"], w1["C"]
        r_lr = E.candidate(cand(f, "lr", C), modern); r_mlp = E.candidate(cand(f, "mlp"), modern); r_hgb = E.candidate(cand(f, "hgb"), modern)
        w2a, tied2a = pick([r_lr, r_mlp, r_hgb]); c2 = w2a["candidate"]
        modes = {m: E.candidate(cand(f, c2["clf"], c2["C"], cf=m), modern) for m in ("include", "exclude", "cap25")}
        cfm, why = cf_decision(modes, S["community_forensics"]["decision"]); w2b = modes[cfm]
        sh = E.candidate(cand(f, c2["clf"], c2["C"], cf=cfm, head="shared"), modern)
        w2c = sh if sh["M"] > w2b["M"] + S["selection"]["tie"] else w2b
        sel["stage2"] = {"classifier": {"winner": c2, "tied": tied2a}, "cf": {"chosen": cfm, "comparison": why, "cap": E.cf_cap_info},
                         "head": {"photo_M": w2b["M"], "shared_M": sh["M"], "chosen": w2c["candidate"]["head"]}}
        sel["chosen"] = w2c["candidate"]; json.dump(sel, open(sp, "w"), indent=1, default=float)
        log(f"[select] chosen {w2c['candidate']['name']} (M {w2c['M']:.4f}); CF mode {cfm}")
    if "final" in stages:
        sel = json.load(open(sp)); final(E, sel["chosen"], modern, gan, out, log)
    if "probes" in stages:
        probes(E, out, log)
    return json.load(open(sp)) if os.path.exists(sp) else fam_rep


def final(E, c, modern, gan, out, log):
    """G3 (a)-(e) and G4 for the chosen candidate (criteria; thresholds never chosen on degraded images)."""
    u = E.u; rep = E.candidate(c, modern); main = E.nested(c, degraded=True); rows, flag, fold = main["rows"], main["flag"], main["fold"]
    cl = u["clean"][rows]; full = u["kind"][rows] == "full"; neg = u["kind"][rows] == "neg"
    gan_logo = E.logo(c, gan)
    # G3 (a)-(c)
    a = {s: rate(flag[cl & neg & (u["src"][rows] == s)]) for s in NEG_SOURCES}
    cc = rate(flag[cl & full & u["v3F"][rows]])
    lg = rep["logo"]; tprs = {f: v["rate"] for f, v in lg.items()}; ne = [f for f, v in lg.items() if not v["evaluable"]]
    tab, _, _ = E.families(); prim, small, five, five_ok = E.amended_lists(tab, modern)
    pm, pn = (float(np.mean([tprs[f] for f in prim])), float(np.min([tprs[f] for f in prim]))) if prim else (None, None)
    g3 = {"gate": "G3", "candidate": c, "spec_sha256": E.S["_sha"],
          "a_fpr_per_source": a, "a_met": all(v["evaluable"] and v["rate"] <= 0.07 for v in a.values()),
          "b_logo": lg,
          "b_original_rule": {"families": sorted(tprs), "mean": float(np.mean(list(tprs.values()))), "min": float(np.min(list(tprs.values()))),
                              "not_evaluable_families": ne,
                              "met": (not ne) and float(np.mean(list(tprs.values()))) >= 0.60 and float(np.min(list(tprs.values()))) >= 0.30,
                              "rule": "criteria draft 4 as frozen: all modern families (>= 10 images); any family with n < 30 not evaluable = NOT MET"},
          "b_amended_A1": {"families": prim, "mean": pm, "min": pn, "met": bool(prim) and pm >= 0.60 and pn >= 0.30,
                           "descriptive_small_families": {f: lg[f] for f in small}, "planned_five_distinct_images": five, "planned_five_each_ge_30": five_ok,
                           "rule": "amendment A1 (approved 2026-12-16): modern families with >= 30 distinct eligible images; targets 0.60 / 0.30 unchanged"},
          "c_oi_pairs_tpr": cc, "c_met": cc["evaluable"] and cc["rate"] >= 0.70,
          "gan_families_logo_reported": gan_logo, "tpr_per_positive_source": rep["main"]["tpr_per_positive_source"]}
    # G3 (d), (e): frozen V2 photo head on the same outer-test rows
    if E.v2 is not None:
        Xv = E.X("clip_l14_multi"); s2 = E.v2.scores(Xv); neg_clean = (u["kind"] == "neg") & u["clean"] & (u["dom"] == "photo")
        f2 = np.zeros(len(u["y"]), bool); t2 = []
        for i in range(5):
            t, per = threshold(s2[(u["ofold"] != i) & neg_clean], u["src"][(u["ofold"] != i) & neg_clean]); t2.append({"t": t, "per_source": per})
            f2 |= (u["ofold"] == i) & (s2 >= t)
        test = np.zeros(len(u["y"]), bool); test[rows[cl]] = True
        v2c = rate(f2[test & u["v3F"]])
        g3["d_v2_same_procedure"] = {"c_v2": v2c, "thresholds": t2, "a_fpr_v2": {s: rate(f2[test & neg_clean & (u["src"] == s)]) for s in NEG_SOURCES}}
        g3["d_improvement"] = (cc["rate"] - v2c["rate"]) if (cc["rate"] is not None and v2c["rate"] is not None) else None
        g3["d_met"] = g3["d_improvement"] is not None and cc["evaluable"] and v2c["evaluable"] and g3["d_improvement"] >= 0.20
        od = E.v2.original_decision(Xv)
        g3["e_v2_original_operating_point"] = {"reported_not_gated": True, "info": E.v2.info(), "tpr_v3_F": rate(od[test & u["v3F"]]),
                                               "fpr_per_source": {s: rate(od[test & neg_clean & (u["src"] == s)]) for s in NEG_SOURCES}}
        g3["d_note"] = ("V2-reused negatives (CF, V1 A/N, V2 OpenFake) were in the frozen V2 head's own training data, so its scores on them "
                        "are in-sample; this can only lower its threshold and favour the V2 head in (d).")
    else:
        g3["d_met"] = None; g3["d_note"] = "V2 bundle not given: (d)/(e) not evaluated = NOT MET"
    g3["b_met"] = g3["b_amended_A1"]["met"]                                   # primary verdict (amendment A1)
    g3["pass"] = bool(g3["a_met"] and g3["b_met"] and g3["c_met"] and g3["d_met"])
    g3["pass_original_rule"] = bool(g3["a_met"] and g3["b_original_rule"]["met"] and g3["c_met"] and g3["d_met"])
    json.dump(g3, open(os.path.join(out, "gates", "G3.json"), "w"), indent=1, default=float)
    # G4
    t_clean = np.array(main["t"])[fold]; conds = sorted(set(u["cond"][rows]) - {"clean"})
    tpr_clean = rate(flag[cl & full]); drops = {}
    for c_ in conds:
        m = (u["cond"][rows] == c_) & full; r = rate(flag[m]); drops[c_] = {"tpr": r, "drop": (tpr_clean["rate"] - r["rate"]) if r["n"] else None}
    # criteria G4 condition families: jpeg, webp, avif, resize, crop, blur, noise, combined ('+' chains = combined)
    cf4 = np.array(["combined" if "+" in c_ else f_ for c_, f_ in zip(u["cond"][rows], u["cfam"][rows])])
    fams = sorted(set(cf4) - {"clean"})
    fpr = {s: {f: rate(flag[neg & (u["src"][rows] == s) & (cf4 == f)]) for f in fams} for s in NEG_SOURCES}
    med = float(np.median([d["drop"] for d in drops.values() if d["drop"] is not None]))
    g4 = {"gate": "G4", "candidate": c, "spec_sha256": E.S["_sha"], "tpr_clean_all_full": tpr_clean, "per_condition": drops, "median_drop": med,
          "fpr_source_x_family": fpr, "condition_families": fams, "threshold_note": "clean nested threshold of each outer fold (criteria G4.threshold_note)",
          "pass": bool(med <= 0.15 and all(v["evaluable"] and v["rate"] <= 0.10 for d in fpr.values() for v in d.values()))}
    json.dump(g4, open(os.path.join(out, "gates", "G4.json"), "w"), indent=1, default=float)
    ids = np.array([E.T.rows[E.U[i]].get("key", E.T.rows[E.U[i]]["sha256"]) for i in rows])
    np.savez_compressed(os.path.join(out, "chosen_outer_scores.npz"), row=E.U[rows], score=main["scores"], fold=fold, t=t_clean, flag=flag,
                        cond=u["cond"][rows], ident=ids)
    log(f"[G3] {'PASS' if g3['pass'] else 'NOT MET'} (original rule: {'PASS' if g3['pass_original_rule'] else 'NOT MET'}): a {g3['a_met']} "
        f"b(A1) {g3['b_met']} b(original) {g3['b_original_rule']['met']} c {g3['c_met']} d {g3['d_met']}; "
        f"[G4] {'PASS' if g4['pass'] else 'NOT MET'} (median drop {med:.3f})")
    return g3, g4


def probes(E, out, log):
    """Descriptive only (criteria G2.limitation): low-level / frequency real-vs-fake separability per source family on train-role clean
    rows (grouped 5-fold LR AUC), and the real-source identity probe among negatives (CLIP L/14 multicrop)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    T = E.T; u = E.u; base = u["clean"] & (u["dom"] == "photo")
    fam_def = {"v3_oi_pairs": (u["cell"] == "A") | u["v3F"], "openfake": np.isin(u["cell"], ["of_real", "of_fake"]),
               "community_forensics": np.isin(u["cell"], ["cf_real", "cf_fake"]), "v1": np.isin(u["cell"], ["v1_A", "v1_N", "v1_F"])}
    rep = {"note": "descriptive; not a gate", "families": {}}
    for key in ("forensic16", "context"):
        Xall = T.array(key, E.U).astype(np.float32).reshape(len(E.U), -1)
        for name, m in fam_def.items():
            idx = np.where(base & m)[0]
            if len(np.unique(u["y"][idx])) < 2:
                continue
            p = np.full(len(idx), np.nan)
            for i in range(5):
                tr, te = u["ofold"][idx] != i, u["ofold"][idx] == i
                if len(np.unique(u["y"][idx][tr])) == 2 and te.any():
                    p[te] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(Xall[idx][tr], u["y"][idx][tr]).predict_proba(Xall[idx][te])[:, 1]
            ok = ~np.isnan(p)
            rep["families"].setdefault(name, {})[key] = {"auc": float(roc_auc_score(u["y"][idx][ok], p[ok])), "n": int(ok.sum())}
    X = E.X("clip_l14_multi"); idx = np.where(base & (u["kind"] == "neg"))[0]; ys = u["src"][idx]; pred = np.empty(len(idx), object)
    for i in range(5):
        tr, te = u["ofold"][idx] != i, u["ofold"][idx] == i
        pred[te] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.01)).fit(X[idx][tr], ys[tr]).predict(X[idx][te])
    vals, cnt = np.unique(ys, return_counts=True)
    rep["real_source_probe"] = {"accuracy": float((pred == ys).mean()), "majority_baseline": float(cnt.max() / cnt.sum()),
                                "n": {str(v): int(c) for v, c in zip(vals, cnt)}, "day1_reference": {"accuracy": 0.978, "baseline": 0.472}}
    json.dump(rep, open(os.path.join(out, "probes.json"), "w"), indent=1)
    log(f"[probes] {json.dumps(rep['families'])[:400]} real-source acc {rep['real_source_probe']['accuracy']:.3f} (baseline {rep['real_source_probe']['majority_baseline']:.3f})")
    return rep


def summary(out, extra=None):
    """DAY3_SUMMARY.md from the written JSON files (no images, no identifiers)."""
    L = ["# V3 Day 3: global photo head, CF comparison, G3/G4 (development data, train role)", ""]
    fp = os.path.join(out, "families.json")
    if os.path.exists(fp):
        F = json.load(open(fp)); L += [f"Modern families (>= {10} train-role images): " + ", ".join(f"{f} ({F['families'][f]['train_role_images']})" for f in F["modern"]),
                                       f"Not evaluable (n < 30, criteria minimum_n): {F['not_evaluable_modern_families_n_lt_30'] or 'none'}", ""]
    sp = os.path.join(out, "selection.json")
    if os.path.exists(sp):
        s = json.load(open(sp)); L += [f"Chosen: `{s.get('chosen', {}).get('name')}`; CF mode: {s.get('stage2', {}).get('cf', {}).get('chosen')}", ""]
    L += ["| candidate | M (mean LOGO TPR) | min | FPR OI | FPR OF | FPR CF | V3-F TPR |", "|---|---|---|---|---|---|---|"]
    cd = os.path.join(out, "candidates")
    for f in sorted(os.listdir(cd)) if os.path.isdir(cd) else []:
        r = json.load(open(os.path.join(cd, f))); a = r["main"]["a_fpr_per_source"]
        L.append(f"| {r['candidate']['name']} | {r['M']:.3f} | {r['logo_min']:.3f} | {a['open_images']['rate']:.3f} | {a['openfake_real']['rate']:.3f} | "
                 f"{a['community_forensics']['rate']:.3f} | {r['main']['c_oi_pairs_tpr']['rate']:.3f} |")
    for g in ("G3", "G4"):
        p = os.path.join(out, "gates", f"{g}.json")
        if not os.path.exists(p):
            L += ["", f"{g}: not evaluated"]; continue
        J = json.load(open(p)); L += ["", f"{g}: " + ("PASS" if J["pass"] else "NOT MET")]
        if g == "G3":
            b1, b0 = J["b_amended_A1"], J["b_original_rule"]
            L += [f"G3 (b) amended A1 (primary; families {b1['families']}): mean {b1['mean']}, min {b1['min']} -> {'MET' if b1['met'] else 'NOT MET'}",
                  f"G3 (b) original rule (families {b0['families']}): mean {b0['mean']:.3f}, min {b0['min']:.3f}, not evaluable {b0['not_evaluable_families']} -> "
                  f"{'MET' if b0['met'] else 'NOT MET'}; G3 under the original rule: {'PASS' if J['pass_original_rule'] else 'NOT MET'}",
                  "Smaller families (descriptive): " + ", ".join(f"{f} {v['k']}/{v['n']}" for f, v in b1["descriptive_small_families"].items())]
    if extra:
        L += ["", extra]
    open(os.path.join(out, "DAY3_SUMMARY.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    return "\n".join(L)


_ORIG_METHODS = {m: Experiment.__dict__.get(m) for m in _PROTECTED_METHODS}
_ORIG_FUNCS = {f: globals()[f] for f in _PROTECTED_FUNCS}
_ORIG_TABLE = {m: Table.__dict__.get(m) for m in ("__init__", "feature", "array")}
