"""V3 Day 3 on a CPU runtime: resume the approved candidate sequence from the saved candidate results, without a GPU.

Nothing here changes the method. The trainer (global_head/v3_train.py) stays byte-identical to the package that produced the saved
candidates (package f50169bb); this module only SCHEDULES its own methods:
  * the candidate order and every selection decision are VT.run's stage logic, evaluated with the trainer's own VT.cand / VT.pick /
    VT.cf_decision on the saved candidate JSONs (pending() / plan());
  * one candidate = the trainer's main nested run (Experiment.nested -> Experiment.metrics_main) + one nested LOGO run per modern family
    (Experiment.logo(c, [f])), exactly what Experiment.candidate computes; each of those runs is a UNIT computed in a single-threaded
    worker process and saved on its own (OUT/cpu_units/<candidate>/<unit>.json), so a disconnect loses at most the units in progress;
  * when every unit exists the candidate JSON is written with the same fields as Experiment.candidate (plus a "compute" provenance
    block), so VT.run later finds it and never refits it (its own resume rule: same spec sha256 and same modern family list).
LR on CPU is sklearn LogisticRegression on standardised features (VT.LRClf without CUDA), which the approved spec names for CPU
("V2 TorchLR objective on the GPU, sklearn on CPU"); TorchLR and sklearn minimise the same objective. parity() checks this on one
saved GPU candidate before any new candidate is computed; a difference beyond the stated tolerance stops for an owner decision.

Speed (revision 2, same results bit for bit; tests_v3_day3_cpu.py compares every output with the in-process trainer):
  * feature cache: each feature matrix is computed ONCE per runtime with the trainer's own Table.feature (in row blocks, so no
    multi-GB float32 temporaries), saved as a .npy on local disk and memory-mapped by every worker (one shared copy in the page
    cache instead of one private copy per worker); workers verify it (universe hash, keys, shape, sampled rows recomputed exactly);
  * every candidate of the current stage that the approved plan has already fixed is queued together (no idle workers between
    candidates), slowest units first;
  * projections use pure unit compute time (setup is reported separately) and cover ALL remaining stages, not only the current
    candidate; a one-off timing of single real fits (calibration) feeds the forecast before the first unit finishes;
  * final G3/G4 (degraded outer run + GAN-family LOGO) and the probes also run as saved units in parallel workers; the trainer's own
    VT.final then assembles G3/G4 from those units (run_final), so the last stage is resumable too.

Never: fits a candidate outside the approved plan, changes thresholds / criteria / eligibility, reads the pilot or V2 sealed data
(every folder passes v3guard through VT.Table), or loads a deep-learning backbone (features are read from the staged arrays)."""
from __future__ import annotations

import copy
import hashlib
import json
import multiprocessing as mp
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import global_head.v3_train as VT  # noqa: E402

UNITS = "cpu_units"
MAIN = "__main__"
DEG = "__final_degraded__"
PROBES = "__probes__"
PARITY_TOL = 0.005            # |delta rate| allowed per reported rate in parity(); any larger difference stops for the owner
THREADS_PER_WORKER = 1        # fixed: identical unit results whatever the machine's core count (MLP / torch reductions depend on threads)
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
UNIT_PER_OUTER_FIT = 25.0     # one unit = 5 outer fits + 25 inner fits on 80 % of an outer fit's rows: about 5 + 25 x 0.8 = 25 outer fits
FIT_S_DEFAULT = {"lr": 1.5, "hgb": 5.5, "mlp": 31.0}   # laptop, 1 thread, 17,600 x 3,072 (used only before any calibration)


class ParityStop(RuntimeError):
    """CPU results differ from the saved GPU result beyond PARITY_TOL: the owner decides before any new candidate is computed."""


# ------------------------------------------------------------------------------------------------------------ files
def safe(name):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


def cand_path(out, c):
    return os.path.join(out, "candidates", safe(c["name"]) + ".json")


def _dump(obj, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(obj, open(p + ".part", "w"), indent=1, default=float); os.replace(p + ".part", p)


def spec(spec_path=None):
    S, sha = VT.load_spec(spec_path or VT.SPEC_PATH); S["_sha"] = sha
    return S


def families(out):
    fp = os.path.join(out, "families.json")
    if not os.path.exists(fp):
        raise FileNotFoundError(f"{fp} missing: run VT.run(..., stages=('families',)) first (it validates and writes it before any fit)")
    F = json.load(open(fp)); ok, why = VT.families_valid(F)
    if not ok:
        raise RuntimeError(f"families.json INVALID {why}: stop (documented recovery only)")
    return F


def saved_candidates(out, S, modern):
    """Valid saved candidates by name (VT's own resume rule: same spec sha256 and same modern family list) and the invalid file names."""
    cd = os.path.join(out, "candidates"); good, bad = {}, []
    for f in sorted(os.listdir(cd)) if os.path.isdir(cd) else []:
        if not f.endswith(".json"):
            continue
        r = json.load(open(os.path.join(cd, f)))
        if r.get("spec_sha256") == S["_sha"] and r.get("modern_families") == modern:
            good[r["candidate"]["name"]] = r
        else:
            bad.append(f)
    return good, bad


# ------------------------------------------------------------------------------------------------------------ plan (VT.run stage logic)
def pending(out, S=None, modern=None):
    """(missing candidates of the current stage, step, trace), in the approved order. Every candidate of a stage is fixed by the
    earlier stages only, so all missing candidates of the current stage can be computed together. Every decision is made by
    VT.pick / VT.cf_decision on the saved results, as VT.run makes it. Empty list when every candidate VT.run needs exists."""
    S = S or spec(); modern = modern if modern is not None else families(out)["modern"]
    have, _ = saved_candidates(out, S, modern); G = S["selection"]; tr = {}
    get = lambda c: have.get(c["name"])  # noqa: E731
    miss = lambda cs: [c for c in cs if not get(c)]  # noqa: E731
    grid = [VT.cand(f, "lr", C) for f in G["stage1_features"] for C in G["lr_C"]]
    if miss(grid):
        return miss(grid), "stage 1: feature x LR C grid", tr
    reps = [get(c) for c in grid]
    best_clip, tied = VT.pick([r for r in reps if r["candidate"]["feature"].startswith("clip")]); tr["stage1_best_clip"] = best_clip["candidate"]["name"]
    tr["stage1_best_clip_tied"] = tied
    comb = f"combined:{best_clip['candidate']['feature']}+{G['combine_with']}"
    cs = [VT.cand(comb, "lr", C) for C in G["lr_C"]]
    if miss(cs):
        return miss(cs), "stage 1: best CLIP feature + DINOv2 combined", tr
    reps += [get(c) for c in cs]
    w1, tied1 = VT.pick(reps); tr["W1"] = w1["candidate"]["name"]; tr["W1_tied"] = tied1
    f, C = w1["candidate"]["feature"], w1["candidate"]["C"]
    s2a = [VT.cand(f, "lr", C), VT.cand(f, "mlp"), VT.cand(f, "hgb")]
    if miss(s2a):
        return miss(s2a), "stage 2a: classifier", tr
    w2a, tied2 = VT.pick([get(c) for c in s2a]); c2 = w2a["candidate"]; tr["W2a"] = c2["name"]; tr["W2a_tied"] = tied2
    cs = [VT.cand(f, c2["clf"], c2["C"], cf=m) for m in ("include", "exclude", "cap25")]
    if miss(cs):
        return miss(cs), "stage 2b: Community Forensics mode", tr
    modes = {m: get(c) for m, c in zip(("include", "exclude", "cap25"), cs)}
    cfm, why = VT.cf_decision(modes, S["community_forensics"]["decision"]); tr["cf_mode"] = cfm; tr["cf_comparison"] = why
    sh = VT.cand(f, c2["clf"], c2["C"], cf=cfm, head="shared")
    if not get(sh):
        return [sh], "stage 2c: shared photo+graphic head", tr
    tr["chosen"] = (get(sh) if get(sh)["M"] > modes[cfm]["M"] + G["tie"] else modes[cfm])["candidate"]["name"]
    return [], "all candidates present: VT.run writes selection.json, then final G3/G4 and probes", tr


def plan(out, S=None, modern=None):
    """(next candidate, step, trace) in the approved order; next is None when every candidate VT.run needs exists."""
    miss, step, tr = pending(out, S, modern)
    return (miss[0] if miss else None), step, tr


# ------------------------------------------------------------------------------------------------------------ experiment
def build(folders, out, approval_base=None, eligibility="approved", log=print, v2_bundle=None, cls=None):
    """The trainer's Table + Experiment, built exactly as VT.run builds them (same approvals, code-integrity check, E1 eligibility), and
    checked against the families.json fixed before the first fit. The preflight itself runs once in VT.run(stages=('families',)).
    cls: a subclass of VT.Experiment (run_final's replay of saved final units); default VT.Experiment."""
    S = spec(); ab = approval_base or os.path.dirname(out)
    VT.criteria_check(); VT.require_spec_approval(ab, S["_sha"]); VT.code_integrity()
    from global_head import v3_preflight as PF
    E1 = PF.eligibility_amendment(approval_base=ab) if eligibility == "approved" else eligibility
    T = VT.Table(folders, log, amendment=E1)
    v2 = None
    if v2_bundle:
        from eval.v2_comparator import V2Photo
        v2 = V2Photo(v2_bundle)
    E = (cls or VT.Experiment)(T, S, out, log, v2)
    _, modern, gan = E.families(); F = families(out)
    if modern != F["modern"] or gan != F["gan"]:
        raise RuntimeError("family lists differ from families.json (eligibility is fixed before fitting): stop")
    if (F.get("eligibility_amendment_E1") or {}).get("sha256") != (E1 or {}).get("_sha256"):
        raise RuntimeError("E1 state differs from families.json: stop")
    return E


def feature_keys(S, feature):
    """The stored arrays of a feature, exactly as Experiment.X resolves them."""
    return S["features"][feature] if not feature.startswith("combined:") else \
        sum((S["features"][f] for f in feature.split(":", 1)[1].split("+")), [])


# ------------------------------------------------------------------------------------------------------------ feature cache
def _u_sha(E):
    return hashlib.sha256(np.ascontiguousarray(E.U, dtype=np.int64).tobytes()).hexdigest()


def _cache_files(xcache, feature):
    b = os.path.join(xcache, safe(feature)); return b + ".npy", b + ".json"


def _sources(E, keys):
    return {f"{os.path.basename(os.path.normpath(f))}/{k}.npy": [os.path.getsize(os.path.join(f, k + ".npy")),
                                                                 os.stat(os.path.join(f, k + ".npy")).st_mtime_ns]
            for f in E.T.folders for k in keys}


def _cache_want(E, feature):
    keys = feature_keys(E.S, feature)
    return {"feature": feature, "keys": keys, "u_sha256": _W.get("u_sha") or _u_sha(E), "n": int(len(E.U)), "sources": _sources(E, keys),
            "spec_sha256": E.S["_sha"], "v3_train_sha256": VT.file_sha(VT.__file__)}


def cache_features(E, features, xcache, log=print, chunk=4096, verify_rows=1024):
    """Each feature matrix of E's universe computed ONCE with the trainer's own Table.feature, in blocks of `chunk` universe rows
    (Table.feature is row-wise: block results are the full matrix's rows, bit for bit; verified on `verify_rows` rows), written to
    xcache/<feature>.npy (float32) with its provenance. Reused while the universe, the source arrays and the trainer are unchanged."""
    os.makedirs(xcache, exist_ok=True); info = {}
    for f in features:
        npy, meta = _cache_files(xcache, f); want = _cache_want(E, f)
        if os.path.exists(npy) and os.path.exists(meta):
            m = json.load(open(meta))
            if {k: m.get(k) for k in want} == want:
                info[f] = m; continue
        t = time.time(); keys, U, n = want["keys"], E.U, len(E.U)
        first = E.T.feature(keys, U[:chunk]); d = int(first.shape[1])
        mm = np.lib.format.open_memmap(npy + ".part", mode="w+", dtype=np.float32, shape=(n, d))
        mm[:len(first)] = first
        for a in range(chunk, n, chunk):
            mm[a:a + chunk] = E.T.feature(keys, U[a:a + chunk])
        mm.flush(); del mm
        if os.path.exists(npy):
            os.remove(npy)
        os.replace(npy + ".part", npy)
        X = np.load(npy, mmap_mode="r"); idx = np.unique(np.random.default_rng(0).integers(0, n, min(n, verify_rows)))
        if not np.array_equal(np.asarray(X[idx]), E.T.feature(keys, U[idx])):
            raise RuntimeError(f"feature cache {f}: block computation differs from Table.feature: stop (send the log)")
        m = want | {"shape": [n, d], "dtype": "float32", "built_seconds": round(time.time() - t, 1), "verified_rows": int(len(idx)),
                    "file_sha256": VT.file_sha(npy), "written": time.strftime("%Y-%m-%dT%H:%M:%S")}
        json.dump(m, open(meta, "w"), indent=1); info[f] = m
        log(f"[cache] {f} {n} x {d} float32 ({n * d * 4 / 2 ** 30:.2f} GB) built in {time.time() - t:.0f} s, {len(idx)} rows verified")
    return info


def attach(E, feature, xcache, sample=64):
    """Put the memory-mapped cached matrix into the trainer's feature cache (E._X) after checking it belongs to THIS universe and
    sources, and that `sample` rows equal Table.feature exactly. Returns False when no cache exists (E.X then computes it)."""
    if not xcache or feature in E._X:
        return feature in E._X
    npy, meta = _cache_files(xcache, feature)
    if not (os.path.exists(npy) and os.path.exists(meta)):
        return False
    m = json.load(open(meta)); want = _cache_want(E, feature)
    if {k: m.get(k) for k in want} != want:
        raise RuntimeError(f"feature cache {feature} was built for another universe / source arrays / trainer: delete {xcache} and rerun")
    X = np.load(npy, mmap_mode="r")
    if list(X.shape) != m["shape"] or X.dtype != np.float32:
        raise RuntimeError(f"feature cache {feature}: shape / dtype differ from its record")
    idx = np.unique(np.random.default_rng(os.getpid()).integers(0, len(E.U), min(len(E.U), sample)))
    if not np.array_equal(np.asarray(X[idx]), E.T.feature(m["keys"], E.U[idx])):
        raise RuntimeError(f"feature cache {feature}: sampled rows differ from Table.feature: stop (delete {xcache}, send the log)")
    E._X[feature] = X
    return True


# ------------------------------------------------------------------------------------------------------------ workers
_W = {}


def _limit_threads(n):
    try:
        from threadpoolctl import threadpool_limits
        _W["tp"] = threadpool_limits(n)                 # kept referenced: the limit stays for the worker's lifetime
    except ImportError:
        pass
    try:
        import torch
        torch.set_num_threads(n)
    except ImportError:
        pass


def _rss_gb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2 ** 30
    except ImportError:
        return None


def _init(folders, out, approval_base, threads, spec_path, eligibility, xcache=None, keep_rows=False):
    _limit_threads(threads)
    if spec_path:
        VT.SPEC_PATH = spec_path                       # tests only (a reduced synthetic spec); production uses the packaged spec
    t = time.time(); E = build(folders, out, approval_base, eligibility, log=lambda *a: None)
    if not keep_rows:
        E.T.rows = None                                # raw index dicts: used only by VT.final (parent), never by a unit (memory)
    _W.update(E=E, xcache=xcache, u_sha=_u_sha(E), setup_s=round(time.time() - t, 1), table_rss_gb=_rss_gb())


def _prep(E, feature):
    for k in [k for k in E._X if k != feature and not isinstance(E._X[k], np.memmap)]:
        del E._X[k]                                    # private matrices: one per worker; memory-mapped caches cost no private memory
    attach(E, feature, _W.get("xcache"))


def _unit(job):
    c, unit = job; E = _W["E"]; _prep(E, c["feature"])
    t = time.time()
    res = E.metrics_main(E.nested(c)) if unit == MAIN else E.logo(c, [unit])[unit]
    return c, unit, json.loads(json.dumps(res, default=float)), round(time.time() - t, 1)


def _final_unit(job):
    kind, c, f = job; E = _W["E"]; t = time.time()
    if kind == "deg":
        _prep(E, c["feature"]); r = E.nested(c, degraded=True); res = r
    elif kind == "gan":
        _prep(E, c["feature"]); res = json.loads(json.dumps(E.logo(c, [f])[f], default=float))
    else:                                              # probes: the trainer's own function, written by it to OUT/probes.json
        attach(E, "clip_l14_multi", _W.get("xcache")); res = VT.probes(E, E.out, lambda *a: None)
    return kind, f, res, round(time.time() - t, 1)


def _prepare_job(job):
    """In a one-off worker: cache the features, measure memory, dimensions and fitting rows, and time single real fits."""
    features, dims_for, nfit_for, calib, xcache = job; E = _W["E"]; _W["xcache"] = xcache
    rec = {"setup_s": _W["setup_s"], "table_rss_gb": _W["table_rss_gb"]}
    rec["cache"] = cache_features(E, features, xcache, log=lambda *a: None) if xcache else {}
    rec["cache_build_s"] = {f: m.get("built_seconds", 0.0) for f, m in rec["cache"].items()}
    rec["dims"] = {f: int(E.T.feature(feature_keys(E.S, f), E.U[:1]).shape[1]) for f in dims_for}
    rec["n_universe"] = int(len(E.U))
    rec["n_fit"] = {_nkey(c): int((E.fit_base(c) & (E.u["ofold"] != 0)).sum()) for c in nfit_for}
    rec["calibration"] = {}
    for c in calib:                                     # timing only: one outer-fold fit on the real rows, result discarded
        _prep(E, c["feature"]); X = E.X(c["feature"]); m = E.fit_base(c) & (E.u["ofold"] != 0); t = time.time()
        VT.make_clf(c).fit(X[m], E.u["y"][m])
        rec["calibration"][c["name"]] = {"candidate": c, "outer_fit_s": round(time.time() - t, 2), "n_fit": int(m.sum()), "d": int(X.shape[1])}
    rec["rss_after_gb"] = _rss_gb()
    return rec


def _avail_gb():
    try:
        import psutil
        return psutil.virtual_memory().available / 2 ** 30
    except ImportError:
        try:
            for l in open("/proc/meminfo"):
                if l.startswith("MemAvailable"):
                    return int(l.split()[1]) / 2 ** 20
        except OSError:
            pass
    return None


def physical_cpus():
    try:
        import psutil
        return psutil.cpu_count(logical=False) or os.cpu_count() or 1
    except ImportError:
        return os.cpu_count() or 1


def auto_workers(n_units, per_worker_gb=3.5, reserve_gb=2.0):
    """Worker processes = CPUs, limited by the units and by available RAM; ONE thread each (THREADS_PER_WORKER): MLP fits (torch) are
    reproducible only at a fixed thread count (floating-point reduction order), so every unit runs single-threaded on any machine."""
    cpus = os.cpu_count() or 1; av = _avail_gb()
    by_ram = int((av - reserve_gb) // per_worker_gb) if av else cpus
    return max(1, min(cpus, n_units, by_ram)), THREADS_PER_WORKER


class _Pool:
    """Spawned worker processes (no fork of a process holding BLAS / torch threads); each builds the experiment once."""

    def __init__(self, folders, out, approval_base, workers, threads, spec_path, eligibility, log, xcache=None, keep_rows=False):
        old = {k: os.environ.get(k) for k in THREAD_VARS}
        for k in THREAD_VARS:
            os.environ[k] = str(threads)                # read by numpy / torch at import in the spawned child
        try:
            self.p = mp.get_context("spawn").Pool(workers, initializer=_init,
                                                  initargs=(folders, out, approval_base, threads, spec_path, eligibility, xcache, keep_rows))
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        self.workers, self.threads = workers, threads
        log(f"[cpu] pool: {workers} worker process(es) x {threads} thread(s) (each builds the table once; about 1-3 min)")

    def close(self, ok=True):
        if ok:
            self.p.close(); self.p.join()
        else:                                           # interrupt / error: stop the workers now (queued units are not computed)
            self.p.terminate(); self.p.join()


# ------------------------------------------------------------------------------------------------------------ unit files
def _unit_file(out, c, unit):
    return os.path.join(out, UNITS, safe(c["name"]), safe(unit) + ".json")


def _units_done(out, c, S, modern, units):
    done = {}
    for u in units:
        p = _unit_file(out, c, u)
        if os.path.exists(p):
            r = json.load(open(p))
            if r.get("spec_sha256") == S["_sha"] and r.get("candidate") == c and r.get("modern_families") == modern:
                done[u] = r
    return done


def _assemble(c, S, modern, done, info):
    lg = {f: done[f]["result"] for f in modern}; tprs = [v["rate"] for v in lg.values()]
    rep = {"candidate": c, "spec_sha256": S["_sha"], "modern_families": modern, "main": done[MAIN]["result"], "logo": lg,
           "M": float(np.mean(tprs)) if tprs else None, "logo_min": float(np.min(tprs)) if tprs else None,
           "cost": [VT.Experiment._cost_feature(c["feature"]), VT.CLF_RANK[c["clf"]]],
           "seconds": round(sum(done[u]["seconds"] for u in [MAIN] + list(modern)), 1)}
    rep["compute"] = info | {"seconds_note": "sum of unit compute seconds (worker processes in parallel); VT's own 'seconds' is wall time"}
    return rep


def _code_sha():
    return {"v3_train_sha256": VT.file_sha(VT.__file__), "v3_cpu_resume_sha256": VT.file_sha(os.path.abspath(__file__))}


def _cpu_id():
    model = ""
    try:
        model = next((l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), "")
    except OSError:
        import platform
        model = platform.processor()
    return f"{model} | {os.cpu_count()} logical / {physical_cpus()} physical"


# ------------------------------------------------------------------------------------------------------------ forecast
def _measured(out):
    """Unit compute seconds saved so far, per candidate name (CPU units only)."""
    ms, root = {}, os.path.join(out, UNITS)
    for d in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        for f in sorted(os.listdir(os.path.join(root, d))):
            if f.endswith(".json") and not f.startswith("__final") and not f.startswith(PROBES):
                try:
                    r = json.load(open(os.path.join(root, d, f)))
                    ms.setdefault(r["candidate"]["name"], {"c": r["candidate"], "s": []})["s"].append(float(r["seconds"]))
                except (ValueError, KeyError, OSError):
                    pass
    return ms


def _calib_file(out):
    return os.path.join(out, "cpu_calibration.json")


def _calibration(out):
    p = _calib_file(out)
    return json.load(open(p)).get(_cpu_id(), {}) if os.path.exists(p) else {}


def _nkey(c):
    """Fitting rows depend on the feature's universe, the CF mode and the head only (not on the classifier)."""
    return f"{c['feature']}|cf-{c['cf']}|{c['head']}"


class Cost:
    """Unit compute seconds for any candidate (also not yet planned): measured units of that candidate (median) > calibration (one
    real outer fit x UNIT_PER_OUTER_FIT x the contention factor measured on this runtime) > the same classifier measured / calibrated
    on another candidate, scaled by dimensions and fitting rows > laptop defaults. Labelled estimates, never used for any decision."""

    def __init__(self, out, dims=None, n_fit=None, workers=1):
        self.ms = _measured(out); self.cal = _calibration(out); self.dims = dims or {}; self.n_fit = n_fit or {}
        ratios = [np.median(v["s"]) / (self.cal[k]["outer_fit_s"] * UNIT_PER_OUTER_FIT) for k, v in self.ms.items()
                  if k in self.cal and self.cal[k]["outer_fit_s"] > 0]
        ht = workers > physical_cpus()
        self.factor = float(np.median(ratios)) if ratios else (1.6 if ht else 1.0)
        self.factor_source = "measured units / calibration" if ratios else ("default 1.6 (more workers than physical cores)" if ht else "default 1.0")

    def add(self, c, sec):
        self.ms.setdefault(c["name"], {"c": c, "s": []})["s"].append(float(sec))

    def _d(self, c):
        return self.dims.get(c["feature"]) or next((v["d"] for v in self.cal.values() if v["candidate"]["feature"] == c["feature"]), None) or 3072

    def _scale(self, c, ref, ref_d, ref_n):
        n = self.n_fit.get(_nkey(c)); rn = self.n_fit.get(_nkey(ref)) or ref_n
        return self._d(c) / max(1, ref_d or self._d(ref)) * ((n / rn) if (n and rn) else 1.0)

    @staticmethod
    def _closest(c, refs):
        if c["clf"] == "lr":
            return min(refs, key=lambda r: (r["feature"] != c["feature"], abs(np.log10(r["C"] / c["C"]))))
        return min(refs, key=lambda r: r["feature"] != c["feature"])

    def unit_s(self, c):
        if self.ms.get(c["name"]):
            return float(np.median(self.ms[c["name"]]["s"])), "measured"
        if c["name"] in self.cal:
            return self.cal[c["name"]]["outer_fit_s"] * UNIT_PER_OUTER_FIT * self.factor, "calibrated"
        m = [v["c"] for v in self.ms.values() if v["c"]["clf"] == c["clf"]]
        if m:
            r = self._closest(c, m)
            return float(np.median(self.ms[r["name"]]["s"])) * self._scale(c, r, None, None), "scaled from measured units"
        k = [v["candidate"] for v in self.cal.values() if v["candidate"]["clf"] == c["clf"]]
        if k:
            r = self._closest(c, k); v = self.cal[r["name"]]
            return v["outer_fit_s"] * UNIT_PER_OUTER_FIT * self.factor * self._scale(c, r, v["d"], v["n_fit"]), "scaled from calibration"
        return FIT_S_DEFAULT[c["clf"]] * UNIT_PER_OUTER_FIT * self.factor * self._d(c) / 3072, "laptop default"


def forecast(out, S, modern, gan, workers, cost, units_done=None):
    """Remaining wall time of the whole Day-3 run on this runtime, per possible outcome of the selections not yet made (W1 feature,
    stage-2a classifier). Hours; assumes `workers` parallel single-thread workers and the unit costs of `cost`."""
    have, _ = saved_candidates(out, S, modern); G = S["selection"]; n_u = 1 + len(modern)
    units_done = units_done if units_done is not None else {}

    def left(cs):
        s = 0.0
        for c in cs:
            if c["name"] in have:
                continue
            k = len(units_done.get(c["name"], ())) if units_done else len(_units_done(out, c, S, modern, [MAIN] + list(modern)))
            s += cost.unit_s(c)[0] * (n_u - k)
        return s

    def wall(unit_seconds):
        return unit_seconds / max(1, workers) / 3600

    miss, step, tr = pending(out, S, modern)
    grid = [VT.cand(f, "lr", C) for f in G["stage1_features"] for C in G["lr_C"]]
    now = left(grid)
    if "stage1_best_clip" in tr:
        bc = have[tr["stage1_best_clip"]]["candidate"]; comb = f"combined:{bc['feature']}+{G['combine_with']}"
        combs = [VT.cand(comb, "lr", C) for C in G["lr_C"]]; now += left(combs)
        if "W1" in tr:
            w1s = [have[tr["W1"]]["candidate"]]
        else:
            reps = [have[c["name"]] for c in grid if c["name"] in have]
            w1s = [VT.pick(reps)[0]["candidate"], VT.cand(comb, "lr", VT.pick(reps)[0]["candidate"]["C"])]
    else:
        return {"step": step, "note": "stage-1 grid incomplete: no forecast", "current_stage_h": wall(now)}
    fin_extra = 600.0                                    # selection pass (VT.run preflight) + probes + V2 comparison, about 10 min
    scen = {}
    for w1 in w1s:
        f, C = w1["feature"], w1["C"]; s2a = [VT.cand(f, "lr", C), VT.cand(f, "mlp"), VT.cand(f, "hgb")]
        a = left(s2a)
        clfs = [have[tr["W2a"]]["candidate"]] if "W2a" in tr else s2a
        for c2 in clfs:
            b = left([VT.cand(f, c2["clf"], c2["C"], cf=m) for m in ("exclude", "cap25")])        # include = the stage-2a candidate
            modes = ([tr["cf_mode"]] if "cf_mode" in tr else ["exclude", "cap25", "include"])
            sh = max(left([VT.cand(f, c2["clf"], c2["C"], cf=m, head="shared")]) for m in modes)
            ch = VT.cand(f, c2["clf"], c2["C"])
            fin = cost.unit_s(ch)[0] * (1 + len(gan)) + fin_extra * max(1, workers)
            scen[f"W1 {f} | stage-2a winner {c2['clf']}"] = round(wall(now + a + b + sh + fin), 2)
    return {"step": step, "workers": workers, "current_stage_h": round(wall(now), 2), "scenarios_h": scen,
            "range_h": [min(scen.values()), max(scen.values())] if scen else None, "contention_factor": round(cost.factor, 2),
            "factor_source": cost.factor_source, "note": "wall hours from now; units already saved are excluded; estimates, not decisions"}


def estimate(out, workers=None, spec_path=None):
    """JSON-only forecast from the saved files (unit seconds, calibration); no data needed."""
    S = spec(spec_path); F = families(out); w = workers or os.cpu_count() or 1
    ex = {}
    p = os.path.join(out, "cpu_progress.json")
    if os.path.exists(p):
        ex = json.load(open(p)).get("prepare", {})
    return forecast(out, S, F["modern"], F.get("gan") or [], w, Cost(out, ex.get("dims"), ex.get("n_fit"), w))


def status(out, spec_path=None):
    """JSON-only overview of the saved candidates and the next step (laptop or Colab; no data needed)."""
    S = spec(spec_path); F = families(out); modern = F["modern"]; have, bad = saved_candidates(out, S, modern)
    miss, step, tr = pending(out, S, modern)
    rows = []
    for name, r in sorted(have.items(), key=lambda kv: -(kv[1]["M"] or 0)):
        a = r["main"]["a_fpr_per_source"]
        rows.append({"candidate": name, "M_mean_logo_tpr": r["M"], "logo_min": r["logo_min"],
                     "worst_family": min(r["logo"], key=lambda k: r["logo"][k]["rate"]) if r["logo"] else None,
                     "fpr": {s: a[s]["rate"] for s in VT.NEG_SOURCES}, "v3F_pairs_tpr": r["main"]["c_oi_pairs_tpr"]["rate"],
                     "tpr_all_full": r["main"]["tpr_all_full"]["rate"], "seconds": r.get("seconds"),
                     "device": (r.get("compute") or {}).get("device", "as saved by VT (GPU run)")})
    units = {c["name"]: len(_units_done(out, c, S, modern, [MAIN] + list(modern))) for c in miss}
    return {"spec_sha256": S["_sha"], "modern": modern, "gan": F.get("gan"), "A1_primary": F.get("amendment_A1", {}).get("primary_g3b_families"),
            "valid_candidates": len(have), "invalid_candidate_files": bad, "next": miss[0] if miss else None, "pending": miss,
            "pending_units_saved": units, "units_per_candidate": 1 + len(modern), "next_step": step, "trace": tr, "table": rows}


# ------------------------------------------------------------------------------------------------------------ run
def _prepare(folders, out, approval_base, spec_path, eligibility, log, xcache, features, dims_for, nfit_for, calib):
    pool = _Pool(folders, out, approval_base, 1, THREADS_PER_WORKER, spec_path, eligibility, log, xcache=None)
    ok = False
    try:
        rec = pool.p.apply(_prepare_job, ((features, dims_for, nfit_for, calib, xcache),)); ok = True
    finally:
        pool.close(ok)
    if rec["calibration"]:
        p = _calib_file(out); allc = json.load(open(p)) if os.path.exists(p) else {}
        allc.setdefault(_cpu_id(), {}).update(rec["calibration"]); _dump(allc, p)
    return rec


def _plausible(out, S, modern, batch, step, tr):
    """Features and candidates the forecast needs dimensions / fitting rows / calibration for (current stage + the next ones)."""
    G = S["selection"]; feats = {c["feature"] for c in batch}
    if "stage1_best_clip" in tr:
        have, _ = saved_candidates(out, S, modern); bc = have[tr["stage1_best_clip"]]["candidate"]
        feats |= {bc["feature"], f"combined:{bc['feature']}+{G['combine_with']}"}
    if "W1" in tr:
        have, _ = saved_candidates(out, S, modern); feats = {c["feature"] for c in batch} | {have[tr["W1"]]["candidate"]["feature"]}
    nfit = []
    for f in sorted(feats):
        nfit += [VT.cand(f, "lr", G["lr_C"][0], cf=m) for m in ("include", "exclude", "cap25")]
        nfit += [VT.cand(f, "lr", G["lr_C"][0], cf=m, head="shared") for m in ("include", "exclude", "cap25")]
    return sorted(feats), nfit


def run_remaining(folders, out, approval_base=None, workers=None, threads=None, per_worker_gb=None, spec_path=None, eligibility="approved",
                  log=print, max_candidates=None, xcache=None, calibrate=True):
    """Compute, in the approved order, every candidate VT.run still needs (stage 1 combined, stage 2a/b/c). Resumable per unit; all
    candidates of the current stage are queued together, slowest units first. xcache: local folder for the memory-mapped feature cache
    (e.g. /content/xcache); None = each worker computes its own matrix (revision-1 behaviour). Returns the candidate names computed."""
    S = spec(spec_path); F = families(out); modern = F["modern"]; gan = F.get("gan") or []; units = [MAIN] + list(modern); made = []
    prog_p = os.path.join(out, "cpu_progress.json"); prog = json.load(open(prog_p)) if os.path.exists(prog_p) else {}
    while True:
        batch, step, tr = pending(out, S, modern)
        if not batch:
            log(f"[cpu] {step}"); return made
        if max_candidates is not None:
            if len(made) >= max_candidates:
                log(f"[cpu] stopped after {len(made)} candidate(s) (max_candidates); next: {batch[0]['name']}"); return made
            batch = batch[:max_candidates - len(made)]
        done = {c["name"]: _units_done(out, c, S, modern, units) for c in batch}
        jobs = [(c, u) for c in batch for u in units if u not in done[c["name"]]]
        log(f"[cpu] {step}: {len(batch)} candidate(s), {len(batch) * len(units) - len(jobs)}/{len(batch) * len(units)} units already saved")
        pool, ok = None, False
        try:
            if jobs:
                feats, nfit = _plausible(out, S, modern, batch, step, tr)
                calc = _calibration(out); cal = []
                if calibrate:
                    seen = {(v["candidate"]["feature"], v["candidate"]["clf"], v["candidate"]["C"]) for v in calc.values()}
                    for c in batch + ([VT.cand(batch[0]["feature"], "mlp"), VT.cand(batch[0]["feature"], "hgb")] if step.startswith("stage 1") else []):
                        if (c["feature"], c["clf"], c["C"]) not in seen:
                            cal.append(c); seen.add((c["feature"], c["clf"], c["C"]))
                t0 = time.time()
                pre = _prepare(folders, out, approval_base, spec_path, eligibility, log, xcache, sorted({c["feature"] for c in batch}),
                               feats, nfit, cal)
                prog["prepare"] = {k: pre[k] for k in ("dims", "n_fit", "n_universe", "table_rss_gb", "setup_s", "cache_build_s")}
                log(f"[cpu] prepare {time.time() - t0:.0f} s (table {pre['setup_s']:.0f} s, cache {sum(pre['cache_build_s'].values()):.0f} s, "
                    f"{len(pre['calibration'])} timing fit(s)): " + ", ".join(f"{k.split('|', 1)[1]} {v['outer_fit_s']:.1f} s/fit" for k, v in pre["calibration"].items()))
                d = max(pre["dims"].get(c["feature"], 3072) for c in batch); n_fit = max(pre["n_fit"].values()) if pre["n_fit"] else 30000
                pw = per_worker_gb or round((pre["table_rss_gb"] or 1.5) + n_fit * d * 24 / 2 ** 30 + 0.5, 1)
                cache_gb = sum(pre["dims"].get(f, 0) * pre["n_universe"] * 4 / 2 ** 30 for f in {c["feature"] for c in batch}) if xcache else 0
                w, th = auto_workers(len(jobs), pw, reserve_gb=1.5 + cache_gb)
                w = workers or w; th = threads or th
                cost = Cost(out, pre["dims"], pre["n_fit"], w)
                jobs.sort(key=lambda j: (-cost.unit_s(j[0])[0], j[1] != MAIN))
                fc = forecast(out, S, modern, gan, w, cost)
                prog.update(forecast_at_start=fc, per_worker_gb=pw, workers=w, cpu=_cpu_id()); _dump(prog, prog_p)
                log(f"[cpu] {w} worker(s) x {th} thread(s), about {pw:.1f} GB each (+ {cache_gb:.1f} GB shared cache); "
                    f"this stage about {fc.get('current_stage_h', 0) * 60:.0f} min; ALL remaining Day 3: {_fmt_range(fc)}")
                pool = _Pool(folders, out, approval_base, w, th, spec_path, eligibility, log, xcache=xcache)
                t0 = time.time(); k = 0; useconds = 0.0
                for c, u, res, sec in pool.p.imap_unordered(_unit, jobs, chunksize=1):
                    rec = {"candidate": c, "spec_sha256": S["_sha"], "modern_families": modern, "unit": u, "result": res, "seconds": sec,
                           "device": "cpu", "code": _code_sha(), "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
                    _dump(rec, _unit_file(out, c, u)); done[c["name"]][u] = rec; k += 1; useconds += sec
                    cost.add(c, sec)
                    left_s = sum(cost.unit_s(j[0])[0] for j in jobs if j[1] not in done[j[0]["name"]])
                    el = time.time() - t0
                    log(f"[cpu]   unit {u} ({c['name']}): {sec:.0f} s | stage {k}/{len(jobs)} | {el / 60:.1f} min | stage left about "
                        f"{left_s / w / 60:.0f} min")
                    if len(done[c["name"]]) == len(units):
                        made.append(_write_candidate(out, c, S, modern, done[c["name"]], step, pool, log))
                        fc = forecast(out, S, modern, gan, w, cost, {n: v for n, v in done.items()})
                        prog.update(forecast_now=fc, at=time.strftime("%Y-%m-%dT%H:%M:%S")); _dump(prog, prog_p)
                        log(f"[cpu] ALL remaining Day 3 from now: {_fmt_range(fc)} (unit time {useconds / max(1e-9, el) :.2f} unit-s per wall-s)")
            for c in batch:                                # candidates whose units were all saved before (e.g. interrupted at the write)
                if not os.path.exists(cand_path(out, c)) and len(done[c["name"]]) == len(units):
                    made.append(_write_candidate(out, c, S, modern, done[c["name"]], step, pool, log))
            ok = True
        finally:
            if pool is not None:
                pool.close(ok)


def _fmt_range(fc):
    if not fc.get("scenarios_h"):
        return f"{fc.get('current_stage_h', 0):.1f} h (current stage only)"
    lo, hi = fc["range_h"]
    return f"{lo:.1f}-{hi:.1f} h depending on the stage-2a winner (" + "; ".join(f"{k.split('| ')[1]}: {v:.1f} h" for k, v in fc["scenarios_h"].items()) + ")"


def _write_candidate(out, c, S, modern, done, step, pool, log):
    units = [MAIN] + list(modern)
    info = {"device": "cpu", "lr_solver": "sklearn LogisticRegression lbfgs on standardised features (VT.LRClf without CUDA)" if c["clf"] == "lr" else None,
            "workers": pool.workers if pool else 0, "threads_per_worker": pool.threads if pool else 0, "code": _code_sha(),
            "units": {u: done[u]["seconds"] for u in units}, "written": time.strftime("%Y-%m-%dT%H:%M:%S"), "step": step}
    rep = _assemble(c, S, modern, done, info); _dump(rep, cand_path(out, c))
    log(f"[cand] {c['name']}: M {rep['M']:.4f} min {rep['logo_min']:.3f}; FPR " +
        ", ".join(f"{s} {v['rate']:.3f}" for s, v in rep["main"]["a_fpr_per_source"].items()) +
        f"; V3-F TPR {rep['main']['c_oi_pairs_tpr']['rate']:.3f} ({rep['seconds']:.0f} unit-s)")
    return c["name"]


# ------------------------------------------------------------------------------------------------------------ final (G3 / G4, probes)
def _rkey(c, fam, kind):
    return json.dumps(c, sort_keys=True) + "|" + str(fam) + "|" + kind


class _Replay(VT.Experiment):
    """VT.Experiment whose nested / logo return the saved final units (computed by the same methods in single-threaded workers)
    when they exist, and compute as usual otherwise. Used only to call the trainer's own VT.final on those units."""
    _replay = None

    def nested(self, c, fam=None, degraded=False):
        r = (self._replay or {}).get(_rkey(c, fam, "degraded" if degraded else "clean"))
        return copy.deepcopy(r) if r is not None else super().nested(c, fam, degraded)

    def logo(self, c, fams):
        R = self._replay or {}; ks = [_rkey(c, f, "logo") for f in fams]
        if all(k in R for k in ks):
            return {f: copy.deepcopy(R[k]) for f, k in zip(fams, ks)}
        return super().logo(c, fams)


def _final_files(out, c):
    d = os.path.join(out, UNITS, safe(c["name"]))
    return {"deg_json": os.path.join(d, DEG + ".json"), "deg_npz": os.path.join(d, DEG + ".npz"), "probes": os.path.join(d, PROBES + ".json"),
            "gan": lambda f: os.path.join(d, "__final_gan__" + safe(f) + ".json")}


def run_final(folders, out, approval_base=None, v2_bundle=None, workers=None, spec_path=None, eligibility="approved", log=print,
              xcache=None, preflight_expected="spec"):
    """selection.json by VT.run (no candidate fitted: every one exists), then the chosen candidate's degraded outer run, its GAN-family
    LOGO runs and the probes as saved units in parallel single-threaded workers, then the trainer's own VT.final on those units
    (G3 (a)-(e), G4, chosen_outer_scores.npz). Same outputs as VT.run's final + probes stages; resumable."""
    S = spec(spec_path); F = families(out); modern = F["modern"]; gan = F.get("gan") or []
    miss, step, _ = pending(out, S, modern)
    if miss:
        raise RuntimeError(f"{len(miss)} candidate(s) missing ({step}): run run_remaining first; VT.run would otherwise fit them in-process")
    n0 = len(os.listdir(os.path.join(out, "candidates")))
    VT.run(folders, out, stages=("families", "stage1", "stage2"), approval_base=approval_base, log=log, preflight_expected=preflight_expected,
           eligibility=eligibility)
    if len(os.listdir(os.path.join(out, "candidates"))) != n0:
        raise RuntimeError("a candidate was added by the selection pass: the plan was incomplete (send the log)")
    sel = json.load(open(os.path.join(out, "selection.json"))); c = sel["chosen"]; P = _final_files(out, c)
    meta = {"candidate": c, "spec_sha256": S["_sha"], "modern_families": modern, "gan_families": gan}
    ok_meta = lambda p: os.path.exists(p) and {k: json.load(open(p)).get(k) for k in meta} == meta  # noqa: E731
    jobs = ([] if ok_meta(P["deg_json"]) and os.path.exists(P["deg_npz"]) else [("deg", c, None)])
    jobs += [("gan", c, f) for f in gan if not ok_meta(P["gan"](f))]
    jobs += [] if ok_meta(P["probes"]) and os.path.exists(os.path.join(out, "probes.json")) else [("probes", c, None)]
    log(f"[final] chosen {c['name']}; {len(jobs)} final unit(s) to compute (degraded outer run, {len(gan)} GAN LOGO, probes)")
    if jobs:
        feats = sorted({c["feature"], "clip_l14_multi"})
        pre = _prepare(folders, out, approval_base, spec_path, eligibility, log, xcache, feats, feats, [], [])
        d = pre["dims"][c["feature"]]; n_fit = max(1, int(pre["n_universe"] * 0.3))
        w, th = auto_workers(len(jobs), round((pre["table_rss_gb"] or 1.5) + n_fit * d * 24 / 2 ** 30 + 0.5, 1), reserve_gb=2.0)
        pool, ok = _Pool(folders, out, approval_base, workers or w, THREADS_PER_WORKER, spec_path, eligibility, log, xcache=xcache), False
        try:
            t0 = time.time()
            for kind, f, res, sec in pool.p.imap_unordered(_final_unit, jobs, chunksize=1):
                rec = meta | {"kind": kind, "family": f, "seconds": sec, "device": "cpu", "code": _code_sha(), "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
                if kind == "deg":
                    os.makedirs(os.path.dirname(P["deg_npz"]), exist_ok=True)
                    with open(P["deg_npz"] + ".part", "wb") as fh:
                        np.savez(fh, rows=res["rows"], scores=res["scores"], fold=res["fold"], flag=res["flag"])
                    os.replace(P["deg_npz"] + ".part", P["deg_npz"])
                    _dump(rec | {"t": res["t"], "per_source": res["per_source"]}, P["deg_json"])
                elif kind == "gan":
                    _dump(rec | {"result": res}, P["gan"](f))
                else:
                    _dump(rec, P["probes"])
                log(f"[final]   unit {kind}{(' ' + f) if f else ''}: {sec:.0f} s ({(time.time() - t0) / 60:.1f} min)")
            ok = True
        finally:
            pool.close(ok)
    # the trainer's own G3 / G4 assembly on the saved units, single-threaded like the units
    from threadpoolctl import threadpool_limits
    with threadpool_limits(THREADS_PER_WORKER):
        E = build(folders, out, approval_base, eligibility, log, v2_bundle, cls=_Replay)
        dj = json.load(open(P["deg_json"])); z = np.load(P["deg_npz"])
        R = {_rkey(c, None, "degraded"): {"t": dj["t"], "per_source": dj["per_source"], "rows": z["rows"], "scores": z["scores"],
                                           "fold": z["fold"], "flag": z["flag"]}}
        R.update({_rkey(c, f, "logo"): json.load(open(P["gan"](f)))["result"] for f in gan})
        E._replay = R
        if E.v2 is not None and xcache:
            attach(E, "clip_l14_multi", xcache)
        g3, g4 = VT.final(E, c, modern, gan, out, log)
    return json.load(open(os.path.join(out, "selection.json"))) | {"_G3_pass": g3["pass"], "_G4_pass": g4["pass"]}


# ------------------------------------------------------------------------------------------------------------ CPU / GPU parity
def _rates(main):
    out = {f"fpr:{s}": v for s, v in main["a_fpr_per_source"].items()}
    out["tpr:v3F_pairs"] = main["c_oi_pairs_tpr"]; out["tpr:all_full"] = main["tpr_all_full"]
    out.update({f"tpr:{p}": v for p, v in main["tpr_per_positive_source"].items()})
    return out


def parity(folders, out, approval_base=None, name=None, spec_path=None, eligibility="approved", log=print, tol=PARITY_TOL, xcache=None):
    """Recompute the MAIN nested run of one saved candidate on this CPU runtime and compare it with the saved result (thresholds per
    fold, every reported rate). Default candidate: the stage-1 best CLIP candidate. Written to OUT/cpu_parity/<name>.json; never written
    into candidates/. Verdict identical / within_tolerance (every |delta rate| <= tol) / differs -> ParityStop (owner decision)."""
    S = spec(spec_path); F = families(out); modern = F["modern"]; have, _ = saved_candidates(out, S, modern)
    if name is None:
        name = plan(out, S, modern)[2].get("stage1_best_clip")
        if name is None:
            raise RuntimeError("stage-1 grid incomplete: no saved candidate to compare")
    ref = have[name]; c = ref["candidate"]; p = os.path.join(out, "cpu_parity", safe(name) + ".json")
    if os.path.exists(p):
        rec = json.load(open(p))
    else:
        cpus = os.cpu_count() or 1; pool, ok = _Pool(folders, out, approval_base, 1, cpus, spec_path, eligibility, log, xcache=xcache), False
        try:
            _, _, res, sec = pool.p.map(_unit, [(c, MAIN)])[0]; ok = True
        finally:
            pool.close(ok)
        a, b = _rates(ref["main"]), _rates(res)
        d_rate = {k: (b[k]["rate"] - a[k]["rate"]) if (a[k]["rate"] is not None and b[k]["rate"] is not None) else None for k in a}
        d_k = {k: b[k]["k"] - a[k]["k"] for k in a}
        d_t = [float(y - x) for x, y in zip(ref["main"]["thresholds"], res["thresholds"])]
        worst = max(abs(v) for v in d_rate.values() if v is not None)
        verdict = "identical" if all(v == 0 for v in d_k.values()) else ("within_tolerance" if worst <= tol else "differs")
        rec = {"candidate": name, "saved_device": (ref.get("compute") or {}).get("device", "GPU run (VT, TorchLR)"),
               "cpu": {"solver": "sklearn LogisticRegression lbfgs (VT.LRClf without CUDA)", "seconds": sec, "threads": cpus},
               "thresholds_saved": ref["main"]["thresholds"], "thresholds_cpu": res["thresholds"], "threshold_delta": d_t,
               "delta_k": d_k, "delta_rate": d_rate, "max_abs_delta_rate": worst, "tolerance": tol, "verdict": verdict,
               "scale": "classifier logit (decision_function) at both threshold selection and test", "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        _dump(rec, p)
    log(f"[parity] {name}: {rec['verdict']} (max |delta rate| {rec['max_abs_delta_rate']:.4f}; threshold deltas "
        f"{[round(x, 4) for x in rec['threshold_delta']]})")
    if rec["verdict"] == "differs":
        raise ParityStop(f"CPU sklearn result differs from the saved GPU result beyond {tol} ({p}); send this file: the owner decides "
                         "whether the remaining LR candidates may run on CPU")
    return rec
