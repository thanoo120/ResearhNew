"""Local (Windows, CPU) runner for V3 Day 3 = the r2 CPU resume (V3_Day3_CPU_Resume_r2.ipynb) without Colab.

The METHOD is not reimplemented. Every fit, unit, candidate, selection, final G3/G4, probe, threshold audit and metric is computed
by the code of the verified r2 package (indicator_v3_package_d3cpu_r2.zip, sha256 9cb2963f..., trainer 676e324c...), extracted
to LOCAL/pkg and imported from there:
  global_head.v3_cpu_resume (CR): run_remaining / run_final / status / forecast (spawn workers, 1 thread each, memmapped cache)
  global_head.v3_train (VT): the trainer, unchanged (code_integrity active), VT.run(stages=('families',)) = preflight + family check
  eval.v3_consolidate (CO): threshold audit, consolidated metrics
This module adds only the laptop logistics: hardware report, import of the Drive files with sha256 verification, a pristine copy
of the Colab checkpoints, verification gates, laptop-vs-Colab and CPU-vs-GPU parity, a multi-worker benchmark, a lock + sleep
prevention for an unattended run, progress/ETA and the day3_results.zip (same contents as notebook cell 12, plus local records)."""
from __future__ import annotations

import glob
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.dirname(os.path.dirname(HERE))                       # indicator_v3
sys.path.insert(0, HERE)
import colab_make_transfer as TM  # noqa: E402

PKG_ZIP = os.path.join(V3, "colab", "dist", "indicator_v3_package_d3cpu_r2.zip")
PKG_SHA = "9cb2963fed875d90abe388beece49f2b6b8f5ced1d0070241a616a96a18f7448"
V3_TRAIN_SHA = "676e324c3820b64e7b91b3a4c6340eb4a0391c36fb585f538f4faa9d986765ed"
SPEC_SHA = "4b0bde8306de749aafffc9cd8e2fc5cab3d51268225586e4ac47293f459159ad"
EXPECTED_ROWS = 184047
MIN_CANDIDATES = 16
NEEDED = ("numpy", "scipy", "scikit-learn", "threadpoolctl", "torch", "psutil")
MARK = ".extract_complete.json"
SAFE_FREE_GB = 2.0          # a worker count is "safe" only if at least this much RAM stayed available during its benchmark
WATCH_LOW_GB = 1.0          # run: warning below this
WATCH_CRIT_GB = 0.6         # run: below this for WATCH_HOLD_S the run stops itself (saved units stay) instead of a RAM crash
WATCH_HOLD_S = 20
EST_BYTES_PER_ROW = 14_900  # stored feature bytes per index row (7 arrays, float16; estimate until transfer_plan.json gives exact sizes)
EST_ROWS = 185_952          # rows in the five feature folders (184,047 eligible + 1,905 E1-excluded rows kept in the table)
EST_UNIVERSE = 95_000       # universe rows (estimate until families.json is imported)


@dataclass
class Cfg:
    local: str = field(default_factory=lambda: os.environ.get("AAWF_D3_LOCAL") or os.path.join(V3, "local_day3"))
    production: bool = True              # False only in the synthetic self-test of this module
    spec_path: str | None = None         # None = packaged, approved spec
    eligibility: object = "approved"     # owner-approved E1 (approvals_v3.json)
    preflight_expected: object = "spec"  # 184,047 rows (v3_preflight.EXPECTED_ROWS)
    v2_bundle: str | None = "default"    # LOCAL/v2_bundle
    pkg: str | None = None               # default LOCAL/pkg

    @property
    def P(self):
        L = self.local; d3 = os.path.join(L, "day3")
        return {"pkg": self.pkg or os.path.join(L, "pkg"), "features": os.path.join(L, "features"), "day3": d3, "out": os.path.join(d3, "train"),
                "preflight": os.path.join(d3, "preflight"), "d2gates": os.path.join(L, "day2_dev", "gates"), "xcache": os.path.join(L, "xcache"),
                "logs": os.path.join(L, "logs"), "results": os.path.join(L, "results"), "orig": os.path.join(L, "colab_original"),
                "manifest": os.path.join(L, "transfer_manifest.json"), "incoming": os.path.join(L, "incoming"),
                "v2b": os.path.join(L, "v2_bundle") if self.v2_bundle == "default" else self.v2_bundle}


# ------------------------------------------------------------------------------------------------------------ small helpers
class Log:
    def __init__(self, path=None):
        self.path = path
        if path:
            os.makedirs(os.path.dirname(path), exist_ok=True)

    def __call__(self, *a):
        s = " ".join(str(x) for x in a); line = f"{time.strftime('%H:%M:%S')} {s}"
        print(line, flush=True)
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")


def sha_file(p, bs=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()


def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def jdump(obj, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".part", "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=str)
    os.replace(p + ".part", p)


def rec_path(cfg, name):
    return os.path.join(cfg.P["logs"], name + ".json")


def record(cfg, name):
    p = rec_path(cfg, name)
    return jload(p) if os.path.exists(p) else None


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


# ------------------------------------------------------------------------------------------------------------ package
def setup_pkg(cfg, log=print):
    """Verified all-or-nothing extraction of the r2 package to LOCAL/pkg (as notebook cell 2) and the trainer sha (cell 2b)."""
    raw = open(PKG_ZIP, "rb").read(); got = hashlib.sha256(raw).hexdigest()
    if got != PKG_SHA:
        raise RuntimeError(f"package {PKG_ZIP} sha256 {got[:12]} != {PKG_SHA[:12]}: wrong package")
    zf = zipfile.ZipFile(io.BytesIO(raw)); assert zf.testzip() is None
    info = json.loads(zf.read("package_info.json")); names = sorted(info["files"])
    for n in names:
        if hashlib.sha256(zf.read(n)).hexdigest() != info["files"][n]:
            raise RuntimeError(f"package member {n} hash mismatch")
    dest = cfg.P["pkg"]; stage = dest + ".partial"

    def ok_tree(root):
        try:
            if jload(os.path.join(root, MARK))["package_sha256"] != PKG_SHA:
                return False
        except Exception:  # noqa: BLE001
            return False
        return all(os.path.isfile(os.path.join(root, n)) and sha_file(os.path.join(root, n)) == info["files"][n] for n in names)
    if ok_tree(dest):
        log(f"[pkg] reused (verified) {len(names)} files in {dest}")
    else:
        for p in (dest, stage):
            if os.path.exists(p):
                shutil.rmtree(p)
        zf.extractall(stage); jdump({"package_sha256": PKG_SHA, "at": now()}, os.path.join(stage, MARK))
        assert ok_tree(stage), "extraction incomplete"
        os.replace(stage, dest); log(f"[pkg] extracted (verified) {len(names)} files to {dest}")
    t = sha_file(os.path.join(dest, "global_head", "v3_train.py"))
    if t != V3_TRAIN_SHA:
        raise RuntimeError("trainer differs from the f50169bb package: stop")
    gi = os.path.join(cfg.local, ".gitignore")
    if not os.path.exists(gi):
        open(gi, "w").write("# local Day-3 data and results: never committed\n*\n")
    return {"package_sha256": PKG_SHA, "files": len(names), "v3_train_sha256": t}


def activate(cfg):
    """Import the package code (never the working-tree copy) and return (VT, CR, v3guard)."""
    pkg = cfg.P["pkg"]
    if not os.path.exists(os.path.join(pkg, MARK)):
        raise RuntimeError(f"package not extracted in {pkg}: run `setup` first")
    if pkg not in sys.path:
        sys.path.insert(0, pkg)
    import v3guard
    import global_head.v3_train as VT
    import global_head.v3_cpu_resume as CR
    if os.path.dirname(os.path.dirname(os.path.abspath(VT.__file__))) != os.path.abspath(pkg):
        raise RuntimeError(f"global_head imported from {VT.__file__}, not from the verified package {pkg}")
    if cfg.spec_path:
        VT.SPEC_PATH = cfg.spec_path
    v3guard.check(cfg.local)
    return VT, CR, v3guard


def folders(cfg):
    """Feature folders in the Table order of the Colab run: the five fixed folders, then supp_* (sorted)."""
    F = cfg.P["features"]; out = [os.path.join(F, n) for n, _, _ in TM.FEATURES]
    out += [p for p in sorted(glob.glob(os.path.join(F, "supp_*"))) if os.path.isfile(os.path.join(p, "run_info.json"))]
    return out


# ------------------------------------------------------------------------------------------------------------ environment
def cpu_name():
    try:
        import winreg
        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except Exception:  # noqa: BLE001
        return platform.processor()


def env_report(cfg, log=print):
    import importlib.metadata as md
    import psutil
    vm = psutil.virtual_memory()
    vers = {}
    for p in NEEDED:
        try:
            vers[p] = md.version(p)
        except md.PackageNotFoundError:
            vers[p] = None
    disks = {}
    for d in sorted({os.path.splitdrive(os.path.abspath(cfg.local))[0] + "\\", "C:\\", "D:\\"}):
        try:
            u = shutil.disk_usage(d); disks[d] = {"free_gb": round(u.free / 2**30, 1), "total_gb": round(u.total / 2**30, 1)}
        except OSError:
            pass
    cuda = None
    try:
        import torch
        cuda = bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        pass
    bat = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
    rep = {"at": now(), "cpu": cpu_name(), "physical_cores": psutil.cpu_count(logical=False), "logical_cpus": psutil.cpu_count(),
           "ram_total_gb": round(vm.total / 2**30, 2), "ram_available_gb": round(vm.available / 2**30, 2), "disks": disks,
           "python": sys.version.split()[0], "executable": sys.executable, "utf8_mode": bool(sys.flags.utf8_mode), "packages": vers,
           "missing": [p for p, v in vers.items() if v is None], "torch_cuda_available": cuda,
           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "on_ac_power": (bat.power_plugged if bat else None),
           "battery_percent": (bat.percent if bat else None), "local_root": cfg.local, "platform": platform.platform()}
    need_gb = 12
    lf = disks.get(os.path.splitdrive(os.path.abspath(cfg.local))[0] + "\\", {}).get("free_gb")
    rep["checks"] = {"python_3_11": sys.version_info[:2] == (3, 11), "packages_complete": not rep["missing"],
                     "disk_free_ge_12gb_on_local_drive": (lf or 0) >= need_gb, "ram_total_ge_11gb": rep["ram_total_gb"] >= 11,
                     "gpu_not_used": os.environ.get("CUDA_VISIBLE_DEVICES") == ""}
    jdump(rep, rec_path(cfg, "env"))
    log(f"[env] {rep['cpu']} | {rep['physical_cores']} physical / {rep['logical_cpus']} logical | RAM {rep['ram_total_gb']} GB "
        f"(available {rep['ram_available_gb']} GB) | disks {disks} | Python {rep['python']} | AC power {rep['on_ac_power']}")
    log(f"[env] packages {vers}; missing {rep['missing'] or 'none'}; checks {rep['checks']}")
    return rep


# ------------------------------------------------------------------------------------------------------------ space check
def space(cfg, plan_path=None, log=print):
    """Disk and RAM needs BEFORE downloading: transfer zip, extracted files, feature cache, peak on the local drive; workers that fit."""
    import psutil
    src, files = "estimate", None
    for p in [plan_path, cfg.P["manifest"]]:
        if p and os.path.exists(p):
            J = jload(p); files = {r: (v["size"] if isinstance(v, dict) else v) for r, v in J["files"].items()}; src = p; break
    if files:
        total = sum(files.values()); feat = sum(v for r, v in files.items() if r.startswith("features/"))
    else:
        feat = EST_ROWS * EST_BYTES_PER_ROW; total = feat + 60 * 2**20
    fp = os.path.join(cfg.P["out"], "families.json")
    U = jload(fp).get("universe_rows", EST_UNIVERSE) if os.path.exists(fp) else EST_UNIVERSE
    cache = U * (3072 + 1536) * 4                         # combined CLIP+DINOv2 (3,072-d) and CLIP L/14 multi (1,536-d), float32
    other = 400 * 2**20                                   # logs, units, results, tmp, package
    imported = os.path.exists(cfg.P["manifest"])
    peak = (0 if imported else total) * 1.0 + total + cache + other      # zip present during import + extracted + cache + other
    drive = os.path.splitdrive(os.path.abspath(cfg.local))[0] + "\\"
    free = shutil.disk_usage(drive).free; vm = psutil.virtual_memory(); av = vm.available / 2**30
    B = record(cfg, "benchmark") or {}
    pw = max([r.get("max_worker_rss_gb") or 0 for r in B.get("runs", [])] + [0]) or B.get("per_worker_gb_estimate") or 3.2
    fit = max(0, int((av - SAFE_FREE_GB - 0.5) // pw))
    rep = {"at": now(), "size_source": src, "transfer_zip_gb": round(total / 2**30, 2), "features_gb": round(feat / 2**30, 2),
           "extracted_gb": round(total / 2**30, 2), "feature_cache_gb": round(cache / 2**30, 2), "universe_rows": U,
           "other_gb": round(other / 2**30, 2), "peak_on_local_drive_gb": round(peak / 2**30, 2),
           "after_deleting_zip_gb": round((total + cache + other) / 2**30, 2), "local_drive": drive, "local_drive_free_gb": round(free / 2**30, 1),
           "c_free_gb": round(shutil.disk_usage("C:\\").free / 2**30, 1), "ram_total_gb": round(vm.total / 2**30, 1),
           "ram_available_gb": round(av, 1), "per_worker_gb": round(pw, 2), "workers_that_fit_now": fit,
           "tmp_dir": os.environ.get("TEMP")}
    rep["ok"] = drive.upper().startswith("D") and free > 1.2 * peak
    jdump(rep, rec_path(cfg, "space"))
    log(f"[space] sizes from {src}")
    log(f"[space] transfer zip {rep['transfer_zip_gb']} GB | extracted {rep['extracted_gb']} GB (features {rep['features_gb']} GB) | feature cache "
        f"{rep['feature_cache_gb']} GB ({U} universe rows) | other {rep['other_gb']} GB")
    log(f"[space] peak on {drive} {rep['peak_on_local_drive_gb']} GB (zip + extracted + cache), {rep['after_deleting_zip_gb']} GB after deleting the zip; "
        f"free {rep['local_drive_free_gb']} GB -> {'OK' if rep['ok'] else 'NOT OK'}; C: free {rep['c_free_gb']} GB (not used; TEMP = {rep['tmp_dir']})")
    log(f"[space] RAM available {rep['ram_available_gb']} of {rep['ram_total_gb']} GB; about {pw:.1f} GB per worker + {SAFE_FREE_GB} GB kept free "
        f"-> {fit} worker(s) fit right now" + ("" if fit >= 2 else " (close Chrome / other programs before benchmark and run)"))
    return rep


# ------------------------------------------------------------------------------------------------------------ import from Drive
def _safe_rel(rel):
    r = rel.replace("\\", "/")
    if r.startswith("/") or ":" in r or any(x in ("", ".", "..") for x in r.split("/")) or not r.startswith(TM.ALLOWED_TOP):
        raise ValueError(f"refused archive member path {rel!r}")
    return r


def _copy_stream(fi, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True); h = hashlib.sha256(); n = 0
    with open(dst + ".part", "wb") as fo:
        for b in iter(lambda: fi.read(1 << 22), b""):
            h.update(b); fo.write(b); n += len(b)
    os.replace(dst + ".part", dst)
    return h.hexdigest(), n


def import_files(cfg, zip_path=None, drive_root=None, manifest=None, log=print):
    """Copy the Drive files into LOCAL with their local names (colab_make_transfer.items), verifying sha256 against the Colab-side
    manifest when there is one. Training state (day3/train) is never overwritten: a file that already exists locally is kept and a
    differing copy is reported. Afterwards a read-only pristine copy of the imported Colab checkpoints is kept in LOCAL/colab_original."""
    VT, CR, G = activate(cfg); L = cfg.local; t0 = time.time()
    rep = {"at": now(), "source": None, "copied": 0, "skipped_same": 0, "kept_local_differs": [], "bytes": 0, "errors": []}
    man = None
    if zip_path:
        zf = zipfile.ZipFile(zip_path); man = json.loads(zf.read("transfer_manifest.json")); rep["source"] = f"zip {zip_path}"
        entries = [(r, None) for r in man["files"]]
    elif drive_root:
        v2, v3 = os.path.join(drive_root, "AAWF_indicator_v2"), os.path.join(drive_root, "AAWF_indicator_v3")
        entries = [(rel, src) for rel, src, _ in TM.items(v2, v3, G.check)]; rep["source"] = f"drive folder {drive_root}"
        mp_ = manifest or os.path.join(v3, "local_transfer", "transfer_manifest.json")
        man = jload(mp_) if os.path.exists(mp_) else None
        if man is None:
            log("[import] no Colab-side transfer_manifest.json: copies are hashed from the source files (weaker than a Colab-side manifest)")
    else:
        raise ValueError("give --zip or --drive-root")
    local_man = {"format": "aawf_v3_day3_local_transfer/1", "imported": now(), "colab_manifest": bool(man), "files": {}}
    if os.path.exists(cfg.P["manifest"]):
        local_man["files"] = jload(cfg.P["manifest"]).get("files", {})
    for i, (rel, src) in enumerate(entries):
        rel = _safe_rel(rel); dst = os.path.join(L, *rel.split("/")); G.check(dst)
        want = (man or {}).get("files", {}).get(rel)
        state = rel.startswith("day3/train/")
        if os.path.exists(dst):
            if want and os.path.getsize(dst) == want["size"] and sha_file(dst) == want["sha256"]:
                rep["skipped_same"] += 1; local_man["files"][rel] = want; continue
            if state:
                rep["kept_local_differs"].append(rel); continue
        fi = zf.open(rel) if zip_path else open(src, "rb")
        with fi:
            h, n = _copy_stream(fi, dst)
        if want and (h != want["sha256"] or n != want["size"]):
            os.remove(dst); rep["errors"].append(f"{rel}: sha256/size differ from the Colab manifest (download corrupted)"); continue
        local_man["files"][rel] = {"size": n, "sha256": h, "required": (want or {}).get("required", True),
                                   "hash_source": "colab manifest" if want else "local copy of the source file"}
        rep["copied"] += 1; rep["bytes"] += n
        if n > 1 << 27 or i % 50 == 0:
            log(f"[import] {i + 1}/{len(entries)} {rel} ({n / 2**20:.0f} MB) {time.time() - t0:.0f} s")
    jdump(local_man, cfg.P["manifest"])
    rep["seconds"] = round(time.time() - t0, 1)
    rep["pristine"] = snapshot_colab(cfg, log)
    jdump(rep, rec_path(cfg, "import"))
    log(f"[import] copied {rep['copied']} ({rep['bytes'] / 2**30:.2f} GB), unchanged {rep['skipped_same']}, kept local (differs) "
        f"{len(rep['kept_local_differs'])}, errors {len(rep['errors'])}")
    if rep["errors"]:
        raise RuntimeError("import errors: " + "; ".join(rep["errors"][:5]))
    return rep


def colab_train_files(cfg):
    """day3/train files that came from Colab (the transfer manifest), relative to LOCAL."""
    if not os.path.exists(cfg.P["manifest"]):
        return {}
    return {r: v for r, v in jload(cfg.P["manifest"])["files"].items() if r.startswith("day3/train/")}


def snapshot_colab(cfg, log=print):
    """Read-only zip of the imported Colab training state (candidates, units, parity, families...), made once; never modified."""
    z = os.path.join(cfg.P["orig"], "colab_train_state.zip")
    if os.path.exists(z):
        return {"zip": z, "sha256": sha_file(z), "note": "existing pristine copy kept (made at the first import)"}
    files = colab_train_files(cfg)
    os.makedirs(cfg.P["orig"], exist_ok=True)
    with zipfile.ZipFile(z + ".part", "w", zipfile.ZIP_DEFLATED) as zf:
        for r in sorted(files):
            p = os.path.join(cfg.local, *r.split("/"))
            if os.path.exists(p):
                zf.write(p, r)
    os.replace(z + ".part", z); os.chmod(z, 0o444)
    s = sha_file(z); jdump({"zip": z, "sha256": s, "files": len(files), "at": now()}, os.path.join(cfg.P["orig"], "colab_train_state.json"))
    os.chmod(os.path.join(cfg.P["orig"], "colab_train_state.json"), 0o444)
    log(f"[import] pristine copy of {len(files)} Colab training files: {z} (read-only, sha256 {s[:12]})")
    return {"zip": z, "sha256": s, "files": len(files)}


# ------------------------------------------------------------------------------------------------------------ verification
def _snapshot_inputs(cfg):
    return {os.path.relpath(p, cfg.local).replace("\\", "/"): [os.path.getsize(p), os.stat(p).st_mtime_ns]
            for f in folders(cfg) for p in sorted(glob.glob(os.path.join(f, "*"))) if os.path.isfile(p)}


def verify(cfg, log=print, full_hash=True):
    """Every gate before any fit. Writes logs/verify.json; `run` refuses without pass = True."""
    VT, CR, G = activate(cfg); P = cfg.P; chk = {}; info = {}
    import numpy as np

    def ok(name, cond, detail=""):
        chk[name] = bool(cond); log(f"[verify] {'PASS' if cond else 'FAIL'} {name} {detail}")
        return cond
    ok("package_trainer_sha", sha_file(os.path.join(P["pkg"], "global_head", "v3_train.py")) == V3_TRAIN_SHA)
    S = CR.spec(cfg.spec_path)
    if cfg.production:
        ok("spec_sha_approved", S["_sha"] == SPEC_SHA, S["_sha"][:12])
    FO = folders(cfg); miss = []
    for f in FO:
        for k in TM.KEYS:
            if not os.path.isfile(os.path.join(f, k + ".npy")):
                miss.append(f"{os.path.basename(f)}/{k}.npy")
        if not os.path.isfile(os.path.join(f, "index.jsonl")):
            miss.append(f"{os.path.basename(f)}/index.jsonl")
        if not os.path.basename(f).startswith("v2_") and not os.path.isfile(os.path.join(f, "run_info.json")):
            miss.append(f"{os.path.basename(f)}/run_info.json")
    ok("feature_files_present", not miss, f"{len(FO)} folders; missing {miss[:6]}")
    need = [os.path.join(P["out"], "families.json")] + ([os.path.join(P["preflight"], "preflight.json")] if cfg.production else [])
    if miss or not all(os.path.exists(x) for x in need):
        rep = {"at": now(), "pass": False, "checks": chk, "info": {"missing_inputs": miss[:20] + [x for x in need if not os.path.exists(x)]}}
        jdump(rep, rec_path(cfg, "verify"))
        log("[verify] NOT PASSED: the Drive files are not imported yet (guide step 2-3: import --zip ...); nothing else checked")
        return rep
    dup = [p for top in (P["features"], P["day3"]) for p in glob.glob(os.path.join(top, "**", "*"), recursive=True)
           if " (" in os.path.basename(p) and os.path.basename(p).split(" (")[-1][:1].isdigit()]
    ok("no_duplicate_download_names", not dup, str(dup[:3]))
    shapes = {}
    for f in FO:
        n_idx = sum(1 for _ in open(os.path.join(f, "index.jsonl"), encoding="utf-8")) if os.path.isfile(os.path.join(f, "index.jsonl")) else -1
        for k in TM.KEYS:
            p = os.path.join(f, k + ".npy")
            if os.path.isfile(p):
                a = np.load(p, mmap_mode="r"); shapes[f"{os.path.basename(f)}/{k}"] = [list(a.shape), str(a.dtype), n_idx]
    bad = {k: v for k, v in shapes.items() if v[0][0] != v[2]}
    ok("array_rows_equal_index_lines", not bad and shapes, f"{len(shapes)} arrays; mismatches {list(bad)[:4]}")
    info["rows_per_folder"] = {os.path.basename(f): shapes.get(f"{os.path.basename(f)}/context", [[None]])[0][0] for f in FO}
    # sha256 against the Colab-side manifest (all inputs + the imported checkpoints)
    man = jload(P["manifest"]) if os.path.exists(P["manifest"]) else None
    if man:
        mism, absent, n = [], [], 0
        fixed = ("features/", "v2_bundle/", "day3/preflight/", "day2_dev/", "day3/train/candidates/", "day3/train/cpu_units/")
        for r, v in man["files"].items():
            if not r.startswith(fixed):
                continue
            p = os.path.join(cfg.local, *r.split("/"))
            if not os.path.exists(p):
                absent.append(r); continue
            n += 1
            if os.path.getsize(p) != v["size"] or (full_hash and sha_file(p) != v["sha256"]):
                mism.append(r)
        ok("sha256_equal_transfer_manifest", not mism and not absent, f"{n} files hashed; differ {mism[:4]}; absent {absent[:4]}")
        info["manifest_hash_source"] = sorted({v.get("hash_source", "colab manifest") for v in man["files"].values()})
    else:
        ok("sha256_equal_transfer_manifest", not cfg.production, "no transfer manifest (import first)")
    if cfg.production:
        pre = jload(os.path.join(P["preflight"], "preflight.json"))
        ok("recorded_gpu_preflight_pass_184047", pre.get("pass") and pre.get("total_rows") == EXPECTED_ROWS, str(pre.get("total_rows")))
        conf = jload(os.path.join(P["preflight"], "e1_prefit_confirmations.json"))["confirmations"]
        ok("e1_prefit_confirmations_all_true", all(conf.values()), str(conf))
        from eval.v2_comparator import V2Photo
        try:
            V2Photo(P["v2b"]); ok("v2_bundle_sha256_frozen", True)
        except Exception as e:  # noqa: BLE001
            ok("v2_bundle_sha256_frozen", False, repr(e))
    FAM = CR.families(P["out"])
    if cfg.production:
        ok("families_written_by_same_trainer", FAM["code"]["v3_train_sha256"] == V3_TRAIN_SHA)
    st = CR.status(P["out"], spec_path=cfg.spec_path)
    ok("saved_candidates_valid", not st["invalid_candidate_files"] and st["valid_candidates"] >= (MIN_CANDIDATES if cfg.production else 1),
       f"{st['valid_candidates']} valid, invalid {st['invalid_candidate_files']}")
    info["candidates"] = [{k: r[k] for k in ("candidate", "M_mean_logo_tpr", "logo_min", "worst_family", "fpr", "v3F_pairs_tpr", "tpr_all_full")}
                          for r in st["table"]]
    info["next_step"] = st["next_step"]; info["pending_units_saved"] = st["pending_units_saved"]; info["trace"] = st["trace"]
    for r in st["table"]:
        log(f"[verify]   {r['candidate']:58s} M {r['M_mean_logo_tpr']:.4f} min {r['logo_min']:.3f} | V3-F {r['v3F_pairs_tpr']:.3f}")
    log(f"[verify] NEXT: {st['next_step']}; units saved per pending candidate {st['pending_units_saved']}")
    units = unit_files(cfg); info["saved_units"] = {"colab": sum(v == "colab" for v in units.values()), "total": len(units)}
    ok("saved_units_readable", all(_readable(p) for p in units), f"{len(units)} unit files")
    par = glob.glob(os.path.join(P["out"], "cpu_parity", "*.json"))
    vd = {os.path.basename(p): jload(p).get("verdict") for p in par}; info["colab_parity_records"] = vd
    ok("colab_parity_not_differs", "differs" not in vd.values(), str(vd))
    # the trainer's own checks on the LOCAL arrays: approvals, code integrity, E1, preflight (184,047 rows), family lists unchanged
    import time as _t
    t = _t.time()
    try:
        fam = VT.run(FO, P["out"], stages=("families",), approval_base=P["day3"], log=log, preflight_expected=cfg.preflight_expected,
                     eligibility=cfg.eligibility)
        same = fam["modern"] == FAM["modern"] and fam["gan"] == FAM["gan"] and \
            fam["amendment_A1"]["primary_g3b_families"] == FAM["amendment_A1"]["primary_g3b_families"]
        ok("trainer_preflight_and_families_on_local_arrays", same, f"universe rows {fam['universe_rows']} ({_t.time() - t:.0f} s)")
        if cfg.production:
            lp = jload(os.path.join(P["out"], "preflight.json"))
            ok("local_preflight_total_rows_184047", lp.get("total_rows") == EXPECTED_ROWS, str(lp.get("total_rows")))
    except Exception as e:  # noqa: BLE001
        ok("trainer_preflight_and_families_on_local_arrays", False, repr(e))
    rep = {"at": now(), "pass": all(chk.values()), "checks": chk, "info": info, "package_sha256": PKG_SHA, "inputs": _snapshot_inputs(cfg)}
    jdump(rep, rec_path(cfg, "verify"))
    log(f"[verify] {'ALL PASS' if rep['pass'] else 'NOT PASSED: ' + str([k for k, v in chk.items() if not v])}")
    return rep


def _readable(p):
    try:
        if p.endswith(".json"):
            jload(p)
        return True
    except Exception:  # noqa: BLE001
        return False


def unit_files(cfg):
    """Every saved unit file -> 'colab' (in the transfer manifest) or 'laptop' (computed here)."""
    col = colab_train_files(cfg); root = os.path.join(cfg.P["out"], "cpu_units"); out = {}
    for p in sorted(glob.glob(os.path.join(root, "*", "*"))):
        if p.endswith((".json", ".npz")):
            r = os.path.relpath(p, cfg.local).replace("\\", "/"); out[p] = "colab" if r in col else "laptop"
    return out


def selftest(cfg, log=print):
    """The r2 package's own synthetic self-test (notebook cell 3), run from LOCAL/pkg with this Python."""
    tmp = os.path.join(cfg.local, "tmp"); os.makedirs(tmp, exist_ok=True)
    t = time.time(); env = dict(os.environ, PYTHONUTF8="1", CUDA_VISIBLE_DEVICES="", TEMP=tmp, TMP=tmp)
    r = subprocess.run([sys.executable, "-X", "utf8", "tests_v3_day3_cpu.py", "--fast"], cwd=cfg.P["pkg"], env=env, capture_output=True, text=True)
    tail = (r.stdout + r.stderr).strip().splitlines()[-12:]
    for x in tail:
        log("[selftest] " + x)
    res = os.path.join(cfg.P["pkg"], "eval", "tests_v3_day3_cpu_fast_results.json")
    J = jload(res) if os.path.exists(res) else {}
    rep = {"at": now(), "pass": r.returncode == 0 and bool(J.get("results")) and all(v["ok"] for v in J["results"].values()),
           "returncode": r.returncode, "results": J.get("results"), "seconds": round(time.time() - t, 1)}
    jdump(rep, rec_path(cfg, "selftest")); log(f"[selftest] {'PASS' if rep['pass'] else 'FAIL'} ({rep['seconds']:.0f} s)")
    return rep


# ------------------------------------------------------------------------------------------------------------ parity
def _leaves(x, pre=""):
    if isinstance(x, dict):
        for k in sorted(x):
            yield from _leaves(x[k], f"{pre}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from _leaves(v, f"{pre}[{i}]")
    else:
        yield pre, x


def compare(saved, new, tol):
    """identical (every count k equal) / within_tolerance (every |delta rate| <= tol) / differs: the rule of CR.parity, applied to
    every 'k' and 'rate' leaf of a unit result; also reports bitwise equality and the largest threshold difference."""
    A, B = dict(_leaves(saved)), dict(_leaves(new))
    if A.keys() != B.keys():
        return {"verdict": "differs", "reason": "result structure differs", "only_saved": sorted(A.keys() - B.keys())[:5],
                "only_new": sorted(B.keys() - A.keys())[:5]}
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)  # noqa: E731
    dk = {k: B[k] - A[k] for k in A if k.endswith("/k") and num(A[k]) and A[k] != B[k]}
    dr = [abs(B[k] - A[k]) for k in A if k.endswith("/rate") and num(A[k]) and num(B[k])]
    dt = [abs(B[k] - A[k]) for k in A if "threshold" in k and num(A[k]) and num(B[k])]
    worst = max(dr) if dr else 0.0
    v = "identical" if not dk else ("within_tolerance" if worst <= tol else "differs")
    return {"verdict": v, "bitwise_equal": A == B, "differing_counts": dk, "max_abs_delta_rate": worst,
            "max_abs_delta_threshold": max(dt) if dt else 0.0, "n_rates": len(dr)}


def parity(cfg, log=print, max_colab_units=None, workers=None):
    """Before any new unit: (1) CPU-vs-GPU: the stage-1 best CLIP candidate's main nested run recomputed here (1 thread, like every
    unit) vs the saved GPU candidate, CR.parity's rule (|delta rate| <= 0.005); also vs the Colab CPU parity record; (2) laptop-vs-Colab:
    one saved Colab CPU unit per classifier recomputed here; they must agree before laptop units are combined with Colab units in one
    candidate. 'differs' stops for the owner. Records: day3/train/cpu_parity_local/*.json, logs/parity_local.json."""
    VT, CR, G = activate(cfg); P = cfg.P; out = P["out"]; FO = folders(cfg)
    S = CR.spec(cfg.spec_path); F = CR.families(out); modern = F["modern"]; have, _ = CR.saved_candidates(out, S, modern)
    name = CR.plan(out, S, modern)[2].get("stage1_best_clip")
    ref = have[name]; c = ref["candidate"]
    jobs = [("gpu", c, CR.MAIN, ref["main"])]
    by_clf = {}
    for p, src in unit_files(cfg).items():
        if src != "colab" or not p.endswith(".json") or os.path.basename(p).startswith("__"):
            continue
        r = jload(p)
        if r.get("spec_sha256") != S["_sha"] or r.get("modern_families") != modern:
            continue
        k = r["candidate"]["clf"]
        if k not in by_clf or (r["unit"] == CR.MAIN and by_clf[k]["unit"] != CR.MAIN):
            by_clf[k] = r
    for k, r in sorted(by_clf.items())[:max_colab_units]:
        jobs.append(("colab_cpu", r["candidate"], r["unit"], r["result"]))
    d = os.path.join(out, "cpu_parity_local"); recs = []; todo = []
    for kind, cc, u, saved in jobs:
        p = os.path.join(d, CR.safe(f"{kind}__{cc['name']}__{u}") + ".json")
        if os.path.exists(p):
            recs.append(jload(p))
        else:
            todo.append((kind, cc, u, saved, p))
    if todo:
        w = workers or min(len(todo), max(1, (os.cpu_count() or 2) // 2))
        log(f"[parity] recomputing {len(todo)} unit(s) on this laptop ({w} worker(s) x 1 thread): "
            + ", ".join(f"{k}:{cc['name']}:{u}" for k, cc, u, _, _ in todo))
        pool, okp = CR._Pool(FO, out, P["day3"], w, 1, cfg.spec_path, cfg.eligibility, log, xcache=P["xcache"]), False
        try:
            res = pool.p.map(CR._unit, [(cc, u) for _, cc, u, _, _ in todo], chunksize=1); okp = True
        finally:
            pool.close(okp)
        for (kind, cc, u, saved, p), (_, _, new, sec) in zip(todo, res):
            if kind == "gpu":
                a, b = CR._rates(saved), CR._rates(new)
                dk = {k: b[k]["k"] - a[k]["k"] for k in a if b[k]["k"] != a[k]["k"]}
                dr = [abs(b[k]["rate"] - a[k]["rate"]) for k in a if a[k]["rate"] is not None and b[k]["rate"] is not None]
                worst = max(dr) if dr else 0.0
                cmp_ = {"verdict": "identical" if not dk else ("within_tolerance" if worst <= CR.PARITY_TOL else "differs"),
                        "differing_counts": dk, "max_abs_delta_rate": worst,
                        "threshold_delta": [float(y - x) for x, y in zip(saved["thresholds"], new["thresholds"])]}
                cp = os.path.join(out, "cpu_parity", CR.safe(cc["name"]) + ".json")
                if os.path.exists(cp):                   # the Colab CPU recomputation of the same run (saved rates + its delta)
                    J = jload(cp); colab = {k: (a[k]["rate"] + J["delta_rate"][k]) if J["delta_rate"].get(k) is not None else None for k in a}
                    dd = [abs(b[k]["rate"] - colab[k]) for k in a if colab.get(k) is not None and b[k]["rate"] is not None]
                    cmp_["vs_colab_cpu_parity"] = {"max_abs_delta_rate": max(dd) if dd else 0.0,
                                                   "thresholds_equal": [float(x) for x in J["thresholds_cpu"]] == [float(x) for x in new["thresholds"]],
                                                   "max_abs_threshold_delta": max(abs(float(x) - float(y)) for x, y in zip(J["thresholds_cpu"], new["thresholds"])),
                                                   "colab_threads": J.get("cpu", {}).get("threads")}
            else:
                cmp_ = compare(saved, new, CR.PARITY_TOL)
            rec = {"kind": kind, "candidate": cc["name"], "unit": u, "seconds_laptop": sec, "threads": 1, "tolerance": CR.PARITY_TOL,
                   "machine": CR._cpu_id(), "versions": _versions(), "at": now()} | cmp_
            jdump(rec, p); recs.append(rec)
    for r in recs:
        log(f"[parity] {r['kind']:9s} {r['candidate']} [{r['unit']}]: {r['verdict']} (max |delta rate| {r.get('max_abs_delta_rate', 0):.4f}"
            + (f"; bitwise {r['bitwise_equal']}" if "bitwise_equal" in r else "")
            + (f"; vs Colab CPU parity {r['vs_colab_cpu_parity']['max_abs_delta_rate']:.4f}" if "vs_colab_cpu_parity" in r else "") + ")")
    # Gating scope (2026-12-22, D3-003): a laptop-vs-Colab record gates the run only for a classifier the laptop will still fit.
    # Its purpose is that laptop units combined with Colab units (one candidate, one selection) come from equivalent computation;
    # a classifier with no remaining unit has its Colab results kept unchanged and is never recomputed or mixed. Its record is kept
    # and reported (informational), never deleted. The CPU-vs-GPU record (CR.parity's rule) always gates.
    need = laptop_classifiers(cfg, CR, VT)
    for r in recs:
        clf = r["candidate"].split("|")[1]
        r["gating"] = r["kind"] == "gpu" or clf in need
        if not r["gating"]:
            r["not_gating_reason"] = (f"no {clf} unit remains in the approved sequence (laptop fits only {sorted(need)}); the saved Colab "
                                      f"{clf} results are used unchanged and no laptop {clf} unit is combined with them")
    bad_info = [r for r in recs if not r["gating"] and r["verdict"] not in ("identical", "within_tolerance")]
    for r in bad_info:
        log(f"[parity] NOTE {r['candidate']} [{r['unit']}]: {r['verdict']} -- not gating: {r['not_gating_reason']} "
            f"(see cpu_parity_local/hgb_diagnosis.json and AUDIT_HISTORY_V3.md D3-003)")
    rep = {"at": now(), "records": recs, "pass": all(r["verdict"] in ("identical", "within_tolerance") for r in recs if r["gating"]),
           "gating_classifiers": sorted(need), "informational_differs": [f"{r['candidate']} [{r['unit']}]" for r in bad_info],
           "colab_units_compared": len([r for r in recs if r["kind"] == "colab_cpu"]),
           "note": "" if by_clf else "no Colab CPU unit was saved: only the CPU-vs-GPU comparison applies"}
    jdump(rep, rec_path(cfg, "parity_local"))
    if not rep["pass"]:
        raise CR.ParityStop(f"laptop results differ beyond {CR.PARITY_TOL}: see {d}; send these files: the owner decides how to continue")
    log(f"[parity] PASS ({len(recs)} comparison(s))")
    return rep


def laptop_classifiers(cfg, CR, VT):
    """Classifiers the laptop will still fit, from the approved sequence and the saved decisions (CR.pending): the stage-2a winner
    once stage 2a is decided (stages 2b, 2c and final use only the chosen candidate's classifier), otherwise all three; plus LR,
    which the final probes fit. Decided by VT.pick on the saved results, never by a parity outcome."""
    out = cfg.P["out"]; S = CR.spec(cfg.spec_path); modern = CR.families(out)["modern"]
    miss, step, tr = CR.pending(out, S, modern)
    have, _ = CR.saved_candidates(out, S, modern)
    if "W2a" in tr:
        need = {have[tr["W2a"]]["candidate"]["clf"]}
    else:
        need = {"lr", "mlp", "hgb"}
    need |= {c["clf"] for c in miss}
    return need | {"lr"}


def _versions():
    import importlib.metadata as md
    out = {}
    for p in NEEDED:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out | {"python": sys.version.split()[0]}


# ------------------------------------------------------------------------------------------------------------ benchmark and forecast
def _bench_job(c):
    """In a worker: one real outer-fold fit of candidate c (as CR's calibration), timed; result discarded."""
    import global_head.v3_cpu_resume as CR
    import global_head.v3_train as VT
    E = CR._W["E"]; CR._prep(E, c["feature"]); X = E.X(c["feature"]); m = E.fit_base(c) & (E.u["ofold"] != 0); t = time.time()
    VT.make_clf(c).fit(X[m], E.u["y"][m])
    return os.getpid(), round(time.time() - t, 3), CR._rss_gb()


def _colab_unit_names(cfg):
    return {p for p, s in unit_files(cfg).items() if s == "colab"}


def local_cost(cfg, CR, dims=None, n_fit=None, workers=1, factor=None):
    """CR.Cost using ONLY units measured on this laptop (Colab units ran on other hardware) and this CPU's calibration; the
    contention factor = measured laptop units / calibration, else the benchmark's parallel factor."""
    c = CR.Cost(cfg.P["out"], dims, n_fit, workers); col = _colab_unit_names(cfg); ms = {}
    for p, s in unit_files(cfg).items():
        if s != "laptop" or not p.endswith(".json") or os.path.basename(p).startswith("__"):
            continue
        try:
            r = jload(p); ms.setdefault(r["candidate"]["name"], {"c": r["candidate"], "s": []})["s"].append(float(r["seconds"]))
        except Exception:  # noqa: BLE001
            pass
    c.ms = ms
    import numpy as np
    ratios = [np.median(v["s"]) / (c.cal[k]["outer_fit_s"] * CR.UNIT_PER_OUTER_FIT) for k, v in ms.items() if k in c.cal and c.cal[k]["outer_fit_s"] > 0]
    if ratios:
        c.factor = float(np.median(ratios)); c.factor_source = "laptop units / calibration"
    elif factor:
        c.factor = float(factor); c.factor_source = "benchmark (parallel fits)"
    del col
    return c


def remaining_units(cfg, CR, VT):
    """Units still to compute in the approved sequence, per possible outcome of the selections not yet made (counts, not time)."""
    out = cfg.P["out"]; S = CR.spec(cfg.spec_path); F = CR.families(out); modern = F["modern"]; gan = F.get("gan") or []
    have, _ = CR.saved_candidates(out, S, modern); G = S["selection"]; n_u = 1 + len(modern); units = [CR.MAIN] + list(modern)

    def left(cs):
        return sum(n_u - len(CR._units_done(out, c, S, modern, units)) for c in {c["name"]: c for c in cs}.values() if c["name"] not in have)
    miss, step, tr = CR.pending(out, S, modern)
    done_units = sum(n_u for _ in have) + sum(len(CR._units_done(out, c, S, modern, units)) for c in miss)
    fin = 0 if (not miss and os.path.exists(os.path.join(out, "gates", "G3.json"))) else 1 + len(gan) + 1
    if "stage1_best_clip" not in tr:
        return {"step": step, "done_units": done_units, "note": "stage-1 grid incomplete"}
    grid = [VT.cand(f, "lr", C) for f in G["stage1_features"] for C in G["lr_C"]]
    bc = have[tr["stage1_best_clip"]]["candidate"]; comb = f"combined:{bc['feature']}+{G['combine_with']}"
    combs = [VT.cand(comb, "lr", C) for C in G["lr_C"]]; now_ = left(grid) + left(combs)
    if "W1" in tr:
        w1s = [have[tr["W1"]]["candidate"]]
    else:
        reps = [have[c["name"]] for c in grid if c["name"] in have]; best = VT.pick(reps)[0]["candidate"]
        w1s = [best, VT.cand(comb, "lr", best["C"])]
    scen = {}
    for w1 in w1s:
        f, C = w1["feature"], w1["C"]; s2a = [VT.cand(f, "lr", C), VT.cand(f, "mlp"), VT.cand(f, "hgb")]
        for c2 in ([have[tr["W2a"]]["candidate"]] if "W2a" in tr else s2a):
            b = left([VT.cand(f, c2["clf"], c2["C"], cf=m) for m in ("exclude", "cap25")])
            modes = [tr["cf_mode"]] if "cf_mode" in tr else ["include", "exclude", "cap25"]
            sh = max(left([VT.cand(f, c2["clf"], c2["C"], cf=m, head="shared")]) for m in modes)
            scen[f"W1 {f} | stage-2a winner {c2['clf']}"] = now_ + left(s2a) + b + sh + fin
    return {"step": step, "done_units": done_units, "remaining_units": scen,
            "range": [min(scen.values()), max(scen.values())], "units_per_candidate": n_u, "final_units": fin}


def _pending_prep(cfg, CR, VT):
    out = cfg.P["out"]; S = CR.spec(cfg.spec_path); F = CR.families(out); modern = F["modern"]
    batch, step, tr = CR.pending(out, S, modern)
    if not batch:
        return S, F, batch, step, tr, [], [], []
    feats, nfit = CR._plausible(out, S, modern, batch, step, tr)
    feats = sorted(set(feats) | set(S["selection"]["stage1_features"]))    # dimensions of every possible W1 feature (forecast only)
    calc = CR._calibration(out); seen = {(v["candidate"]["feature"], v["candidate"]["clf"], v["candidate"]["C"]) for v in calc.values()}
    cal = []
    extra = [VT.cand(batch[0]["feature"], "mlp"), VT.cand(batch[0]["feature"], "hgb")] if step.startswith("stage 1") else []
    for c in batch + extra:
        if (c["feature"], c["clf"], c["C"]) not in seen:
            cal.append(c); seen.add((c["feature"], c["clf"], c["C"]))
    return S, F, batch, step, tr, feats, nfit, cal


def benchmark(cfg, worker_list=(1, 2, 3), fits_per_worker=3, log=print):
    """Measured on THIS laptop, before the full run: (1) the r2 preparation (table, memmapped feature cache, one timed real fit per
    pending configuration incl. MLP/HGB = this CPU's calibration); (2) for each worker count, starting at 4: that many single-thread
    workers fitting the same real LR configuration at once -> per-fit time under contention, throughput, RAM per worker; (3) the best
    worker count (throughput within RAM) and the forecast of ALL remaining Day-3 work. Computes no unit and no candidate."""
    VT, CR, G = activate(cfg); P = cfg.P; out = P["out"]; FO = folders(cfg)
    import numpy as np
    import psutil
    S, F, batch, step, tr, feats, nfit, cal = _pending_prep(cfg, CR, VT)
    if not batch:
        log(f"[bench] {step}: no candidate pending (only the final stage); nothing to benchmark"); return None
    lr = next((c for c in batch if c["clf"] == "lr"), None) or VT.cand(batch[0]["feature"], "lr", S["selection"]["lr_C"][0])
    if lr["name"] not in CR._calibration(out) and all(c["name"] != lr["name"] for c in cal):
        cal.append(lr)
    t0 = time.time()
    pre = CR._prepare(FO, out, P["day3"], cfg.spec_path, cfg.eligibility, log, P["xcache"], sorted({c["feature"] for c in batch}), feats, nfit, cal)
    log(f"[bench] preparation {time.time() - t0:.0f} s (table {pre['setup_s']:.0f} s, cache {sum(pre['cache_build_s'].values()):.0f} s); "
        "single-thread real fits: " + ", ".join(f"{k} {v['outer_fit_s']:.1f} s" for k, v in pre["calibration"].items()))
    calib = CR._calibration(out)
    single = (calib.get(lr["name"]) or {}).get("outer_fit_s")
    d = max(pre["dims"].get(c["feature"], 3072) for c in batch); n_fit = max(pre["n_fit"].values()) if pre["n_fit"] else 30000
    pw = round((pre["table_rss_gb"] or 1.5) + n_fit * d * 24 / 2**30 + 0.5, 1)
    cache_gb = sum(pre["dims"].get(f, 0) * pre["n_universe"] * 4 / 2**30 for f in {c["feature"] for c in batch})
    phys = psutil.cpu_count(logical=False) or 1; logical = psutil.cpu_count() or 1
    runs = []
    for w in worker_list:
        if w > logical:
            log(f"[bench] {w} workers > {logical} logical CPUs: skipped"); continue
        av = psutil.virtual_memory().available / 2**30; need = w * pw + cache_gb + 1.5
        if need > av:
            log(f"[bench] {w} workers need about {need:.1f} GB, available {av:.1f} GB: skipped (close other programs to test it)"); continue
        pool, okp = CR._Pool(FO, out, P["day3"], w, 1, cfg.spec_path, cfg.eligibility, log, xcache=P["xcache"]), False
        try:
            t = time.time(); r = pool.p.map_async(_bench_job, [lr] * (w * fits_per_worker), chunksize=1); low = av
            while not r.ready():
                low = min(low, psutil.virtual_memory().available / 2**30); r.wait(1.0)
            res = r.get(); wall = time.time() - t; okp = True
        finally:
            pool.close(okp)
        secs = [s for _, s, _ in res]; rss = [x for _, _, x in res if x]
        per_pid = {}
        for pid, s, _ in res:
            per_pid.setdefault(pid, []).append(s)
        med = float(np.median(secs)); thr = w / med
        run = {"workers": w, "fits": len(secs), "median_fit_s": round(med, 2), "min_fit_s": min(secs), "max_fit_s": max(secs),
               "throughput_fits_per_min": round(60 * thr, 2), "contention_factor": round(med / single, 2) if single else None,
               "wall_s_incl_table_build": round(wall, 1), "max_worker_rss_gb": round(max(rss), 2) if rss else None,
               "min_available_ram_gb": round(low, 2), "safe": low >= SAFE_FREE_GB,
               "per_worker_median_s": {str(k): round(float(np.median(v)), 2) for k, v in per_pid.items()}}
        runs.append(run)
        log(f"[bench] {w} workers x 1 thread: median fit {med:.2f} s (single {single:.2f} s) -> {60 * thr:.1f} fits/min; "
            f"worker RSS max {run['max_worker_rss_gb']} GB; RAM available min {low:.1f} GB -> {'SAFE' if run['safe'] else 'NOT SAFE (< ' + str(SAFE_FREE_GB) + ' GB left)'}")
        if not run["safe"]:
            log("[bench] RAM margin too small: larger counts not tested"); break
        if len(runs) >= 2 and runs[-1]["throughput_fits_per_min"] < 1.05 * max(x["throughput_fits_per_min"] for x in runs[:-1]):
            log("[bench] throughput no longer improves by >= 5 %: larger counts not tested"); break
    if not runs:
        raise RuntimeError("no worker count could be benchmarked (RAM): close other programs and rerun")
    safe = [x for x in runs if x["safe"]]
    if not safe:
        jdump({"at": now(), "runs": runs, "error": "no safe worker count"}, rec_path(cfg, "benchmark_failed"))
        raise RuntimeError(f"even {runs[0]['workers']} worker(s) left < {SAFE_FREE_GB} GB RAM free: close programs (Chrome, ...) and rerun")
    best = max(safe, key=lambda x: x["throughput_fits_per_min"])
    near = [x for x in safe if x["throughput_fits_per_min"] >= 0.97 * best["throughput_fits_per_min"]]
    rec_w = min(near, key=lambda x: x["workers"])            # within 3 % of the best: fewer workers (less RAM, cooler)
    cost = local_cost(cfg, CR, pre["dims"], pre["n_fit"], rec_w["workers"], rec_w["contention_factor"])
    fc = CR.forecast(out, S, F["modern"], F.get("gan") or [], rec_w["workers"], cost)
    ru = remaining_units(cfg, CR, VT)
    rep = {"at": now(), "cpu": CR._cpu_id(), "physical_cores": phys, "logical_cpus": logical, "step": step,
           "prepare": {k: pre[k] for k in ("dims", "n_fit", "n_universe", "table_rss_gb", "setup_s", "cache_build_s")},
           "calibration_this_cpu": calib, "per_worker_gb_estimate": pw, "shared_cache_gb": round(cache_gb, 2), "bench_candidate": lr["name"],
           "runs": runs, "recommended_workers": rec_w["workers"], "best_throughput_workers": best["workers"],
           "forecast": fc, "remaining_units": ru, "versions": _versions()}
    jdump(rep, rec_path(cfg, "benchmark"))
    log(f"[bench] RECOMMENDED {rec_w['workers']} workers x 1 thread (fastest safe: {best['workers']}); remaining units "
        f"{ru.get('range')}; ALL remaining Day 3 on this laptop: {CR._fmt_range(fc)}")
    return rep


def status(cfg, log=print):
    """Progress: units/candidates done and remaining, ETA from laptop measurements; whether the runner is alive."""
    VT, CR, G = activate(cfg); out = cfg.P["out"]
    st = CR.status(out, spec_path=cfg.spec_path); ru = remaining_units(cfg, CR, VT); B = record(cfg, "benchmark") or {}
    R = record(cfg, "run_state") or {}; w = R.get("workers") or B.get("recommended_workers") or 1
    pre = B.get("prepare", {}); runs = {r["workers"]: r for r in B.get("runs", [])}
    cost = local_cost(cfg, CR, pre.get("dims"), pre.get("n_fit"), w, (runs.get(w) or {}).get("contention_factor"))
    S = CR.spec(cfg.spec_path); F = CR.families(out)
    fc = CR.forecast(out, S, F["modern"], F.get("gan") or [], w, cost) if st["pending"] else {"step": st["next_step"]}
    alive = runner_alive(cfg)
    uf = unit_files(cfg); lap = sum(v == "laptop" for v in uf.values())
    log(f"[status] runner {'RUNNING pid ' + str(R.get('pid')) + ' phase ' + str(R.get('phase')) if alive else 'not running'}; "
        f"saved candidates {st['valid_candidates']} (GPU {sum(1 for r in st['table'] if r['device'] != 'cpu')}, CPU "
        f"{sum(1 for r in st['table'] if r['device'] == 'cpu')}); unit files {len(uf)} (Colab {len(uf) - lap}, laptop {lap})")
    log(f"[status] step: {st['next_step']}")
    for c in st["pending"]:
        log(f"[status]   {c['name']}: {st['pending_units_saved'][c['name']]}/{st['units_per_candidate']} units")
    if ru.get("remaining_units"):
        lo, hi = ru["range"]; done = ru["done_units"]
        log(f"[status] units done {done}; remaining {lo}-{hi} (depends on the stage-2a winner) -> {100 * done / (done + hi):.0f}-"
            f"{100 * done / (done + lo):.0f} % complete")
    if fc.get("scenarios_h"):
        lo, hi = fc["range_h"]; t = time.time()
        log(f"[status] ETA with {w} workers ({cost.factor_source}): {CR._fmt_range(fc)} -> finish between "
            f"{time.strftime('%a %H:%M', time.localtime(t + lo * 3600))} and {time.strftime('%a %H:%M', time.localtime(t + hi * 3600))}")
    g = os.path.join(out, "gates", "G3.json")
    if not st["pending"]:
        log(f"[status] all candidates present; final G3 {'written' if os.path.exists(g) else 'pending'}; "
            f"zip {'written' if os.path.exists(os.path.join(cfg.P['results'], 'day3_results.zip')) else 'pending'}")
    return {"status": st, "remaining_units": ru, "forecast": fc, "runner_alive": alive}


# ------------------------------------------------------------------------------------------------------------ run (lock, no sleep)
def runner_alive(cfg):
    R = record(cfg, "run_state")
    if not R or not R.get("pid") or R.get("phase") in ("done", "stopped", "failed"):
        return False
    import psutil
    try:
        p = psutil.Process(R["pid"]); return abs(p.create_time() - R["create_time"]) < 2
    except psutil.Error:
        return False


def _keep_awake(on):
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))
    except Exception:  # noqa: BLE001
        pass


def _tick(cfg, stage, t0, **kw):
    import psutil
    p = os.path.join(cfg.P["day3"], "timings_cpu.jsonl")
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps({"stage": stage, "seconds": round(time.time() - t0, 1), "gpu_runtime": False, "machine": "laptop",
                            "cpu": cpu_name(), "cpus": os.cpu_count(), "physical": psutil.cpu_count(logical=False), "t": now(), **kw}) + "\n")


def gates_for_run(cfg):
    miss = []
    v = record(cfg, "verify"); s = record(cfg, "selftest"); p = record(cfg, "parity_local"); b = record(cfg, "benchmark")
    if not (v and v.get("pass")):
        miss.append("verify (PASS)")
    elif v.get("inputs") != _snapshot_inputs(cfg):
        miss.append("verify again: feature files changed since verification")
    if cfg.production and not (s and s.get("pass")):
        miss.append("selftest (PASS)")
    if not (p and p.get("pass")):
        miss.append("parity (PASS)")
    if not b:
        miss.append("benchmark")
    return miss


def run(cfg, workers=None, phases=("remaining", "final", "consolidate", "zip"), max_candidates=None, log=print):
    """The full remaining Day 3, resumable: rerun the same command after any stop, VS Code restart or Windows restart."""
    VT, CR, G = activate(cfg); P = cfg.P; out = P["out"]; FO = folders(cfg)
    miss = gates_for_run(cfg)
    if miss:
        raise RuntimeError("not verified yet: " + "; ".join(miss))
    if runner_alive(cfg):
        raise RuntimeError(f"another run is active (pid {record(cfg, 'run_state')['pid']}): use `status`, or `stop` first")
    import psutil
    B = record(cfg, "benchmark") or {}
    w = workers or B.get("recommended_workers") or 1
    pw = max([r.get("max_worker_rss_gb") or 0 for r in B.get("runs", [])] + [0]) or B.get("per_worker_gb_estimate", 3.5)
    av = psutil.virtual_memory().available / 2**30; need = w * pw + SAFE_FREE_GB + 0.5
    if need > av:
        w2 = max(1, int((av - SAFE_FREE_GB - 0.5) // pw))
        log(f"[run] {w} workers need about {need:.1f} GB but {av:.1f} GB are available: using {w2} (close programs for more)"); w = w2
    me = psutil.Process()
    state = {"pid": me.pid, "create_time": me.create_time(), "workers": w, "started": now(), "phase": "starting", "machine": cpu_name()}
    jdump(state, rec_path(cfg, "run_state")); _keep_awake(True)
    import threading
    stop_evt = threading.Event(); threading.Thread(target=_ram_watchdog, args=(cfg, stop_evt, log), daemon=True).start()
    try:
        if "remaining" in phases:
            state["phase"] = "remaining"; jdump(state, rec_path(cfg, "run_state")); t0 = time.time()
            made = CR.run_remaining(FO, out, approval_base=P["day3"], workers=w, threads=1, spec_path=cfg.spec_path, eligibility=cfg.eligibility,
                                    log=log, max_candidates=max_candidates, xcache=P["xcache"])
            _tick(cfg, "candidates_cpu", t0, made=made, workers=w)
            if CR.plan(out, CR.spec(cfg.spec_path))[0] is not None:
                log("[run] stopped before all candidates (max_candidates)"); state["phase"] = "stopped"; jdump(state, rec_path(cfg, "run_state"))
                return {"made": made}
        if "final" in phases:
            state["phase"] = "final"; jdump(state, rec_path(cfg, "run_state")); t0 = time.time(); n0 = len(os.listdir(os.path.join(out, "candidates")))
            sel = CR.run_final(FO, out, approval_base=P["day3"], v2_bundle=P["v2b"], workers=w, spec_path=cfg.spec_path,
                               eligibility=cfg.eligibility, log=log, xcache=P["xcache"], preflight_expected=cfg.preflight_expected)
            assert len(os.listdir(os.path.join(out, "candidates"))) == n0, "a candidate was added by VT.run: the plan was incomplete"
            _tick(cfg, "final_cpu", t0, workers=w); log(f"[run] chosen {sel.get('chosen', {}).get('name')}; G3 pass {sel['_G3_pass']}; G4 pass {sel['_G4_pass']}")
        if "consolidate" in phases:
            state["phase"] = "consolidate"; jdump(state, rec_path(cfg, "run_state")); t0 = time.time()
            from eval import v3_consolidate as CO
            from threadpoolctl import threadpool_limits
            with threadpool_limits(1):
                E = CR.build(FO, out, approval_base=P["day3"], eligibility=cfg.eligibility, log=log)
                TA = CO.threshold_audit(out, E); log(f"[run] threshold audit pass: {TA['pass']} {TA['problems'][:5]}")
                CO.day3(E, out, d2_gates=P["d2gates"] if os.path.isdir(P["d2gates"]) else None); del E
            _tick(cfg, "consolidate_cpu", t0, threshold_audit_pass=TA["pass"])
            print(open(os.path.join(out, "consolidated", "DAY3_METRICS.md"), encoding="utf-8").read())
        if "zip" in phases:
            make_zip(cfg, log)
        state["phase"] = "done"; state["finished"] = now(); jdump(state, rec_path(cfg, "run_state"))
        return {"ok": True}
    except BaseException as e:
        state["phase"] = "stopped" if isinstance(e, KeyboardInterrupt) else "failed"; state["error"] = repr(e)[:500]
        jdump(state, rec_path(cfg, "run_state")); raise
    finally:
        stop_evt.set(); _keep_awake(False)


def _ram_watchdog(cfg, stop_evt, log):
    """Guards against a RAM crash: below WATCH_CRIT_GB available for WATCH_HOLD_S, stop the workers and exit (saved units are written
    atomically and stay; at most the units in progress are lost). Resume with fewer workers: run --workers N."""
    import psutil
    low_s, warned = 0, 0.0
    while not stop_evt.wait(5):
        av = psutil.virtual_memory().available / 2**30
        low_s = low_s + 5 if av < WATCH_CRIT_GB else 0
        if av < WATCH_LOW_GB and time.time() - warned > 300:
            log(f"[ram] WARNING available RAM {av:.2f} GB: close other programs"); warned = time.time()
        if low_s >= WATCH_HOLD_S:
            R = record(cfg, "run_state") or {}
            log(f"[ram] available RAM below {WATCH_CRIT_GB} GB for {WATCH_HOLD_S} s: stopping the run to avoid a crash; saved units stay. "
                f"Resume with fewer workers (run --workers {max(1, (R.get('workers') or 2) - 1)})")
            for q in psutil.Process().children(recursive=True):
                try:
                    q.kill()
                except psutil.Error:
                    pass
            R.update(phase="stopped", error="RAM watchdog", stopped=now()); jdump(R, rec_path(cfg, "run_state"))
            _keep_awake(False); os._exit(3)


def stop(cfg, log=print):
    """Stop the runner started by `run` and its worker processes (only those): saved units stay; at most one unit per worker is lost."""
    import psutil
    R = record(cfg, "run_state")
    if not runner_alive(cfg):
        log("[stop] no active run"); return False
    p = psutil.Process(R["pid"]); kids = p.children(recursive=True)
    for q in kids + [p]:
        try:
            q.terminate()
        except psutil.Error:
            pass
    psutil.wait_procs(kids + [p], timeout=15)
    R["phase"] = "stopped"; R["stopped"] = now(); jdump(R, rec_path(cfg, "run_state"))
    log(f"[stop] stopped pid {R['pid']} and {len(kids)} worker(s); resume with the same `run` command")
    return True


# ------------------------------------------------------------------------------------------------------------ results zip
def make_zip(cfg, log=print):
    """day3_results.zip: the notebook cell-12 contents (JSON / tables only; no images, no identifiers) + the local records."""
    VT, CR, G = activate(cfg); P = cfg.P; D3, OUT = P["day3"], P["out"]
    print(VT.summary(OUT))
    pub = os.path.join(P["results"], "day3_public"); shutil.rmtree(pub, ignore_errors=True); os.makedirs(pub)
    cp = lambda s, d: shutil.copy(s, d) if os.path.exists(s) else None  # noqa: E731
    for f in ["timings.jsonl", "timings_cpu.jsonl", "extraction_smoke.json", "day2_shortfall_record.json", "v2_threshold_check.json"]:
        cp(os.path.join(D3, f), pub)
    for f in folders(cfg):
        n = os.path.basename(f)
        if not n.startswith("v2_"):
            cp(os.path.join(f, "run_info.json"), os.path.join(pub, f"run_info_{n}.json"))
    pf = jload(os.path.join(P["preflight"], "preflight.json"))
    jdump({k: v for k, v in pf.items() if k != "incomplete_images"} | {"incomplete_images_n": len(pf.get("incomplete_images", []))},
          os.path.join(pub, "preflight.json"))
    for f in ("protected_source_audit.json", "e1_prefit_confirmations.json"):
        cp(os.path.join(P["preflight"], f), pub)
    for q in glob.glob(os.path.join(OUT, "incidents", "*", "incident.json")):
        shutil.copy(q, os.path.join(pub, f"incident_{os.path.basename(os.path.dirname(q))}.json"))
    for f in ["DAY3_SUMMARY.md", "families.json", "selection.json", "probes.json", "threshold_audit.json", "cpu_progress.json", "cpu_calibration.json"]:
        cp(os.path.join(OUT, f), pub)
    for d in ("gates", "candidates", "cpu_parity", "cpu_parity_local", "consolidated"):
        if os.path.isdir(os.path.join(OUT, d)):
            shutil.copytree(os.path.join(OUT, d), os.path.join(pub, d))
    loc = os.path.join(pub, "local_run"); os.makedirs(loc)
    for n in ("env", "import", "verify", "selftest", "parity_local", "benchmark", "run_state"):
        r = record(cfg, n)
        if r is not None:
            if n == "verify":
                r = {k: v for k, v in r.items() if k != "inputs"}
            jdump(r, os.path.join(loc, n + ".json"))
    uf = unit_files(cfg)
    jdump({"colab": sorted(os.path.relpath(p, OUT).replace("\\", "/") for p, s in uf.items() if s == "colab"),
           "laptop": sorted(os.path.relpath(p, OUT).replace("\\", "/") for p, s in uf.items() if s == "laptop"),
           "pristine_colab_copy": jload(os.path.join(P["orig"], "colab_train_state.json")) if os.path.exists(os.path.join(P["orig"], "colab_train_state.json")) else None},
          os.path.join(loc, "unit_provenance.json"))
    z = os.path.join(P["results"], "day3_results")
    shutil.make_archive(z, "zip", pub)
    log(f"[zip] written {z}.zip ({os.path.getsize(z + '.zip') / 2**20:.1f} MB, sha256 {sha_file(z + '.zip')[:12]})")
    return z + ".zip"
