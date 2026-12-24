"""V3 Day 4 on the laptop (Windows CPU). Every step is resumable; rerun the same command after any stop.

  import --zip D:\\AAWF_transfer\\aawf_day4_images.zip     verify sha256 + extract (no fit)
  census                                                 sizes, download / storage, centre-square quantification (no image read)
  bench                                                  real-data timing of the 4 candidates + comparator, CPU-hour estimate (nothing stored)
  --- the owner approves config/v3_day4_spec.json (sha256 in config/approvals_v3.json); the steps below refuse before that ---
  extract [--roles train] [--cands s224,s448,b224,b448,v2cmp]
  status [--watch 60]
  evaluate [--cands ...]  select  final  heatmaps  report  zip
  all                                                    extract -> evaluate -> select -> final -> heatmaps -> report -> zip"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
_L = os.environ.get("AAWF_D4_LOCAL") or os.path.join(os.path.dirname(os.path.dirname(HERE)), "local_day4")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.makedirs(os.path.join(_L, "tmp"), exist_ok=True)
for _k in ("TEMP", "TMP", "TMPDIR", "JOBLIB_TEMP_FOLDER"):
    os.environ[_k] = os.path.join(_L, "tmp")
os.environ.setdefault("HF_HUB_CACHE", os.path.join(_L, "hf"))
try:                                                    # Windows: no EcoQoS throttling of this process
    import ctypes

    class _PT(ctypes.Structure):
        _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]
    _s = _PT(1, 1, 0); ctypes.windll.kernel32.SetProcessInformation(ctypes.windll.kernel32.GetCurrentProcess(), 4, ctypes.byref(_s), ctypes.sizeof(_s))
except Exception:  # noqa: BLE001
    pass
sys.path.insert(0, HERE)
import d4local as D  # noqa: E402


def main():
    if sys.flags.utf8_mode == 0 and os.environ.get("AAWF_NO_REEXEC") != "1":
        os.environ["PYTHONUTF8"] = "1"
        sys.exit(subprocess.call([sys.executable, "-X", "utf8", *sys.argv]))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["import", "census", "bench", "extract", "status", "evaluate", "select", "final", "heatmaps", "report", "zip", "all", "v2deployed", "migrate"])
    ap.add_argument("--zip"); ap.add_argument("--roles", default="train"); ap.add_argument("--cands", default="s224,s448,b224,b448,v2cmp")
    ap.add_argument("--threads", type=int, default=None); ap.add_argument("--watch", type=int, default=0); ap.add_argument("--n", type=int, default=8); ap.add_argument("--max-images", type=int, default=None)
    a = ap.parse_args()
    import psutil
    cfg = D.Cfg(threads=a.threads or psutil.cpu_count(logical=True) or 4)   # thread count is bitwise value-identical (opt_runtime.json)
    log = D.Log(os.path.join(cfg.P["logs"], f"{a.cmd}_{time.strftime('%Y%m%d')}.log"))
    roles = tuple(a.roles.split(",")); cands = tuple(a.cands.split(","))
    if a.cmd == "import":
        D.import_zip(cfg, a.zip, log); D.census_report(cfg, log)
    elif a.cmd == "census":
        D.census_report(cfg, log)
    elif a.cmd == "bench":
        D.bench(cfg, a.n, log)
    elif a.cmd == "status":
        while True:
            s = D.status(cfg, roles, cands)
            log(f"[status] VERIFIED features per set {s['verified_per_feature_set']} of {s['images']} images "
                f"({'COMPLETE' if s['complete'] else 'incomplete'}; {s['percent_verified_work']} % of the work); "
                f"V1 ai_regenerated images outside the Day-4 set: {s['excluded_v1_ai_regenerated']}")
            if not a.watch or s["complete"]:
                break
            time.sleep(a.watch)
    elif a.cmd in ("extract", "all"):
        D.migrate_keys(cfg, log); D.extract(cfg, roles, cands, log, max_images=a.max_images)
        if a.cmd == "all":
            D._keep_awake(True)                     # keep the laptop awake through G5 fitting too (extract() releases it when it ends)
            for c in cands:
                D.evaluate(cfg, c, log)
            D.deployed_v2_local(cfg, log); D.select(cfg, log); D.fit_final(cfg, log); D.heatmaps(cfg, log=log); D.report(cfg, log); D.make_zip(cfg, log)
    elif a.cmd == "evaluate":
        for c in cands:
            D.evaluate(cfg, c, log)
    else:
        {"migrate": D.migrate_keys, "v2deployed": D.deployed_v2_local, "select": D.select, "final": D.fit_final, "heatmaps": D.heatmaps, "report": D.report, "zip": D.make_zip}[a.cmd](cfg, log=log)


if __name__ == "__main__":
    main()
