"""V3 Day 5 on this laptop (CPU only; approved spec config/v3_day5_spec.json 1.1).

  import --zip D:\\AAWF_transfer\\aawf_day5_images.zip   verify + extract the Colab Day-5 transfer (checks free space first)
  prepare      rows table, global head refit + scores, condition parity precheck, real-data benchmark
  verify       identity / persistence check: unique unit names; scores 2 calibration images and confirms the verified count rises
  stageA       local scores of every clean calibration + dev_eval row, then fusion / thresholds / isotonic / partial-vs-full (calibration only)
  stageB       local scores of the degraded dev_eval negatives (needs the parity precheck PASS), then G6, report, zip
  run          stageA then stageB (the overnight command)
  status [--watch 120]   verified units per stage
Every step resumes after a stop: rerun the same command."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__)); V3 = os.path.dirname(os.path.dirname(HERE))
os.environ.setdefault("HF_HUB_CACHE", os.path.join(V3, "local_day4", "hf"))
_T = os.path.join(V3, "local_day5", "tmp"); os.makedirs(_T, exist_ok=True); os.environ["TEMP"] = os.environ["TMP"] = _T
sys.path.insert(0, HERE)
import d5local as D  # noqa: E402


def main():
    if sys.flags.utf8_mode == 0 and os.environ.get("AAWF_NO_REEXEC") != "1":
        os.environ["PYTHONUTF8"] = "1"; sys.exit(subprocess.call([sys.executable, "-X", "utf8", *sys.argv]))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["import", "prepare", "verify", "stageA", "stageB", "run", "status", "parity", "bench", "fuse", "g6", "report", "zip"])
    ap.add_argument("--zip"); ap.add_argument("--watch", type=int, default=0); ap.add_argument("--threads", type=int, default=None)
    a = ap.parse_args()
    import psutil
    cfg = D.Cfg(threads=a.threads or psutil.cpu_count(logical=True) or 4)
    log = D.D4.Log(os.path.join(cfg.P["logs"], f"{a.cmd}_{time.strftime('%Y%m%d')}.log"))
    if a.cmd == "import":
        D.import_zip(cfg, a.zip, log)
    elif a.cmd == "prepare":
        D.require_approval(cfg); D.rows(cfg, log); D.global_fit(cfg, log); D.parity(cfg, log); D.bench(cfg, log=log)
    elif a.cmd == "verify":
        verify(cfg, log)
    elif a.cmd in ("stageA", "run"):
        D.score(cfg, "A", log); D.fuse(cfg, log)
    if a.cmd in ("stageB", "run"):
        P = D.jload(os.path.join(cfg.P["logs"], "parity_precheck.json"))
        if not P.get("pass"):
            raise SystemExit(f"condition parity precheck has not passed (failing {P.get('failing')}): stage B waits; send parity_precheck.json")
        D.require_fusion(cfg); D.require_g6_coverage(D.rows(cfg, log))      # fail now, not after the long stage B run
        D.score(cfg, "B", log); D.g6(cfg, log); D.report(cfg, log); D.make_zip(cfg, log)
    elif a.cmd == "status":
        while True:
            s = D.status(cfg); log("[status] " + "; ".join(f"stage {k}: {v['verified']}/{v['units']} verified ({v['percent']} %)" for k, v in s.items()))
            if not a.watch or all(v["complete"] for v in s.values()):
                break
            time.sleep(a.watch)
    elif a.cmd in ("parity", "bench", "fuse", "g6", "report", "zip"):
        {"parity": D.parity, "bench": D.bench, "fuse": D.fuse, "g6": D.g6, "report": D.report, "zip": D.make_zip}[a.cmd](cfg, log=log)


def verify(cfg, log):
    """Owner safeguard 5: unique identifiers, persistence and completeness accounting, on real data, before the full run."""
    D.require_approval(cfg); R = D.rows(cfg, log); bad = []
    for st in ("A", "B"):
        U = D.units(cfg, st, R); paths = {D.unit_path(cfg, *u).lower() for u in U}
        if len(paths) != len(U):
            bad.append(f"stage {st}: {len(U) - len(paths)} units share a file name")
        log(f"[verify] stage {st}: {len(U)} units, {len(paths)} distinct file names (case-insensitive)")
    if bad:
        raise SystemExit(f"identity check failed: {bad}")
    before = D.status(cfg, ("A",))["A"]["verified"]
    D.score(cfg, "A", log, max_images=2, roles=("calibration",), only_available=True)
    after = D.status(cfg, ("A",))["A"]["verified"]
    log(f"[verify] stage A verified units {before} -> {after} (2 calibration images)")
    if after <= before:
        raise SystemExit("verified count did not increase: stop")
    D.jdump({"at": D.now(), "units_unique": True, "verified_before": before, "verified_after": after}, os.path.join(cfg.P["logs"], "verify.json"))


if __name__ == "__main__":
    main()
