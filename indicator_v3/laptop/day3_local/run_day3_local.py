"""V3 Day 3, local Windows CPU run (= V3_Day3_CPU_Resume_r2 without Colab). See LOCAL_DAY3_GUIDE.md.

    python run_day3_local.py env | space [--plan F] | setup | import --zip F | import --drive-root D | verify | selftest | parity | benchmark
                             | run | status [--watch 60] | stop | zip

Order: env -> setup -> import -> verify -> selftest -> parity -> benchmark -> run. `run` refuses until verify, selftest and parity
have passed and the benchmark exists. `run` is resumable: after Ctrl+C, `stop`, closing VS Code or restarting Windows, run it again."""
from __future__ import annotations

import os
import sys

# Every process (also each spawned worker, which re-imports this file as __mp_main__): no GPU, and opt out of Windows power
# throttling (EcoQoS), which would otherwise move a minimised/background run onto efficiency cores.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
# temporary files of this run and its workers go to the local root (D:), never to C:
_LOCAL = os.environ.get("AAWF_D3_LOCAL") or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "local_day3")
_TMP = os.path.join(_LOCAL, "tmp")
try:
    os.makedirs(_TMP, exist_ok=True)
    for _k in ("TEMP", "TMP", "TMPDIR", "JOBLIB_TEMP_FOLDER"):
        os.environ[_k] = _TMP
except OSError:
    pass
try:
    import ctypes

    class _PT(ctypes.Structure):
        _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]
    _s = _PT(1, 1, 0)                                    # PROCESS_POWER_THROTTLING_EXECUTION_SPEED controlled, state off
    ctypes.windll.kernel32.SetProcessInformation(ctypes.windll.kernel32.GetCurrentProcess(), 4, ctypes.byref(_s), ctypes.sizeof(_s))
except Exception:  # noqa: BLE001
    pass


def main():
    if not sys.flags.utf8_mode:                          # UTF-8 mode for this process and every worker (JSON / Markdown I/O)
        import signal
        import subprocess
        os.environ["PYTHONUTF8"] = "1"
        signal.signal(signal.SIGINT, signal.SIG_IGN)     # Ctrl+C goes to the child (same console), which stops cleanly
        sys.exit(subprocess.call([sys.executable, "-X", "utf8", os.path.abspath(__file__), *sys.argv[1:]]))
    import argparse
    import time
    import d3local as D
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["env", "space", "setup", "import", "verify", "selftest", "parity", "benchmark", "run", "status", "stop", "zip"])
    ap.add_argument("--local", help="local root (default indicator_v3\\local_day3)")
    ap.add_argument("--zip", dest="zip_path", help="import: aawf_day3_local_transfer.zip downloaded from Drive")
    ap.add_argument("--drive-root", help="import: a 'My Drive' folder (Google Drive for desktop, e.g. 'G:\\My Drive')")
    ap.add_argument("--manifest", help="import: transfer_manifest.json (if not next to the Drive files)")
    ap.add_argument("--plan", help="space: transfer_plan.json or transfer_manifest.json downloaded from Drive (exact sizes)")
    ap.add_argument("--workers", help="benchmark: list to test, default 1..(physical cores - 1), e.g. 1,2,3 | run: worker count (default: benchmark's recommendation)")
    ap.add_argument("--phase", default="all", choices=["all", "remaining", "final", "consolidate", "zip"])
    ap.add_argument("--max-candidates", type=int, help="run: stop after N new candidates (trial)")
    ap.add_argument("--watch", type=int, help="status: refresh every N seconds (Ctrl+C to leave; the run continues)")
    ap.add_argument("--quick-hash", action="store_true", help="verify: sizes only for manifest files (sha256 is the default)")
    a = ap.parse_args()
    cfg = D.Cfg(local=a.local) if a.local else D.Cfg()
    os.makedirs(cfg.P["logs"], exist_ok=True)
    log = D.Log(os.path.join(cfg.P["logs"], f"{a.cmd}_{time.strftime('%Y%m%d')}.log"))
    if a.cmd == "env":
        r = D.env_report(cfg, log); sys.exit(0 if all(r["checks"].values()) else 1)
    if a.cmd == "space":
        r = D.space(cfg, a.plan, log); sys.exit(0 if r["ok"] else 1)
    if a.cmd == "setup":
        log(D.setup_pkg(cfg, log)); return
    if a.cmd == "import":
        D.import_files(cfg, zip_path=a.zip_path, drive_root=a.drive_root, manifest=a.manifest, log=log); return
    if a.cmd == "verify":
        sys.exit(0 if D.verify(cfg, log, full_hash=not a.quick_hash)["pass"] else 1)
    if a.cmd == "selftest":
        sys.exit(0 if D.selftest(cfg, log)["pass"] else 1)
    if a.cmd == "parity":
        D.parity(cfg, log); return
    if a.cmd == "benchmark":
        import psutil
        wl = tuple(int(x) for x in a.workers.split(",")) if a.workers else tuple(range(1, max(2, (psutil.cpu_count(logical=False) or 2))))
        D.benchmark(cfg, wl, log=log); return
    if a.cmd == "run":
        ph = ("remaining", "final", "consolidate", "zip") if a.phase == "all" else (a.phase,)
        D.run(cfg, workers=int(a.workers) if a.workers else None, phases=ph, max_candidates=a.max_candidates, log=log); return
    if a.cmd == "status":
        while True:
            if a.watch:
                os.system("cls")
            D.status(cfg, D.Log())
            if not a.watch:
                return
            try:
                time.sleep(a.watch)
            except KeyboardInterrupt:
                return
    if a.cmd == "stop":
        D.stop(cfg, log); return
    if a.cmd == "zip":
        D.make_zip(cfg, log); return


if __name__ == "__main__":
    main()
