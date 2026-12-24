"""Fresh-environment test of V3_Day4_Census.ipynb (outside Colab): every code cell runs, in order, in ONE new isolated Python process
(python -I: no PYTHONPATH, no user site, no package on sys.path), against a synthetic My Drive that holds the REAL r2 package zip.
Checks: (1) before the notebook, `import v3guard` fails exactly as reported on Colab; (2) the notebook extracts + verifies the package,
the guard refuses pilot / held-out / sealed paths, the census and the zip complete; (3) a second run reuses the verified extraction;
(4) a corrupted package zip is refused. The Drive mount is replaced by AAWF_TEST_DRIVE (the only test hook)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__)); V3 = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(V3, "laptop", "day4_local"))
import build_v3_day4_census as B  # noqa: E402
import test_d4local as T  # noqa: E402

DRIVER = r'''
import json, sys, os
try:
    import v3guard
    print("PRECHECK FAIL: v3guard importable before the notebook"); sys.exit(2)
except ModuleNotFoundError as e:
    print("PRECHECK reproduces the Colab error:", e)
nb = json.load(open(sys.argv[1], encoding="utf-8")); ns = {"__name__": "__main__"}
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"]); print(f"--- cell {i}: {src.splitlines()[0]}", flush=True)
    exec(compile(src, f"cell{i}", "exec"), ns)
print("NOTEBOOK COMPLETED")
'''


def run_nb(nb, drive, dest, tmp):
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env.update({"AAWF_TEST_DRIVE": drive, "AAWF_TEST_DEST": dest, "TEMP": tmp, "TMP": tmp})
    drv = os.path.join(tmp, "driver.py"); open(drv, "w").write(DRIVER)
    return subprocess.run([sys.executable, "-I", drv, nb], capture_output=True, text=True, env=env, cwd=tmp)


def main():
    t0 = time.time(); nb, sha = B.build()
    root = os.path.join(os.environ.get("TEMP", tempfile.gettempdir()), "aawf_nb_test")
    if os.path.exists(root):
        shutil.rmtree(root)
    os.makedirs(root); drive = T.build(root)
    pkg = os.path.join(V3, "colab", "dist", "indicator_v3_package_d3cpu_r2.zip")
    shutil.copy(pkg, os.path.join(drive, "AAWF_indicator_v3", "indicator_v3_package_d3cpu_r2.zip"))
    dest = os.path.join(root, "content", "v3"); os.makedirs(os.path.dirname(dest))
    r = run_nb(nb, drive, dest, root); print(r.stdout[-3500:], r.stderr[-2500:])
    assert r.returncode == 0 and "PRECHECK reproduces" in r.stdout and "NOTEBOOK COMPLETED" in r.stdout and "zip OK" in r.stdout
    assert "extracted and verified" in r.stdout
    r2 = run_nb(nb, drive, dest, root); assert r2.returncode == 0 and "reusing verified extraction" in r2.stdout, r2.stdout[-1500:] + r2.stderr[-1500:]
    print("PASS second run reuses the verified package")
    z = os.path.join(drive, "AAWF_indicator_v3", "indicator_v3_package_d3cpu_r2.zip"); raw = open(z, "rb").read()
    open(z, "wb").write(raw[:-1000] + b"\0" * 1000); shutil.rmtree(dest)
    r3 = run_nb(nb, drive, dest, root); assert r3.returncode != 0 and "wrong package" in (r3.stdout + r3.stderr), r3.stdout[-800:] + r3.stderr[-800:]
    print("PASS corrupted package refused")
    shutil.rmtree(root)
    print(f"ALL PASSED ({time.time() - t0:.0f} s); embedded census sha {sha[:12]}")


if __name__ == "__main__":
    main()
