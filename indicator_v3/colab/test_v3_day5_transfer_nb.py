"""Fresh-environment test of V3_Day5_Transfer.ipynb (isolated python -I, synthetic My Drive with the REAL r2 package zip).
Checks: imports fail before the notebook; the notebook verifies the package, the guard, sizes and the zip; only calibration / dev_eval
clean photo images are transferred; Day-4 images are skipped; the V1 held-out row never enters; a corrupted package is refused."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__)); V3 = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(V3, "laptop", "day4_local")); sys.path.insert(0, HERE)
import build_v3_day5_transfer as B  # noqa: E402
import test_d4local as T  # noqa: E402
from test_v3_day4_census_nb import run_nb  # noqa: E402


def main():
    t0 = time.time(); nb, sha = B.build()
    root = os.path.join(os.environ.get("TEMP", tempfile.gettempdir()), "aawf_nb5_test")
    if os.path.exists(root):
        shutil.rmtree(root)
    os.makedirs(root); drive = T.build(root)
    sys.path.insert(0, os.path.join(V3, "local_day3", "pkg")); import v3data
    # V2 traindev: 6 clean photo rows + their degraded rows + one graphic row
    base = os.path.join(drive, "AAWF_indicator_v2", "traindev_v1", "traindev"); idx = []
    for j in range(6):
        g = f"cf_syn{j}"; b = os.urandom(2000) + bytes([j]); rel = f"cf_real/{g}.png"
        p = os.path.join(base, *rel.split("/")); os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "wb").write(b)
        for c in ("clean", "jpeg60"):
            idx.append({"cell": "cf_real", "group": g, "condition": c, "domain": "photo", "file": rel, "sha256": hashlib.sha256(b).hexdigest()})
    idx.append({"cell": "G", "group": "g_syn", "condition": "clean", "domain": "graphic", "file": "G/x.png", "sha256": "0"})
    p = os.path.join(drive, "AAWF_indicator_v2", "features", "traindev_v1", "index.jsonl"); os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "w").write("\n".join(json.dumps(r) for r in idx) + "\n")
    want_v2 = {r["sha256"] for r in idx if r["condition"] == "clean" and r["domain"] == "photo" and v3data.role_of(r["group"]) in ("calibration", "dev_eval")}
    # Day-4 manifest: one V3 calibration image already on the laptop
    v3i = [json.loads(l) for l in open(os.path.join(drive, "AAWF_indicator_v3", "day3", "features", "v3_dev", "index.jsonl"))]
    cal = [r for r in v3i if r["condition"] == "clean" and r["role"] in ("calibration", "dev_eval")]
    lt = os.path.join(drive, "AAWF_indicator_v3", "local_transfer"); os.makedirs(lt, exist_ok=True)
    json.dump({"files": {"v3/" + cal[0]["file"]: {"sha256": cal[0]["sha256"], "size": 1}}}, open(os.path.join(lt, "day4_transfer_manifest.json"), "w"))
    shutil.copy(os.path.join(V3, "colab", "dist", "indicator_v3_package_d3cpu_r2.zip"), os.path.join(drive, "AAWF_indicator_v3"))
    dest = os.path.join(root, "content", "v3"); os.makedirs(os.path.dirname(dest))
    r = run_nb(nb, drive, dest, root); print(r.stdout[-2500:], r.stderr[-2000:])
    assert r.returncode == 0 and "PRECHECK reproduces" in r.stdout and "NOTEBOOK COMPLETED" in r.stdout and "zip OK" in r.stdout
    with zipfile.ZipFile(os.path.join(lt, "aawf_day5_images.zip")) as z:
        man = json.loads(z.read("day5_transfer_manifest.json"))
    shas = {m["sha256"] for m in man["files"].values()}; names = list(man["files"])
    assert cal[0]["sha256"] not in shas, "a Day-4 image was transferred again"
    assert want_v2 <= shas and not any("heldout" in n for n in names) and not any(n.startswith("v2td/G/") for n in names)
    roles = set()
    for rr in v3i:
        if rr["sha256"] in shas:
            roles.add(rr["role"])
    assert roles <= {"calibration", "dev_eval"}, roles
    print(f"PASS transferred {len(names)} files: calibration/dev_eval only, Day-4 image skipped, V2 photo rows in, graphic and held-out out")
    z = os.path.join(drive, "AAWF_indicator_v3", "indicator_v3_package_d3cpu_r2.zip"); raw = open(z, "rb").read()
    open(z, "wb").write(raw[:-1000] + b"\0" * 1000); shutil.rmtree(dest)
    r3 = run_nb(nb, drive, dest, root); assert r3.returncode != 0 and "wrong package" in (r3.stdout + r3.stderr)
    print("PASS corrupted package refused"); shutil.rmtree(root)
    print(f"ALL PASSED ({time.time() - t0:.0f} s); embedded transfer script sha {sha[:12]}")


if __name__ == "__main__":
    main()
