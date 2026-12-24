"""Builds colab/V3_Day5_Transfer.ipynb (from the Day-4 builder pattern): a standalone CPU-runtime notebook that mounts Drive, verifies + extracts the r2 package, checks
the imports and the access guard, writes the embedded census script (sha256-checked) and runs the census and the transfer zip.
The census script is embedded from laptop/day4_local/colab_day4_census.py, so only the notebook needs uploading.
Test hooks (never set on Colab): AAWF_TEST_DRIVE = a fake My Drive root (skips the mount), AAWF_TEST_DEST = package extraction folder."""
from __future__ import annotations

import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__)); V3 = os.path.dirname(HERE)
SRC = os.path.join(V3, "laptop", "day5_local", "colab_day5_transfer.py")
OUT = os.path.join(HERE, "V3_Day5_Transfer.ipynb")


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


def build():
    src = open(SRC, encoding="utf-8").read(); sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
    cells = [
        md("""
# AAWF V3, Day 5: calibration + dev_eval photo images to the laptop (**CPU runtime**, no GPU)
Reads (never writes) the V3 store, the V2 traindev images and the V1 train/dev images: only the CLEAN photo originals of
calibration-role and dev_eval-role groups (approved Day-5 spec 1.1). Images already transferred on Day 4 are skipped. Degraded
versions are not transferred (the laptop re-creates and checks them). Writes only `MyDrive/AAWF_indicator_v3/local_transfer/`:
`day5_transfer_census.json`, `day5_transfer_manifest.json`, `aawf_day5_images.zip`.

* **Before running:** `indicator_v3_package_d3cpu_r2.zip` in `MyDrive/AAWF_indicator_v3/` (there since Day 3).
* **Runtime:** Runtime > Change runtime type > **CPU**, then **Runtime > Run all**.
* **Guards:** every path passes `v3guard`; V1 held-out-split rows never enter (E1); every file is sha256-checked against the Day-3
  indexes. No training, no generation, no feature extraction, no pilot.
"""),
        code("""
# 1. Runtime: CPU only
import os, sys, shutil, json, time, hashlib, subprocess
try:
    import torch; gpu = torch.cuda.is_available()
except ImportError:
    gpu = False
assert not gpu, 'A GPU runtime is attached: switch to Runtime > Change runtime type > CPU (no compute units needed)'
import psutil; vm = psutil.virtual_memory()
print(f'Python {sys.version.split()[0]} | CPUs {os.cpu_count()} | RAM {vm.total / 2**30:.1f} GB | /content free {shutil.disk_usage("/").free / 2**30:.0f} GB | GPU: none (correct)')
"""),
        code("""
# 2. Google Drive
TEST_DRIVE = os.environ.get('AAWF_TEST_DRIVE')
if TEST_DRIVE:
    DRIVE = TEST_DRIVE; print('test mode: fake My Drive', DRIVE)
else:
    from google.colab import drive
    drive.mount('/content/drive'); DRIVE = '/content/drive/MyDrive'
V3BASE = f'{DRIVE}/AAWF_indicator_v3'
for p in (V3BASE, f'{V3BASE}/day2_dev/store', f'{V3BASE}/day3/features/v3_dev/index.jsonl', f'{DRIVE}/AAWF_indicator_v2/features/v1_250src/index.jsonl',
          f'{DRIVE}/AAWF_indicator_v2/features/traindev_v1/index.jsonl', f'{DRIVE}/AAWF_indicator_v2/traindev_v1/traindev', f'{DRIVE}/AAWF_indicator_v1/devgen'):
    assert os.path.exists(p), f'missing on Drive: {p}'
print('Drive inputs present')
"""),
        code("""
# 3. V3 package: verify (archive + every member) and extract all-or-nothing to /content/v3
import zipfile, io
PKG_ZIP = f'{V3BASE}/indicator_v3_package_d3cpu_r2.zip'; PKG_SHA = '9cb2963fed875d90abe388beece49f2b6b8f5ced1d0070241a616a96a18f7448'
DEST = os.environ.get('AAWF_TEST_DEST') or '/content/v3'; MARK = '.extract_complete.json'
assert os.path.isfile(PKG_ZIP), f'upload indicator_v3_package_d3cpu_r2.zip to {V3BASE}/ (laptop: indicator_v3/colab/dist/)'
raw = open(PKG_ZIP, 'rb').read(); got = hashlib.sha256(raw).hexdigest(); print('package sha256', got)
assert got == PKG_SHA, 'wrong package file: re-upload indicator_v3_package_d3cpu_r2.zip'
zf = zipfile.ZipFile(io.BytesIO(raw)); info = json.loads(zf.read('package_info.json'))
for n, h in info['files'].items():
    assert hashlib.sha256(zf.read(n)).hexdigest() == h, f'package member {n} corrupt'
def ok_tree(root):
    try:
        assert json.load(open(os.path.join(root, MARK)))['package_sha256'] == PKG_SHA
    except Exception:
        return False
    return all(os.path.isfile(os.path.join(root, n)) and hashlib.sha256(open(os.path.join(root, n), 'rb').read()).hexdigest() == h for n, h in info['files'].items())
if ok_tree(DEST):
    print('reusing verified extraction', DEST)
else:
    for p in (DEST, DEST + '.partial'):
        if os.path.exists(p): shutil.rmtree(p)
    zf.extractall(DEST + '.partial')
    json.dump({'package_sha256': PKG_SHA, 'at': time.strftime('%Y-%m-%dT%H:%M:%S')}, open(os.path.join(DEST + '.partial', MARK), 'w'))
    assert ok_tree(DEST + '.partial'), 'extraction incomplete: rerun this cell'
    os.rename(DEST + '.partial', DEST); print('extracted and verified', len(info['files']), 'files ->', DEST)
"""),
        code("""
# 4. Import path + module and guard checks
for k in [k for k in sys.modules if k.split('.')[0] in ('v3guard', 'v3data', 'processing', 'eval', 'features', 'global_head')]:
    del sys.modules[k]
while DEST in sys.path: sys.path.remove(DEST)
sys.path.insert(0, DEST)
import numpy, PIL, v3guard, v3data
from processing.normalise import normalise
from eval.families import unseen_family
assert os.path.dirname(os.path.abspath(v3guard.__file__)) == os.path.abspath(DEST), f'v3guard imported from {v3guard.__file__}, not the verified package'
for bad in (f'{DRIVE}/AAWF_indicator_v3/day2_pilot/v3_pilot_sealed/x.png', f'{DRIVE}/AAWF_indicator_v1/devgen/images/heldout/x.png',
            f'{DRIVE}/v2_final_results/sealed_v2/x'):
    try:
        v3guard.check(bad); raise AssertionError(f'guard did NOT refuse {bad}')
    except PermissionError:
        pass
v3guard.check(f'{V3BASE}/day2_dev/store'); v3guard.check(f'{DRIVE}/AAWF_indicator_v1/devgen/images/train')
print('imports OK from', DEST, '| guard refuses pilot / held-out / sealed paths and allows the development store | role_of works:', v3data.role_of('oi:check') in ('train', 'calibration', 'dev_eval'))
"""),
        code(f"""
# 5. Transfer script (embedded; sha256-checked), written to /content
CENSUS_SRC = {json.dumps(src)}
CENSUS_SHA = '{sha}'
assert hashlib.sha256(CENSUS_SRC.encode('utf-8')).hexdigest() == CENSUS_SHA, 'embedded transfer script altered'
SCRIPT = os.path.join(os.path.dirname(DEST), 'colab_day5_transfer.py'); open(SCRIPT, 'w', encoding='utf-8').write(CENSUS_SRC)
print('transfer script', SCRIPT, CENSUS_SHA[:12])
"""),
        code("""
# 6. Sizes: how many images and GB will be transferred (a few minutes); nothing is copied yet
def run(*extra):
    p = subprocess.run([sys.executable, SCRIPT, '--drive', DRIVE, '--pkg', DEST, *extra], capture_output=True, text=True)
    print(p.stdout[-4000:]); print(p.stderr[-4000:])
    assert p.returncode == 0, 'transfer script failed: send the output above'
run()
C = json.load(open(f'{V3BASE}/local_transfer/day5_transfer_census.json'))
print(json.dumps({k: v for k, v in C.items() if k != 'format'}, indent=1))
print(f"transfer size {C['transfer_bytes'] / 2**30:.2f} GB; the laptop needs about twice this free on D: during import")
"""),
        code("""
# 7. Transfer zip: sha256 of every file checked against the Day-3 indexes, then one uncompressed zip on Drive
run('--zip')
Z = f'{V3BASE}/local_transfer/aawf_day5_images.zip'
with zipfile.ZipFile(Z) as z:
    man = json.loads(z.read('day5_transfer_manifest.json'))
    assert not man['index_sha_mismatch'] and len(man['files']) == C['to_transfer'], 'zip incomplete or sha mismatch'
    assert set(man['files']) <= set(z.namelist())
h = hashlib.sha256()
with open(Z, 'rb') as f:
    for b in iter(lambda: f.read(1 << 22), b''): h.update(b)
print(f"zip OK: {len(man['files'])} files, {os.path.getsize(Z) / 2**30:.2f} GB, sha256 {h.hexdigest()}")
print('Download to the laptop (D:\\\\AAWF_transfer\\\\):', Z)
"""),
    ]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}, "colab": {"provenance": []}, "accelerator": "None"},
          "nbformat": 4, "nbformat_minor": 5}
    json.dump(nb, open(OUT, "w", encoding="utf-8"), indent=1)
    print(f"{OUT} written; embedded census script sha256 {sha}")
    return OUT, sha


if __name__ == "__main__":
    build()
