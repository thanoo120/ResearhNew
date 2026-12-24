"""Build the V3 Colab package (colab/dist/indicator_v3_package.zip) and the notebooks pinned to its sha256.

The package holds the V3 code + config (including the byte-exact V2 copies listed in V2_REUSE.json). package_info.json records the
sha256 of every member. Notebooks refuse any other zip. Never includes data, results, laptop exclusion lists or anything V2-sealed.
    ..\\.venv\\Scripts\\python.exe colab\\build_v3_package.py
"""
import hashlib
import io
import json
import os
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__)); V3 = os.path.dirname(HERE); DIST = os.path.join(HERE, "dist")
INCLUDE_DIRS = ["processing", "features", "global_head", "local_det", "fusion", "eval", "diag", "tools", "vendor_v1"]
INCLUDE_FILES = ["v3guard.py", "tests_v3_day1.py", "V2_REUSE.json", "PROTOCOL_V3_DEV.md", "config/v3_dev_criteria.json", "config/v3_pilot_design.json",
                 "v3data.py", "v2data.py", "v1_datagen.py", "tests_v3_day2.py", "config/v3_dataset_rules.json", "config/approvals_v3.json",
                 "config/v2_test_exclusions.json", "tests_v3_day3.py", "config/v3_day3_spec.json", "config/v3_criteria_amendment_A1.json",
                 "config/v3_eligibility_amendment_E1.json"]
EXCLUDE = ("__pycache__", ".pyc", "tests_v3_day1_results.json", "tests_v3_day2_results.json", "v2_sealed_exclusions.json", "v3_pilot_exclusions.json",
           "safe_find_repo_verification", "tests_v3_day3_results.json", "tests_v3_day3_fast_results.json")
sha = lambda b: hashlib.sha256(b).hexdigest()
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}
code = lambda s: {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


def members():
    out = list(INCLUDE_FILES)
    for d in INCLUDE_DIRS:
        for r, _, fs in os.walk(os.path.join(V3, d)):
            out += [os.path.relpath(os.path.join(r, f), V3).replace("\\", "/") for f in fs if f.endswith((".py", ".json")) and not any(x in os.path.join(r, f) for x in EXCLUDE)]
    return sorted(set(out))


PACKAGE_CELL = r'''
# 2. Package: upload indicator_v3_package.zip to MyDrive/AAWF_indicator_v3/ first. Verified all-or-nothing extraction to /content/v3.
import zipfile, sys, hashlib, json, io, os, shutil, time
V3BASE = '/content/drive/MyDrive/AAWF_indicator_v3'; PKG = f'{V3BASE}/indicator_v3_package.zip'
DEST = '/content/v3'; STAGE = DEST + '.partial'; MARK = '.extract_complete.json'; EXPECTED_SHA = '@@SHA@@'
raw = open(PKG, 'rb').read(); pkg_sha = hashlib.sha256(raw).hexdigest(); print('package sha256', pkg_sha)
assert pkg_sha == EXPECTED_SHA, f'wrong package: expected {EXPECTED_SHA} (re-upload indicator_v3_package.zip)'
zf = zipfile.ZipFile(io.BytesIO(raw)); assert zf.testzip() is None
info = json.loads(zf.read('package_info.json')); names = sorted(info['files'])
for n in names: assert hashlib.sha256(zf.read(n)).hexdigest() == info['files'][n], n
def ok_tree(root):
    try: assert json.load(open(os.path.join(root, MARK)))['package_sha256'] == pkg_sha
    except Exception: return False
    return all(os.path.isfile(os.path.join(root, n)) and hashlib.sha256(open(os.path.join(root, n), 'rb').read()).hexdigest() == info['files'][n] for n in names)
if not ok_tree(DEST):
    for p in (DEST, STAGE):
        if os.path.exists(p): shutil.rmtree(p)
    zf.extractall(STAGE)
    json.dump({'package_sha256': pkg_sha, 'at': time.strftime('%Y-%m-%dT%H:%M:%S')}, open(os.path.join(STAGE, MARK), 'w'))
    assert ok_tree(STAGE), 'extraction incomplete'; os.rename(STAGE, DEST); print('extracted (verified)', len(names), 'files')
else:
    print('reused (verified)', len(names), 'files')
for k in [k for k in sys.modules if k.split('.')[0] in ('processing', 'features', 'global_head', 'local_det', 'fusion', 'eval', 'diag', 'tools', 'v3guard',
                                                          'v3data', 'v2data', 'v1_datagen', 'v1adm')]:
    del sys.modules[k]
while DEST in sys.path: sys.path.remove(DEST)
sys.path.insert(0, DEST); os.chdir(DEST)
'''

DAY1 = [
    md("""
# AAWF V3, Day 1: reusable-feature verification and V2 photo-failure diagnosis (CPU runtime; no GPU needed)
Reads ONLY V2 training/development data on your Drive (`MyDrive/AAWF_indicator_v2/features/...`, `selection/global_v1/global_oof.npy`).
The V3 guard refuses `sealed_v2/`, `eval_v2/` and every sealed or restricted folder. Nothing in the V2 folder is written.
Outputs: `MyDrive/AAWF_indicator_v3/day1/`. After a disconnect: **Run all** again (finished stages are skipped).
"""),
    code("""
# 1. Google Drive (Runtime type: CPU is enough)
from google.colab import drive; drive.mount('/content/drive')
"""),
    {"__package__": True},
    code("""
# 3. Paths and guard
import os, v3guard
V2BASE = '/content/drive/MyDrive/AAWF_indicator_v2'; OUT = f'{V3BASE}/day1'
assert os.path.isdir(V2BASE), f'{V2BASE} not found: is this the Google account that ran V2?'
v3guard.check(V2BASE); os.makedirs(OUT, exist_ok=True)
print('V2 top level (refused ones are marked):')
for x in sorted(os.listdir(V2BASE)): print('  ', x, '  <- refused, never entered' if v3guard.reason(os.path.join(V2BASE, x)) else '')
"""),
    code("""
# 4. Self-test on synthetic data (about 1-2 min): guard, V3 conditions, diagnosis end-to-end, V2 copies byte-exact
!cd /content/v3 && python tests_v3_day1.py 2>&1 | tail -6
"""),
    code("""
# 5. Day 1 diagnosis (resumable). Expected: inventory, codecs, composition, threshold, transfer, regularisation, shortcut -> 'done'
!cd /content/v3 && python diag/day1.py --v2base "$V2BASE" --out "$OUT"
"""),
    code("""
# 6. OPTIONAL (slow on Drive, resumable): sha256 of every reused feature array, recorded in inventory.json
# !cd /content/v3 && python diag/day1.py --v2base "$V2BASE" --out "$OUT" --stages inventory --redo inventory --hash
"""),
    code("""
# 7. Results for download: MyDrive/AAWF_indicator_v3/day1_results.zip (send it back, or copy it to indicator_v3\\\\results\\\\day1 on the laptop)
import shutil, glob
print(open(f'{OUT}/DAY1_SUMMARY.md').read())
fails = glob.glob(f'{OUT}/*.FAILED.json'); print('FAILED stages:', fails or 'none')
shutil.make_archive(f'{V3BASE}/day1_results', 'zip', OUT); print('written', f'{V3BASE}/day1_results.zip')
"""),
]


COMMON = [
    code("""
# 1. Google Drive
from google.colab import drive; drive.mount('/content/drive')
"""),
    code("""
# 2. Dependencies (same pins as V2). Run on a FRESH runtime, before anything imports transformers.
!pip -q install diffusers==0.43.0 accelerate==1.16.0 psutil sentencepiece==0.2.1
import importlib.metadata as md, sys
assert 'transformers' not in sys.modules, 'transformers already imported: Runtime > Restart session, then run from cell 1'
print({p: md.version(p) for p in ('torch', 'diffusers', 'transformers', 'accelerate', 'datasets', 'huggingface_hub', 'pyarrow', 'numpy', 'pillow',
                                  'scikit-learn', 'opencv-python', 'sentencepiece', 'protobuf') if p in {d.metadata['Name'].lower() for d in md.distributions()}})
from sentencepiece import sentencepiece_model_pb2
from PIL import features; assert features.check('webp') and features.check('avif'), 'Pillow without WebP/AVIF'
"""),
    code("""
# 3. Hugging Face token from Colab Secrets (key HF_TOKEN; never printed or written to a file). Needed for FLUX.1-schnell and SD3.5-Medium.
import os
from google.colab import userdata
tok = userdata.get('HF_TOKEN'); assert tok, 'add HF_TOKEN in Colab Secrets (key icon) and enable notebook access'
os.environ['HF_TOKEN'] = tok; print('HF token loaded')
"""),
    {"__package__": True},
]

PILOT = [
    md("""
# AAWF V3, Day 2a: build and SEAL the preliminary independent pilot (run BEFORE the development data)
Design: `config/v3_pilot_design.json` draft 2 (approved 2026-12-14), **360 images**: PA 120 authentic photos, PF_seen 60 (SDXL 30, FLUX.1-schnell 30),
PF_unseen 60 (z-image-turbo 30, gpt-image-1.5 30, OpenFake test), PP 60 (SDXL-inpaint 30, Kandinsky 30), GH 30, GM 30.
Sources: Open Images **test**, OpenFake core **test**, CGL **test**; V2 sealed, V1 and V2 training data excluded (ids, sha256, pHash).
**Runtime: L4 GPU.** About 1.5-2.5 h wall time, about 0.5-1 GPU-h. Resumable: after a disconnect, **Run all** again.
After cell 13 the pilot folder is sealed and is never opened again before the V3 freeze. **Any assert or error: stop and send the cell output.**
"""),
    code("""
# 5. Self-test on synthetic data (CPU, about 4 min): approvals, guard, pilot and development builders end to end, G1/G2
!cd /content/v3 && python tests_v3_day2.py 2>&1 | tail -8
"""),
    code("""
# 6. Setup: approvals, exclusion gate (V1 + V2 sealed identifier list + V2 training images), pilot context
import os, json, shutil, v3data as VD
V2TD = '/content/drive/MyDrive/AAWF_indicator_v2/traindev_v1/traindev'
assert os.path.exists(f'{V3BASE}/config/v2_sealed_exclusions.json'), 'upload v2_sealed_exclusions.json to MyDrive/AAWF_indicator_v3/config/ first'
assert os.path.exists(f'{V2TD}/manifest.jsonl'), f'{V2TD} not found: is this the Google account that ran V2?'
print('approvals:', VD.require('pilot_design', 'dataset_rules'))
if os.path.exists(f'{V3BASE}/day2_pilot_record.json'):
    P = None; print('PILOT ALREADY SEALED: nothing to do in this notebook (record:', f'{V3BASE}/day2_pilot_record.json)')
else:
    P = VD.Pilot(V3BASE, v2_traindev=V2TD)          # first run: registers about 3,900 V2 training images (a few minutes, cached)
"""),
    code("""
# 7. Licence, revision and access check (no GPU). Needs: SDXL, FLUX.1-schnell (licence accepted), SDXL-inpaint, Kandinsky 2.2 inpaint + prior
if P: P.access()
"""),
    code("""
# 8. OpenFake test metadata audit (no images): z-image-turbo and gpt-image-1.5 strict-photo prompts not used by V2. SHORTFALL = stop and send.
if P: P.audit_openfake()
"""),
    code("""
# 9. Open Images TEST sources (CPU; downloads, about 15-30 min): PP 60 (masks 5-15 % / 15-35 %), PA 120, PF prompt sources 66
if P: print(P.sources())
"""),
    code("""
# 10. Prompts (Localized Narratives test captions: a 3.5 GB file streamed once, captions cached) and the 120 PA originals
if P: print(P.prompts_and_pa())
"""),
    code("""
# 11. CGL test designs (V2 sealed designs excluded): GH 30 + 30 GM sources
if P: print(P.graphic_sources())
"""),
    code("""
# 12. GPU: PF_seen (SDXL, FLUX.1-schnell), PP (SDXL-inpaint, Kandinsky), GM (SDXL-inpaint in designs). Resumable per image.
if P: print(P.gpu())
"""),
    code("""
# 13. PF_unseen from OpenFake test (download), then VERIFY and SEAL. Prints counts and hashes only.
if P:
    P.pf_unseen()
    rec = P.seal(package_sha=pkg_sha)
    print(json.dumps({k: rec[k] for k in ('images', 'counts', 'manifest_sha256', 'gpu_hours_measured', 'storage_gb')}, indent=1))
"""),
    code("""
# 14. Results for download (no image, no identifier): MyDrive/AAWF_indicator_v3/day2_pilot_results.zip -> indicator_v3\\\\results\\\\day2\\\\pilot
pub = f'{V3BASE}/day2_pilot_public'
shutil.copy(f'{V3BASE}/day2_pilot_record.json', pub)
shutil.make_archive(f'{V3BASE}/day2_pilot_results', 'zip', pub); print('written', f'{V3BASE}/day2_pilot_results.zip')
"""),
]

DEV = [
    md("""
# AAWF V3, Day 2b: development data (run AFTER the pilot is sealed)
Rules: `config/v3_dataset_rules.json` (frozen 2026-12-14). Open Images **validation** sources: 1,500 caption/label-matched pairs (authentic + fully AI,
5 generators x 300, or 4 x 375 without SD3.5 access) and 600 inpainting sources (SD2 300, SDXL 300); OpenFake core **validation** pairs (600 + 600).
**Runtime: L4 GPU.** Cells 6-10 are CPU work (about 1-2 h, downloads). Cell 11 is the timed smoke (about 0.3-0.5 GPU-h).
**Cell 12 (the full run, about 4-7 GPU-h) does nothing until you set `CONFIRM_FULL_RUN = True` after reviewing the smoke projection.**
Cell 13 (G1/G2) runs only after the owner has approved the development criteria. Any assert or error: stop and send the cell output.
"""),
    code("""
# 5. Setup: approvals, exclusion gate (V1 + V2 sealed list + V2 training images + the SEALED pilot's identifier list)
import os, json, shutil, v3data as VD
V2TD = '/content/drive/MyDrive/AAWF_indicator_v2/traindev_v1/traindev'
assert os.path.exists(f'{V3BASE}/day2_pilot_record.json'), 'the pilot is not sealed yet: run V3_Day2_Pilot.ipynb first'
print('approvals:', VD.require('dataset_rules', 'pilot_design'))
D = VD.Dev(V3BASE, v2_traindev=V2TD)
"""),
    code("""
# 6. Licence, revision and access check; fixes the generator plan ONCE (SD3.5 access -> 5 x 300, otherwise 4 x 375)
plan = D.access(); print(plan)
"""),
    code("""
# 7. Open Images VALIDATION sources (CPU; about 2,200 downloads + mask archives, about 30-60 min; resumable)
print(D.sources())
"""),
    code("""
# 8. Prompts (Localized Narratives validation: 1.1 GB streamed once), generator assignment, authentic originals A / A_reenc
print(D.prompts())
"""),
    code("""
# 9. OpenFake core VALIDATION pairs (CPU; metadata index of 15 files, then about 1,300 image downloads)
st = D.openfake(); print({k: st[k] for k in ('reals', 'fakes', 'fake_models', 'real_sources', 'rejected')})
"""),
    code("""
# 10. TIMED SMOKE: 8 images per generator and per editor (kept as data), then the projection for the full run.
# Enter the compute-unit rate of THIS runtime (Colab: Runtime > View resources) to get the compute-unit projection.
CU_PER_HOUR = None
rep = D.smoke(n=8, cu_per_hour=CU_PER_HOUR)
print(json.dumps({k: rep[k] for k in ('projection', 'generation_gpu_hours_remaining', 'plan_gpu_hours', 'ratio_to_plan', 'within_1_5x_plan',
                                       'storage_gb_now', 'storage_gb_projected_total', 'compute_units_projected')}, indent=1))
print('STOP HERE: send the lines above. The full run starts only when you set CONFIRM_FULL_RUN = True in the next cell.')
"""),
    code("""
# 11. FULL GENERATION (resumable per image). Set CONFIRM_FULL_RUN = True ONLY after reviewing the smoke projection.
CONFIRM_FULL_RUN = False
res = D.full(confirm=CONFIRM_FULL_RUN); print(res['counts'])
"""),
    code("""
# 12. Gates G1 (data integrity) and G2 (processing-history shortcut). Refused until the criteria are approved. A FAIL stops the pipeline.
print(D.gates())
"""),
    code("""
# 13. Summary and results for download (counts, timings, gates; no images): MyDrive/AAWF_indicator_v3/day2_dev_results.zip
s = D.summary(package_sha=pkg_sha); print(open(f'{D.out}/DAY2_SUMMARY.md').read())
pub = f'{V3BASE}/day2_dev_public'; os.makedirs(pub, exist_ok=True)
for f in ['DAY2_SUMMARY.md', 'day2_summary.json', 'smoke_report.json', 'access_report.json', 'openfake_stats.json', 'generator_plan.json',
          'full_run_confirmation.json', 'timings.jsonl'] + [f'selection_stats_{t}.json' for t in ('pair', 'partial')]:
    if os.path.exists(f'{D.out}/{f}'): shutil.copy(f'{D.out}/{f}', pub)
if os.path.isdir(f'{D.out}/gates'): shutil.copytree(f'{D.out}/gates', f'{pub}/gates', dirs_exist_ok=True)
shutil.make_archive(f'{V3BASE}/day2_dev_results', 'zip', pub); print('written', f'{V3BASE}/day2_dev_results.zip')
"""),
]


DAY3_COMMON = [
    code("""
# 1. Google Drive
from google.colab import drive; drive.mount('/content/drive')
"""),
    code("""
# 1b. Runtime check (no extra installs: Colab's torch / transformers / scikit-learn / opencv / Pillow are used; versions are recorded)
import importlib.metadata as md, os, time, json
print({p: md.version(p) for p in ('torch', 'transformers', 'numpy', 'pillow', 'scikit-learn', 'opencv-python', 'scipy')
       if p in {d.metadata['Name'].lower() for d in md.distributions()}})
from PIL import features; assert features.check('webp') and features.check('avif'), 'Pillow without WebP/AVIF'
import torch; print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE (select an L4 GPU runtime)'); print('CPUs:', os.cpu_count())
try:
    from google.colab import userdata; tok = userdata.get('HF_TOKEN')
    if tok: os.environ['HF_TOKEN'] = tok; print('HF token loaded (optional: the backbones are public)')
except Exception: pass
"""),
    {"__package__": True},
]

DAY3 = [
    md("""
# AAWF V3, Day 3: feature extraction, global photo head, CF comparison, G3/G4
**Runtime: L4 GPU** (Runtime > Change runtime type). After a disconnect: **Run all** again; finished shards, folders and candidates are skipped.
Reads: `day2_dev/store` (development store), V2 development features and images, the frozen V2 bundle (read-only, hash-verified).
Never reads: the V3 pilot (`v3_pilot_sealed/`), V2 sealed data or evaluation outputs (the guard refuses them).
The Day-3 spec and criteria amendment A1 are approved (config/approvals_v3.json, 2026-12-16); cell 10 verifies both before fitting.
**Resuming after incident D3-001:** Runtime > **Restart session** first (clears any session-side patch; keeps /content), then **Run all**.
Completed extraction is skipped; cells 10a-10c preserve the invalid record, reconcile the data and recover only missing rows before cell 11.
**Incident D3-002 / amendment E1 (approved 2026-12-18):** the 127 V2-reused V1 held-out-split images (never read; the guard is unchanged) and
their 1,905 reused rows are excluded from all V3 use. Cell 10b-audit and the end of cell 10c verify the owner's pre-fit conditions (127 / 1,905;
nothing related remains; duplicate sha256 without conflict and weighted once; 184,047 rows with 18 conditions; five planned families >= 30).
"""),
    code("""
# 3. Self-test (synthetic, about 1-2 min; the full end-to-end test ran on the laptop). Expected: 12/12 passed
!cd /content/v3 && python tests_v3_day3.py --fast
"""),
    code("""
# 4. Setup and checks: approvals, Day-2 gates, store counts, Day-2 shortfall record (counts only), pilot never opened
import os, json, collections, v3guard, v3data
from processing.conditions_v3 import K_TRAIN_V3
from features import run_extract_v3 as RX
V2BASE = '/content/drive/MyDrive/AAWF_indicator_v2'; V1DEV = '/content/drive/MyDrive/AAWF_indicator_v1/devgen'
D2 = f'{V3BASE}/day2_dev'; STORE = f'{D2}/store'; D3 = f'{V3BASE}/day3'; os.makedirs(D3, exist_ok=True)
for p in (V2BASE, V1DEV, STORE, D3): v3guard.check(p)
print('approvals:', v3data.require('dev_criteria', 'dataset_rules', 'pilot_design'))
assert os.path.exists(f'{V3BASE}/day2_pilot_record.json'), 'pilot record missing'   # hash-only record outside the pilot folder; the pilot is never opened
G1 = json.load(open(f'{D2}/gates/G1.json')); G2 = json.load(open(f'{D2}/gates/G2.json')); assert G1['pass'] and G2['pass'], 'G1/G2 did not pass: stop'
man = [json.loads(l) for l in open(f'{STORE}/manifest.jsonl')]
cnt = collections.Counter((r['cell'], r.get('generator') or r.get('subgroup') or '-') for r in man if r['cell'] in ('F', 'P', 'A', 'A_reenc'))
print('store rows', len(man), dict(sorted(cnt.items()))); assert len(man) == 5998, 'store row count differs from the Day-2 summary'
rg = f'{D2}/rejected_generated.jsonl'
rej = collections.Counter((json.loads(l)['generator'], json.loads(l)['why']) for l in open(rg)) if os.path.exists(rg) else {}
bo = f'{D2}/black_outputs.jsonl'; nb = sum(1 for _ in open(bo)) if os.path.exists(bo) else 0
print('Day-2 generation gate rejections (not replaced, rules):', dict(rej), '| black inpainting outputs discarded:', nb)
json.dump({'rejected_generated': {f'{g}|{w}': n for (g, w), n in rej.items()}, 'black_outputs': nb, 'store_rows': len(man)},
          open(f'{D3}/day2_shortfall_record.json', 'w'), indent=1)
SPEC = json.load(open('config/v3_day3_spec.json')); BB = SPEC['extraction']['backbones']
TIM = f'{D3}/timings.jsonl'
def tick(stage, t0, **kw):
    open(TIM, 'a').write(json.dumps({'stage': stage, 'seconds': round(time.time() - t0, 1), 'gpu_runtime': True, 't': time.strftime('%Y-%m-%dT%H:%M:%S'), **kw}) + '\\n')
"""),
    code("""
# 4b. Verification of the frozen V2 photo threshold on its own scale (read-only; V2 development records only; nothing in V2 is written)
from eval import v2_threshold_check as VTC
r = VTC.run(V2BASE, f'{D3}/v2_threshold_check.json')
print(json.dumps({k: r[k] for k in ('check1_same_threshold', 'check2_deployed_scale', 'check3_dev_rows_deployed_scale', 'check4_per_fold_scale_approx', 'conclusion')}, indent=1))
print('development report:', r['fusion_report_photo'])
"""),
    code("""
# 5. Stage the store's ORIGINAL files on local disk (sha256 verified against the manifest; resumable; about 10-20 min first time)
t0 = time.time(); LOCAL = RX.stage_store(STORE, '/content/stage_v3/store'); tick('stage_store', t0)
ROWS_V3 = RX.store_rows(STORE, LOCAL)
ROWS_TD = RX.v2_rows(f'{V2BASE}/features/traindev_v1', f'{V2BASE}/traindev_v1/traindev')
ROWS_V1 = RX.v2_rows(f'{V2BASE}/features/v1_250src', V1DEV)
print('images: v3_dev', len(ROWS_V3), '| V2 traindev_v1', len(ROWS_TD), '| V2 v1_250src', len(ROWS_V1))
"""),
    code("""
# 6. Timed extraction smoke (32 V3 images x 18 conditions, scratch folder, deleted afterwards) and projection.
# Continues automatically if the projection is within 1.5 x the plan (4 h for all Day-3 extraction); otherwise set CONFIRM_EXTRACTION = True.
CONFIRM_EXTRACTION = False
p = f'{D3}/extraction_smoke.json'
if not os.path.exists(p):
    t0 = time.time(); sm = RX.smoke(ROWS_V3, '/content/smoke_v3', K_TRAIN_V3, 'native', BB, n_total=len(ROWS_V3)); tick('extraction_smoke', t0)
    sm['projected_v2_ext_hours'] = round(sm['s_per_image'] * (len(ROWS_TD) + len(ROWS_V1)) * 6 / 18 / 3600, 2)
    sm['projected_total_hours'] = round(sm['projected_hours'] + sm['projected_v2_ext_hours'], 2); json.dump(sm, open(p, 'w'), indent=1)
sm = json.load(open(p)); print(json.dumps(sm, indent=1))
assert sm['projected_total_hours'] <= 6.0 or CONFIRM_EXTRACTION, 'projection above 1.5 x plan: send the block above, or set CONFIRM_EXTRACTION = True'
"""),
    code("""
# 7. V3 development store: 5,998 images x 18 K_TRAIN_V3 conditions (native path), sharded and resumable, written to Drive
t0 = time.time(); info = RX.run(ROWS_V3, f'{D3}/features/v3_dev', K_TRAIN_V3, 'native', BB); tick('extract_v3_dev', t0, rows=info['n_rows'])
print(info['n_rows'], 'rows;', info['timing']['totals'])
"""),
    code("""
# 8. V2 development images: ONLY the 6 new codec conditions (the 15 V2 conditions are reused unchanged). Rows whose SOURCE path the guard
# refuses (V1 held-out split, incident D3-002) are never passed to the extractor: counted from the path only, never read.
from global_head import v3_preflight as PF
for name, rows in (('traindev_v1', ROWS_TD), ('v1_250src', ROWS_V1)):
    ok, refused = PF.partition_by_guard(rows); print(name, 'eligible', len(ok), '| source refused by the guard (not read):', len(refused))
    t0 = time.time(); info = RX.run(ok, f'{D3}/features/v2ext_{name}', RX.V2_NEW_CONDITIONS, 'stored', BB); tick(f'extract_v2ext_{name}', t0, rows=info['n_rows'])
    print(name, info['n_rows'], 'rows')
"""),
    code("""
# 9. Stage the feature arrays used for training on local disk (fast random access). index.jsonl verified by sha256 against Drive, arrays by
# size; run_info.json / args.json copied for the preflight. Recovery folders (features/supp_*, incident D3-001) are staged too when complete.
import shutil, glob, hashlib
KEYS = ['clip_l14__multicrop__emb', 'clip_l14__single__emb', 'clip_b32__single__emb', 'dino_b__single__emb', 'dino_b__single__patchmean', 'forensic16', 'context']
def fsha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
def stage_all():
    src = {'v2_traindev_v1': f'{V2BASE}/features/traindev_v1', 'v2_v1_250src': f'{V2BASE}/features/v1_250src',
           'v2ext_traindev_v1': f'{D3}/features/v2ext_traindev_v1', 'v2ext_v1_250src': f'{D3}/features/v2ext_v1_250src', 'v3_dev': f'{D3}/features/v3_dev'}
    src.update({os.path.basename(p): p for p in sorted(glob.glob(f'{D3}/features/supp_*')) if os.path.exists(f'{p}/run_info.json')})
    out = []
    for name, sp in src.items():
        v3guard.check(sp); dst = f'/content/feat_stage/{name}'; os.makedirs(dst, exist_ok=True)
        for f in [k + '.npy' for k in KEYS]:
            if not (os.path.exists(f'{dst}/{f}') and os.path.getsize(f'{dst}/{f}') == os.path.getsize(f'{sp}/{f}')): shutil.copy(f'{sp}/{f}', f'{dst}/{f}')
        if not (os.path.exists(f'{dst}/index.jsonl') and fsha(f'{dst}/index.jsonl') == fsha(f'{sp}/index.jsonl')): shutil.copy(f'{sp}/index.jsonl', f'{dst}/index.jsonl')
        for f in ('run_info.json', 'args.json'):
            if os.path.exists(f'{sp}/{f}'): shutil.copy(f'{sp}/{f}', f'{dst}/{f}')
        out.append(dst)
    return out
t0 = time.time(); FOLDERS = stage_all(); tick('stage_features', t0); print('staged', FOLDERS)
"""),
    code("""
# 10. Approvals (recorded 2026-12-16 in config/approvals_v3.json from the owner's chat decisions): Day-3 spec and criteria amendment A1
import global_head.v3_train as VT
print(v3data.require('day3_spec', 'criteria_amendment_A1'))
print('spec:', VT.require_spec_approval(D3, VT.load_spec()[1]))
print('A1 rule:', VT.amendment()['rule']['primary_g3b_families'])
# Eligibility amendment E1 (incident D3-002): APPROVED by the owner 2026-12-18 (config/approvals_v3.json; post-data, pre-model-fitting).
# The 127 V2-reused V1 held-out-split images and their 1,905 reused rows are excluded from all V3 use. Nothing to set here.
from global_head import v3_preflight as PF
print(v3data.require('eligibility_amendment_E1'))
E1 = PF.eligibility_amendment(approval_base=D3); assert E1, 'E1 approval not found: stop'
assert E1['_sha256'].startswith('915fd9e75a7b'), E1['_sha256']
print('eligibility amendment E1:', (f"APPROVED {E1['_sha256'][:12]} ({E1['_approved']})") if E1 else 'NOT approved: no image is excluded (cell 10c stops if guard-refused sources lack rows)')
"""),
    code("""
# 10a. Incident D3-001 (2026-12-17): the first cell-11 run was made with session-side patches (VT.Experiment._check_conditions replaced by a
# relaxed check, images excluded dynamically). The training universe became empty, families.json was written with empty lists, and fit_base
# then failed. If that invalid record is still there, preserve it and any other training artifact in day3/train/incidents/D3-001/
# (sha256 of every file recorded). Valid records are never moved. Feature folders are never touched.
fp = f'{D3}/train/families.json'
if os.path.exists(fp) and not VT.families_valid(json.load(open(fp)))[0]:
    VT.quarantine_invalid(f'{D3}/train', 'D3-001', 'patched session: relaxed _check_conditions + dynamic exclusion emptied the training universe; '
                          'families.json written with empty modern/GAN/A1 lists; fit_base TypeError (float64 augmentation mask)')
q = f'{D3}/train/incidents/D3-001/incident.json'
print(json.dumps(json.load(open(q)), indent=1) if os.path.exists(q) else 'no incident record needed')
"""),
    code("""
# 10b. PREFLIGHT (before any family list or model): row counts per folder and origin against the approved spec, every array aligned with
# its index, each (image, condition) exactly once, labels consistent between V2 rows and their codec rows, every image with all 18
# K_TRAIN_V3 conditions, no image of the store manifest / V2 indexes absent, planned generator families >= 30 distinct images.
from global_head import v3_preflight as PF
EXPECTED = PF.expected_ids(ROWS_V3, ROWS_TD + ROWS_V1)
PRE = PF.run(FOLDERS, f'{D3}/preflight', conditions=K_TRAIN_V3, expected=EXPECTED, amendment=E1)
print(json.dumps({k: PRE[k] for k in ('pass', 'rows_by_origin', 'images', 'distinct_sha256', 'incomplete_summary', 'planned_five', 'problems')}, indent=1, default=str))
"""),
    code("""
# 10b-audit. Incident D3-002, READ-ONLY, counts only: every V2-reused image classified by the guard verdict on its SOURCE PATH (no image
# opened): protected vs eligible per folder / V1 split / cell / role; protected rows already in the staged training table; protected vs
# eligible among the incomplete images; how each codec-extension folder was built; 3,750 image rows vs 3,749 distinct sha256.
AUD = PF.protected_source_audit(ROWS_TD + ROWS_V1, PRE, FOLDERS, ROWS_V3, out=f'{D3}/preflight')
print(json.dumps({k: v for k, v in AUD.items() if k != 'by_folder_status_split_cell_role'}, indent=1))
print(json.dumps(AUD['by_folder_status_split_cell_role'], indent=1))
assert AUD['protected_equals_v1_split_heldout'], 'guard-refused sources differ from the V1 held-out split: send day3/preflight/protected_source_audit.json'
if E1:     # the approved amendment must describe exactly these data (owner condition 1: 127 images, 1,905 reused rows)
    assert AUD['protected_images'] == E1['expected_excluded_images'] == 127, f"audit finds {AUD['protected_images']} protected images, E1 names 127: stop"
    assert sum(AUD['protected_rows_in_staged_folders'].values()) == 1905, f"protected rows in the staged table {AUD['protected_rows_in_staged_folders']} != 1,905: stop"
    assert all(v['rows_sha256_matches'] in ('eligible_rows_only', 'all_rows') for v in AUD['codec_extension_folders'].values()), AUD['codec_extension_folders']
"""),
    code("""
# 10c. RECOVERY (only if 10b found missing rows): extract ONLY the missing (image, condition) rows with the approved extraction code (same
# conditions, same path per origin, sha256 integrity checks) into day3/features/supp_<path>_<hash>; nothing already extracted is redone;
# rerunning resumes. Then restage and repeat the preflight. Any problem other than missing rows stops here: send day3/preflight/preflight.json.
if not PRE['pass']:
    fixable = ('lack K_TRAIN_V3', 'origin ', 'planned generator families', 'no generator family')     # re-checked after recovery
    other = [p for p in PRE['problems'] if not any(k in p for k in fixable)]
    assert PRE['incomplete_images'] or not [p for p in PRE['problems'] if 'generator famil' in p], 'family metadata problem without missing rows: send day3/preflight/preflight.json'
    assert not other, f'preflight problems that re-extraction cannot fix (send day3/preflight/preflight.json): {other}'
    t0 = time.time()
    try:     # eligible images only; a guard-refused source is never passed to the extractor (incident D3-002)
        SUPP = PF.recover_missing(PRE, ROWS_V3, ROWS_TD + ROWS_V1, f'{D3}/features', BB, amendment=E1)
    except PF.OwnerDecisionRequired as e:
        tick('recover_missing_rows_owner_decision', t0); FOLDERS = stage_all()
        print('STOP (expected while E1 is not approved): ' + str(e)); raise
    tick('recover_missing_rows', t0, folders=len(SUPP))
    FOLDERS = stage_all()
    PRE = PF.run(FOLDERS, f'{D3}/preflight', conditions=K_TRAIN_V3, expected=EXPECTED, amendment=E1)
    print(json.dumps({k: PRE[k] for k in ('pass', 'rows_by_origin', 'incomplete_summary', 'planned_five', 'problems')}, indent=1, default=str))
assert PRE['pass'], 'preflight still fails: send day3/preflight/preflight.json; cell 11 must not run'
# Owner's pre-fit confirmations for E1 (2026-12-18); every one must hold before cell 11 fits anything
CONF = {'1_excluded_images_127': PRE['amendment_E1']['excluded_images'] == 127,
        '1_excluded_rows_1905': PRE['amendment_E1']['excluded_rows_present'] == {'v2': 1905},
        '2_no_heldout_rows_remaining': PRE['heldout_split_rows_remaining'] == 0,
        '2_no_related_images_or_groups': PRE['excluded_related_remaining']['remaining_images_same_sha256'] == 0 and PRE['excluded_related_remaining']['remaining_images_same_group'] == 0,
        '2_audit_protected_equals_heldout': AUD['protected_equals_v1_split_heldout'],
        '3_duplicate_sha256_no_conflict': all(not d['conflict'] for d in PRE['duplicate_sha256']),
        '4_total_rows_184047': PRE['total_rows'] == 184047 and PRE['rows_by_origin'] == {'v3_dev': 107964, 'v2_ext': 21738, 'v2': 54345},
        '4_all_18_conditions': PRE['incomplete_summary']['images'] == 0,
        '5_planned_five_ge_30': all(n >= 30 for n in PRE['planned_five'].values()),
        'v3_store_5998_unchanged': len(ROWS_V3) == 5998 and PRE['rows_by_origin'].get('v3_dev') == 5998 * 18}
print(json.dumps({'confirmations': CONF, 'total_rows': PRE['total_rows'], 'rows_by_origin': PRE['rows_by_origin'], 'excluded': PRE['amendment_E1'],
                  'related': PRE['excluded_related_remaining'], 'duplicate_sha256': PRE['duplicate_sha256'], 'planned_five': PRE['planned_five']}, indent=1))
json.dump({'confirmations': CONF, 'at': time.strftime('%Y-%m-%dT%H:%M:%S')}, open(f'{D3}/preflight/e1_prefit_confirmations.json', 'w'), indent=1)
assert all(CONF.values()), f'pre-fit confirmation failed: {[k for k, v in CONF.items() if not v]} -> send day3/preflight/preflight.json; cell 11 must not run'
"""),
    code("""
# 11. Global photo head (families and the A1 G3 (b) list are fixed from counts BEFORE the first fit): families -> stage 1 (features x LR C) -> stage 2 (classifier, CF include/exclude/cap25, shared head) -> G3/G4 -> probes.
# Resumable per candidate (day3/train/candidates/*.json). Train-role groups only; calibration, dev_eval and the pilot are never used.
import global_head.v3_train as VT
t0 = time.time()
# Do NOT patch or replace anything in VT: the trainer refuses to run if a method or function was replaced in this session.
sel = VT.run(FOLDERS, f'{D3}/train', v2_bundle=f'{V2BASE}/models/v2_bundle', approval_base=D3)
tick('train_day3', t0); print(json.dumps(sel.get('chosen'), indent=1))
"""),
    code("""
# 12. Summary and results for download (JSON and tables only; no images, no identifiers): MyDrive/AAWF_indicator_v3/day3_results.zip
print(VT.summary(f'{D3}/train'))
pub = f'{V3BASE}/day3_public'; shutil.rmtree(pub, ignore_errors=True); os.makedirs(pub)
for f in ['timings.jsonl', 'extraction_smoke.json', 'day2_shortfall_record.json', 'v2_threshold_check.json']:
    if os.path.exists(f'{D3}/{f}'): shutil.copy(f'{D3}/{f}', pub)
for p in ['v3_dev', 'v2ext_traindev_v1', 'v2ext_v1_250src'] + [os.path.basename(x) for x in sorted(glob.glob(f'{D3}/features/supp_*'))]:
    if os.path.exists(f'{D3}/features/{p}/run_info.json'): shutil.copy(f'{D3}/features/{p}/run_info.json', f'{pub}/run_info_{p}.json')
if os.path.exists(f'{D3}/preflight/preflight.json'):
    pf = json.load(open(f'{D3}/preflight/preflight.json'))
    json.dump({k: v for k, v in pf.items() if k != 'incomplete_images'} | {'incomplete_images_n': len(pf['incomplete_images'])}, open(f'{pub}/preflight.json', 'w'), indent=1, default=str)
for f in ('protected_source_audit.json', 'e1_prefit_confirmations.json'):     # counts only
    if os.path.exists(f'{D3}/preflight/{f}'): shutil.copy(f'{D3}/preflight/{f}', pub)
if os.path.isdir(f'{D3}/train/incidents'):
    for q in glob.glob(f'{D3}/train/incidents/*/incident.json'): shutil.copy(q, f'{pub}/incident_{os.path.basename(os.path.dirname(q))}.json')
T = f'{D3}/train'
for f in ['DAY3_SUMMARY.md', 'families.json', 'selection.json', 'probes.json']:
    if os.path.exists(f'{T}/{f}'): shutil.copy(f'{T}/{f}', pub)
for d in ('gates', 'candidates'):
    if os.path.isdir(f'{T}/{d}'): shutil.copytree(f'{T}/{d}', f'{pub}/{d}')
shutil.make_archive(f'{V3BASE}/day3_results', 'zip', pub); print('written', f'{V3BASE}/day3_results.zip')
"""),
]


def notebook(cells, pkg_sha):
    cs = [code(PACKAGE_CELL.replace("@@SHA@@", pkg_sha)) if isinstance(c, dict) and c.get("__package__") else c for c in cells]
    return {"cells": cs, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def main():
    os.makedirs(DIST, exist_ok=True)
    files = {m: open(os.path.join(V3, m), "rb").read() for m in members()}
    info = {"built": time.strftime("%Y-%m-%dT%H:%M:%S"), "files": {m: sha(b) for m, b in files.items()}}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for m in sorted(files):
            zi = zipfile.ZipInfo(m, (2026, 12, 13, 0, 0, 0)); zi.compress_type = zipfile.ZIP_DEFLATED; z.writestr(zi, files[m])
        zi = zipfile.ZipInfo("package_info.json", (2026, 12, 13, 0, 0, 0)); zi.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(zi, json.dumps(info, indent=1, sort_keys=True))
    raw = buf.getvalue(); psha = sha(raw)
    open(os.path.join(DIST, "indicator_v3_package.zip"), "wb").write(raw)
    # Day 1 and Day 2 notebooks are NOT regenerated: they stay pinned to the packages that produced results/day1 and results/day2
    # (dist/frozen_day1_091e9334/, dist/frozen_day2_25cb5b3d/)
    for name, cells in (("V3_Day3.ipynb", DAY3[:1] + DAY3_COMMON + DAY3[1:]),):
        json.dump(notebook(cells, psha), open(os.path.join(HERE, name), "w", encoding="utf-8"), indent=1)
    json.dump({"package_sha256": psha, "members": len(files) + 1, "built": info["built"]}, open(os.path.join(DIST, "PACKAGE_SHA256.json"), "w"), indent=1)
    print(f"package {psha} ({len(files) + 1} members) -> dist/indicator_v3_package.zip; notebook V3_Day3.ipynb")


if __name__ == "__main__":
    main()
