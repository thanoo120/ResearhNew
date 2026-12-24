"""Build the Day-3 CPU resume package (colab/dist/indicator_v3_package_d3cpu.zip) and colab/V3_Day3_CPU_Resume.ipynb pinned to it.

The package = every member of the Day-3 GPU package f50169bb BYTE-IDENTICAL (checked here; the build stops otherwise) + three new
files: global_head/v3_cpu_resume.py, eval/v3_consolidate.py, tests_v3_day3_cpu.py. The GPU package and V3_Day3.ipynb are not touched
(dist/indicator_v3_package.zip stays f50169bb), so the saved candidates keep their provenance: the trainer that produced them is the
trainer that resumes them.      ..\\.venv\\Scripts\\python.exe colab\\build_v3_day3_cpu.py
"""
import hashlib
import io
import json
import os
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__)); V3 = os.path.dirname(HERE); DIST = os.path.join(HERE, "dist")
sys.path.insert(0, HERE)
import build_v3_package as B  # noqa: E402  (members(), notebook helpers, PACKAGE_CELL; its main() is not run)

GPU_PACKAGE_SHA = "f50169bb46ed28210e42378b746b2b59f67014b4b68581de95afd904f70c3f6c"
V3_TRAIN_SHA = "676e324c3820b64e7b91b3a4c6340eb4a0391c36fb585f538f4faa9d986765ed"
NEW = ["global_head/v3_cpu_resume.py", "eval/v3_consolidate.py", "tests_v3_day3_cpu.py"]
EXCLUDE_NEW = ("tests_v3_day3_cpu_results.json", "tests_v3_day3_cpu_fast_results.json")
ZIP = "indicator_v3_package_d3cpu_r2.zip"
NB = "V3_Day3_CPU_Resume_r2.ipynb"
md, code = B.md, B.code

CELLS = [
md(r"""
# AAWF V3, Day 3 resume on a **CPU runtime** (no GPU, no compute units), revision 2
**Revision 2 (speed, same results):** each feature matrix is built once per runtime into `/content/xcache` and memory-mapped by every worker;
all candidates of a stage are queued together; the forecast covers all remaining stages; final G3/G4 + probes run as saved parallel units.
Units and candidates saved by revision 1 are reused unchanged. **Switching from revision 1 mid-run:** Runtime > *Restart session* (not
"Disconnect and delete": the staged features in /content stay), upload this package and notebook, then Run all.
**Runtime: CPU** (Runtime > Change runtime type > CPU; High-RAM if your plan offers it). No backbone is loaded, no image is read, nothing is re-extracted.
Continues the approved Day-3 sequence from the saved candidates in `MyDrive/AAWF_indicator_v3/day3/train/candidates/`:
stage 1 combined (best CLIP + DINOv2, 4 x LR C) -> stage 2a (LR / MLP / HGB) -> 2b (Community Forensics include / exclude / cap25) -> 2c (shared head)
-> final G3/G4 -> probes -> threshold audit -> consolidated metrics -> `day3_results.zip`.
**Resumable:** every unit (one nested run of one candidate) is saved on Drive when it finishes. After a disconnect: reconnect and **Run all**; saved work is skipped.
The trainer is the same file as in the GPU package f50169bb (cell 2 checks its sha256); the selection rules, thresholds, criteria and eligibility are unchanged.
Never reads: the V3 pilot, V2 sealed data or V2 evaluation outputs (v3guard), calibration or dev_eval groups.
"""),
code(r"""
# 1. Google Drive
from google.colab import drive; drive.mount('/content/drive')
"""),
code(r"""
# 1b. Runtime (CPU). A GPU is not needed; if one is attached, switch to CPU to save compute units.
import os, json, time, shutil, importlib.metadata as md
print({p: md.version(p) for p in ('numpy', 'scipy', 'scikit-learn', 'threadpoolctl', 'torch', 'psutil') if p in {d.metadata['Name'].lower() for d in md.distributions()}})
import psutil; vm = psutil.virtual_memory(); du = shutil.disk_usage('/content')
print(f'CPUs {os.cpu_count()} | RAM total {vm.total / 2**30:.1f} GB, available {vm.available / 2**30:.1f} GB | /content free {du.free / 2**30:.0f} GB')
try:
    import torch; print('GPU attached (not needed):', torch.cuda.get_device_name(0)) if torch.cuda.is_available() else print('GPU: none (expected)')
except ImportError: print('torch not installed: the MLP candidate (stage 2a) needs it')
assert vm.total / 2**30 >= 11, 'less than 11 GB RAM: use a standard or High-RAM CPU runtime'
"""),
{"__package__": True},
code(r"""
# 2b. The trainer must be the one that produced the saved candidates (GPU package f50169bb): same sha256
import hashlib
V3_TRAIN_SHA = '@@V3TRAIN@@'
got = hashlib.sha256(open('/content/v3/global_head/v3_train.py', 'rb').read()).hexdigest(); print('v3_train.py', got)
assert got == V3_TRAIN_SHA, 'trainer differs from the f50169bb package: stop'
"""),
code(r"""
# 3. Self-test (synthetic, CPU; about 2-5 min): the CPU scheduler and the feature cache must reproduce the shipped trainer exactly. Expected: 7/7 passed
!cd /content/v3 && python tests_v3_day3_cpu.py --fast
"""),
code(r"""
# 4. Recorded state (Drive; JSON only, counts only): approvals, preflight PASS and the E1 pre-fit confirmations from the GPU session,
# every feature folder's run_info.json, families.json valid and written by the same trainer. Nothing is extracted again.
import v3guard, v3data, glob
import global_head.v3_train as VT
from global_head import v3_cpu_resume as CR
V2BASE = '/content/drive/MyDrive/AAWF_indicator_v2'; D2 = f'{V3BASE}/day2_dev'; D3 = f'{V3BASE}/day3'; OUT = f'{D3}/train'
for p in (V2BASE, D3, OUT): v3guard.check(p)
print(v3data.require('dev_criteria', 'day3_spec', 'criteria_amendment_A1', 'eligibility_amendment_E1'))
pre = json.load(open(f'{D3}/preflight/preflight.json'))
print({k: pre[k] for k in ('pass', 'total_rows', 'rows_by_origin')}); assert pre['pass'] and pre['total_rows'] == 184047, 'recorded preflight did not pass: stop'
conf = json.load(open(f'{D3}/preflight/e1_prefit_confirmations.json'))['confirmations']; print(conf); assert all(conf.values()), 'E1 pre-fit confirmations not all true: stop'
SRC = {'v2_traindev_v1': f'{V2BASE}/features/traindev_v1', 'v2_v1_250src': f'{V2BASE}/features/v1_250src',
       'v2ext_traindev_v1': f'{D3}/features/v2ext_traindev_v1', 'v2ext_v1_250src': f'{D3}/features/v2ext_v1_250src', 'v3_dev': f'{D3}/features/v3_dev'}
SRC.update({os.path.basename(p): p for p in sorted(glob.glob(f'{D3}/features/supp_*')) if os.path.exists(f'{p}/run_info.json')})
for n, p in SRC.items():
    v3guard.check(p); assert os.path.exists(f'{p}/run_info.json') or n.startswith('v2_'), f'{n}: extraction not complete'
FAM = json.load(open(f'{OUT}/families.json')); ok, why = VT.families_valid(FAM); assert ok, why
assert FAM['code']['v3_train_sha256'] == V3_TRAIN_SHA, 'families.json was written by another trainer version: stop'
print('modern', FAM['modern'], '| A1 primary', FAM['amendment_A1']['primary_g3b_families'], '| universe rows', FAM['universe_rows'])
TIM = f'{D3}/timings_cpu.jsonl'
def tick(stage, t0, **kw):
    open(TIM, 'a').write(json.dumps({'stage': stage, 'seconds': round(time.time() - t0, 1), 'gpu_runtime': False, 'cpus': os.cpu_count(), 't': time.strftime('%Y-%m-%dT%H:%M:%S'), **kw}) + '\n')
"""),
code(r"""
# 5. Status of the saved candidates (JSON only) and the next approved step
ST = CR.status(OUT)
print('valid saved candidates:', ST['valid_candidates'], '| invalid files:', ST['invalid_candidate_files'])
assert not ST['invalid_candidate_files'], 'saved candidate files with another spec or family list: send them, nothing is recomputed over them'
for r in ST['table']:
    print(f"{r['candidate']:58s} M {r['M_mean_logo_tpr']:.4f} min {r['logo_min']:.3f} ({r['worst_family']}) | FPR OI {r['fpr']['open_images']:.3f} OF {r['fpr']['openfake_real']:.3f} "
          f"CF {r['fpr']['community_forensics']:.3f} | V3-F {r['v3F_pairs_tpr']:.3f} all-full {r['tpr_all_full']:.3f}")
print('trace:', json.dumps(ST['trace'], default=str)[:800]); print('NEXT:', ST['next_step'])
for c in ST['pending']: print(f"  {c['name']}: {ST['pending_units_saved'][c['name']]}/{ST['units_per_candidate']} units saved")
"""),
code(r"""
# 6. Stage the feature arrays on local disk (about 3 GB, 5-15 min; index.jsonl verified by sha256 against Drive, arrays by size)
import hashlib
KEYS = ['clip_l14__multicrop__emb', 'clip_l14__single__emb', 'clip_b32__single__emb', 'dino_b__single__emb', 'dino_b__single__patchmean', 'forensic16', 'context']
def fsha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
def stage_all():
    out = []
    for name, sp in SRC.items():
        v3guard.check(sp); dst = f'/content/feat_stage/{name}'; os.makedirs(dst, exist_ok=True)
        for f in [k + '.npy' for k in KEYS]:
            if not (os.path.exists(f'{dst}/{f}') and os.path.getsize(f'{dst}/{f}') == os.path.getsize(f'{sp}/{f}')): shutil.copy(f'{sp}/{f}', f'{dst}/{f}')
        if not (os.path.exists(f'{dst}/index.jsonl') and fsha(f'{dst}/index.jsonl') == fsha(f'{sp}/index.jsonl')): shutil.copy(f'{sp}/index.jsonl', f'{dst}/index.jsonl')
        for f in ('run_info.json', 'args.json'):
            if os.path.exists(f'{sp}/{f}'): shutil.copy(f'{sp}/{f}', f'{dst}/{f}')
        out.append(dst)
    return out
t0 = time.time(); FOLDERS = stage_all(); tick('stage_features_cpu', t0); print('staged', FOLDERS, f'{time.time() - t0:.0f} s')
"""),
code(r"""
# 7. The trainer's own checks, no fit: criteria + spec approval, code integrity, E1, PREFLIGHT on the staged folders, family lists equal
# to the first run (eligibility fixed before fitting). Do NOT patch anything in VT.
t0 = time.time(); fam = VT.run(FOLDERS, OUT, stages=('families',), approval_base=D3); tick('families_check_cpu', t0)
assert fam['modern'] == FAM['modern'] and fam['amendment_A1']['primary_g3b_families'] == FAM['amendment_A1']['primary_g3b_families']
"""),
code(r"""
# 8. CPU/GPU parity (once, about 5-15 min): the stage-1 best CLIP candidate's main nested run recomputed with sklearn on this CPU and
# compared with the saved GPU result (thresholds per fold, every rate). 'differs' (any |delta rate| > 0.005) STOPS: send
# day3/train/cpu_parity/*.json; the owner decides whether the remaining LR candidates may run on CPU.
XC = '/content/xcache'   # local feature cache (rebuilt once per new VM, a few minutes; never on Drive)
t0 = time.time(); PAR = CR.parity(FOLDERS, OUT, approval_base=D3, xcache=XC); tick('cpu_parity', t0, verdict=PAR['verdict'])
print(json.dumps({k: PAR[k] for k in ('candidate', 'verdict', 'max_abs_delta_rate', 'threshold_delta', 'delta_k')}, indent=1))
"""),
code(r"""
# 9. The remaining approved candidates, in the spec order, as resumable units (single-thread workers = CPUs, limited by RAM).
# Per stage: one preparation step (table + feature cache + a few timing fits, about 3-8 min), then all units of the stage.
# The log shows each unit's pure compute time, the time left for the stage and the forecast for ALL remaining Day-3 work
# (per possible stage-2a winner). Rerun this cell after a disconnect: saved units are skipped. To stop: interrupt (workers are terminated).
t0 = time.time(); MADE = CR.run_remaining(FOLDERS, OUT, approval_base=D3, xcache=XC); tick('candidates_cpu', t0, made=MADE)
print('computed now:', MADE); print('next:', CR.plan(OUT)[1])
"""),
code(r"""
# 9b. (any time, JSON only) forecast of the remaining Day-3 wall time from the saved unit times and timing fits
print(json.dumps(CR.estimate(OUT), indent=1))
"""),
code(r"""
# 10. Selection (VT.run on the saved candidates: none is refitted), then the chosen candidate's degraded outer run, GAN-family LOGO
# runs and probes as saved parallel units, then the trainer's own VT.final on them: G3 (a)-(e), G4. Resumable like cell 9.
n_before = len(os.listdir(f'{OUT}/candidates'))
t0 = time.time(); sel = CR.run_final(FOLDERS, OUT, approval_base=D3, v2_bundle=f'{V2BASE}/models/v2_bundle', xcache=XC); tick('final_cpu', t0)
assert len(os.listdir(f'{OUT}/candidates')) == n_before, 'a candidate was added by VT.run: the plan was incomplete (send the log)'
print(json.dumps(sel.get('chosen'), indent=1)); print(json.dumps(sel['stage2']['cf'], indent=1, default=float)[:1500])
"""),
code(r"""
# 11. Threshold audit (reachable, same scale at selection and test, flags = score >= t) and consolidated metrics (aggregates only)
from eval import v3_consolidate as CO
t0 = time.time(); E = CR.build(FOLDERS, OUT, approval_base=D3)
TA = CO.threshold_audit(OUT, E); print('threshold audit pass:', TA['pass'], TA['problems'][:5])
for f in TA.get('chosen_outer_folds', []): print({k: f[k] for k in ('fold', 't', 'score_min', 'score_max', 'reachable', 'inside_score_range', 'stored_flag_equals_score_ge_t')})
MET = CO.day3(E, OUT, d2_gates=f'{D2}/gates'); tick('consolidate_cpu', t0); del E
print(open(f'{OUT}/consolidated/DAY3_METRICS.md').read())
"""),
code(r"""
# 12. Summary and results for download (JSON / tables only; no images, no identifiers): MyDrive/AAWF_indicator_v3/day3_results.zip
print(VT.summary(OUT))
pub = f'{V3BASE}/day3_public'; shutil.rmtree(pub, ignore_errors=True); os.makedirs(pub)
for f in ['timings.jsonl', 'timings_cpu.jsonl', 'extraction_smoke.json', 'day2_shortfall_record.json', 'v2_threshold_check.json']:
    if os.path.exists(f'{D3}/{f}'): shutil.copy(f'{D3}/{f}', pub)
for p in ['v3_dev', 'v2ext_traindev_v1', 'v2ext_v1_250src'] + [os.path.basename(x) for x in sorted(glob.glob(f'{D3}/features/supp_*'))]:
    if os.path.exists(f'{D3}/features/{p}/run_info.json'): shutil.copy(f'{D3}/features/{p}/run_info.json', f'{pub}/run_info_{p}.json')
pf = json.load(open(f'{D3}/preflight/preflight.json'))
json.dump({k: v for k, v in pf.items() if k != 'incomplete_images'} | {'incomplete_images_n': len(pf.get('incomplete_images', []))}, open(f'{pub}/preflight.json', 'w'), indent=1, default=str)
for f in ('protected_source_audit.json', 'e1_prefit_confirmations.json'):
    if os.path.exists(f'{D3}/preflight/{f}'): shutil.copy(f'{D3}/preflight/{f}', pub)
for q in glob.glob(f'{OUT}/incidents/*/incident.json'): shutil.copy(q, f'{pub}/incident_{os.path.basename(os.path.dirname(q))}.json')
for f in ['DAY3_SUMMARY.md', 'families.json', 'selection.json', 'probes.json', 'threshold_audit.json', 'cpu_progress.json', 'cpu_calibration.json']:
    if os.path.exists(f'{OUT}/{f}'): shutil.copy(f'{OUT}/{f}', pub)
for d in ('gates', 'candidates', 'cpu_parity', 'consolidated'):
    if os.path.isdir(f'{OUT}/{d}'): shutil.copytree(f'{OUT}/{d}', f'{pub}/{d}')
shutil.make_archive(f'{V3BASE}/day3_results', 'zip', pub); print('written', f'{V3BASE}/day3_results.zip')
"""),
]


def main():
    gz = zipfile.ZipFile(os.path.join(DIST, "indicator_v3_package.zip"))
    assert hashlib.sha256(open(os.path.join(DIST, "indicator_v3_package.zip"), "rb").read()).hexdigest() == GPU_PACKAGE_SHA, "dist/indicator_v3_package.zip is not f50169bb"
    gpu = json.loads(gz.read("package_info.json"))["files"]
    mem = sorted(set(m for m in B.members() if not m.endswith(EXCLUDE_NEW)) | set(NEW))
    files = {m: open(os.path.join(V3, m), "rb").read() for m in mem}
    changed = [m for m in gpu if m not in files or B.sha(files[m]) != gpu[m]]
    added = sorted(set(files) - set(gpu))
    assert not changed, f"members differ from the GPU package f50169bb: {changed}"
    assert added == sorted(NEW), f"unexpected new members {added}"
    assert B.sha(files["global_head/v3_train.py"]) == V3_TRAIN_SHA
    info = {"built": time.strftime("%Y-%m-%dT%H:%M:%S"), "files": {m: B.sha(b) for m, b in files.items()}, "base_package": GPU_PACKAGE_SHA, "added": added}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for m in sorted(files):
            zi = zipfile.ZipInfo(m, (2026, 12, 20, 0, 0, 0)); zi.compress_type = zipfile.ZIP_DEFLATED; z.writestr(zi, files[m])
        zi = zipfile.ZipInfo("package_info.json", (2026, 12, 20, 0, 0, 0)); zi.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(zi, json.dumps(info, indent=1, sort_keys=True))
    raw = buf.getvalue(); psha = B.sha(raw)
    open(os.path.join(DIST, ZIP), "wb").write(raw)
    pkg_cell = B.code(B.PACKAGE_CELL.replace("indicator_v3_package.zip", ZIP).replace("@@SHA@@", psha))
    cells = [pkg_cell if isinstance(c, dict) and c.get("__package__") else c for c in CELLS]
    cells = [dict(c, source=[s.replace("@@V3TRAIN@@", V3_TRAIN_SHA) for s in c["source"]]) for c in cells]
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    p = os.path.join(HERE, NB); json.dump(nb, open(p, "w", encoding="utf-8"), indent=1)
    rec = {"package_sha256": psha, "members": len(files) + 1, "base_package": GPU_PACKAGE_SHA, "added": added, "built": info["built"],
           "notebook": "colab/" + NB, "notebook_sha256": B.sha(open(p, "rb").read())}
    json.dump(rec, open(os.path.join(DIST, "PACKAGE_D3CPU_R2_SHA256.json"), "w"), indent=1)
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
