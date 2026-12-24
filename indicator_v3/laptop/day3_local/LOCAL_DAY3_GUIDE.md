# V3 Day 3 on this laptop (i7-1165G7, 4 cores / 8 threads, 15.7 GB RAM, CPU only): step-by-step guide

This is the r2 Colab CPU resume, run locally.

**Same method:**
* every fit, unit, candidate, selection, G3/G4, probe and metric is computed by the verified r2 package (sha256 `9cb2963f…`);
* the package is extracted to `local_day3\pkg`;
* the trainer `v3_train.py` (`676e324c…`) is unchanged;
* the spec, E1 and A1 are approved and unchanged;
* one thread per worker, the approved order, and resume per unit.

**What this does not do:**
* regenerate images, extract features or use the GPU;
* read the pilot, V2 sealed data or V2 evaluation outputs (`v3guard` checks every path).

**Original data is preserved:**
* nothing on Google Drive is changed;
* the imported Colab checkpoints are also kept read-only in `local_day3\colab_original\`.

**Everything large is on D:**
* `D:\Research\AAWF-AI-Detection\indicator_v3\local_day3\`: features, cache, results, logs;
* temporary files go to `local_day3\tmp`;
* the folder is never committed to git.

## 0. Open PowerShell (or a VS Code terminal) and paste these variables (in every new terminal)

```powershell
$R  = "D:\Research\AAWF-AI-Detection"
$PY = "$R\.venv\Scripts\python.exe"
$D  = "$R\indicator_v3\laptop\day3_local"
$L  = "$R\indicator_v3\local_day3"
```

## 1. Check this computer: RAM, disk and the space needed

```powershell
& $PY "$D\run_day3_local.py" env
& $PY "$D\run_day3_local.py" space
```

**`space` before downloading** (estimate until step 2.2 gives exact sizes):

| Item | Size |
|---|---|
| transfer zip | ≈ 2.6–3 GB |
| extracted files | ≈ 2.6–3 GB |
| feature cache | ≈ 1.6 GB |
| peak on D: | ≈ 7.3 GB (≈ 4.7 GB after the zip is deleted) |

D: has 39 GB free, so this is enough. **Nothing large goes on C:.**

**RAM is the limit on this laptop.** Each worker needs about 3 GB, and the run always keeps 2 GB free. With Chrome and VS Code open, only about 3.6 GB is available, which is **0 workers**.

Before the benchmark and before the run:
* close Chrome and Edge;
* close other large programs;
* VS Code may stay open, but a plain PowerShell window uses less memory.

Then run `space` again. It shows how many workers fit now. Aim for 2 or more.

Needed packages: none missing in the project `.venv`; `env` checks them.

**Package setup and self-test** (once; the self-test prints 7/7 and takes about 1 minute):

```powershell
& $PY "$D\run_day3_local.py" setup
& $PY "$D\run_day3_local.py" selftest
```

## 2. Download from Google Drive (one verified file)

1. **Stop the Colab Day-3 run.** Colab and the laptop must never compute at the same time.
2. Upload `indicator_v3\laptop\day3_local\colab_make_transfer.py` to `My Drive\AAWF_indicator_v3\`.
3. In Colab (CPU runtime), open `V3_Day3_CPU_Resume_r2.ipynb` and run **only cells 1 and 2**.
4. In a new cell, **check the exact sizes first** (about 1 minute, no copying):

   ```
   !python /content/drive/MyDrive/AAWF_indicator_v3/colab_make_transfer.py --plan
   ```

   It prints the GB per folder and the total, which equals the zip size. It also writes `My Drive\AAWF_indicator_v3\local_transfer\transfer_plan.json`.
   * Download `transfer_plan.json` to `D:\AAWF_transfer\`.
   * On the laptop, run `& $PY "$D\run_day3_local.py" space --plan "D:\AAWF_transfer\transfer_plan.json"` to see the exact needs.
5. **Build the transfer file** (about 10–20 minutes; needs that much free Drive quota):

   ```
   !python /content/drive/MyDrive/AAWF_indicator_v3/colab_make_transfer.py --zip
   ```

6. Download `local_transfer\aawf_day3_local_transfer.zip` (a single file) and `transfer_manifest.json` to `D:\AAWF_transfer\`.
   * Do not download the folders through the Drive web page: it splits and renames them.

**What the zip contains** (local name ← Drive):

| Local name | Drive source |
|---|---|
| `features\v2_traindev_v1` | `AAWF_indicator_v2\features\traindev_v1` |
| `features\v2_v1_250src` | `AAWF_indicator_v2\features\v1_250src` |
| `features\v2ext_traindev_v1`, `features\v2ext_v1_250src`, `features\v3_dev`, any `supp_*` | `AAWF_indicator_v3\day3\features\…` |
| `v2_bundle` | `AAWF_indicator_v2\models\v2_bundle` (frozen V2) |
| `day3\preflight` | `AAWF_indicator_v3\day3\preflight` |
| `day3\train` | `AAWF_indicator_v3\day3\train` (see below) |
| `day2_dev\gates` | `AAWF_indicator_v3\day2_dev\gates` |

* **Each feature folder:** `index.jsonl` and 7 arrays (CLIP L/14 multicrop and single, CLIP B/32, DINOv2 emb and patchmean, forensic16, context), plus `run_info.json` where present.
* **`day3\train`:** `families.json`, the 16 saved candidates, every saved unit, and the parity, calibration, progress and gate records. Of the incidents, only `incident.json` is included.

## 3. Import and verify (before any training; every line must PASS)

```powershell
& $PY "$D\run_day3_local.py" import --zip "D:\AAWF_transfer\aawf_day3_local_transfer.zip"
& $PY "$D\run_day3_local.py" verify
```

**`import`:**
* checks every file against the sha256 that Colab computed;
* places each file under its local name (the trainer needs those names);
* never overwrites local training state;
* keeps a read-only copy of the Colab checkpoints.

**`verify` checks:**
* package, trainer and spec sha256;
* every array present, with rows equal to the lines of its index;
* sha256 equal to the manifest;
* recorded preflight PASS with 184,047 rows, and the E1 confirmations;
* frozen V2 bundle sha;
* ≥ 16 valid candidates (with M, minimum and V3-F TPR printed) and 0 invalid;
* saved units readable;
* **the trainer's own preflight on the local arrays**: it must give 184,047 rows and the same family lists as the Colab run.

When verify passes, you can delete `D:\AAWF_transfer\aawf_day3_local_transfer.zip` (this frees about 2.6–3 GB).

**Numerical consistency with Colab** (about 5–15 minutes):

```powershell
& $PY "$D\run_day3_local.py" parity
```

* **CPU vs GPU:** the saved stage-1 best CLIP candidate is recomputed here and compared with the GPU result and with Colab's CPU parity record.
* **Laptop vs Colab:** one saved Colab unit per classifier type is recomputed here and compared.
* `identical` or `within_tolerance` (|Δ rate| ≤ 0.005) → continue.
* `differs` → the run stops. Send `local_day3\day3\train\cpu_parity_local\*.json`; you decide how to continue.
* **Gating scope (D3-003, 2026-12-22):**
  * A laptop-vs-Colab record stops the run only for a classifier the laptop will still fit: the stage-2a winner, plus LR for the probes. The CPU-vs-GPU record always gates.
  * A record for a classifier with no remaining unit is kept and logged as `NOTE … not gating`. The current example is the HGB chroma unit, which is numerically non-reproducible across machines; see `AUDIT_HISTORY_V3.md` D3-003 and `cpu_parity_local\hgb_diagnosis.json`.
  * Its Colab results are used unchanged.

## 4. Benchmark 1, 2 and 3 workers (about 10–20 minutes; no unit computed)

Close Chrome first, then:

```powershell
& $PY "$D\run_day3_local.py" benchmark --workers 1,2,3
```

**What it does:**
* builds the shared memory-mapped feature cache on D: (once, verified);
* times one real single-thread fit per pending configuration (LR at each C; MLP; HGB);
* runs 1, then 2, then 3 workers fitting the same real configuration at once.

**What it measures for each worker count:**
* the per-fit time under contention;
* throughput;
* the largest worker memory;
* the **lowest available RAM**.

A count is **safe** only if at least 2 GB of RAM stayed free. The sweep stops at the first unsafe count, or when throughput gains less than 5%.

**What it gives:**
* the **fastest safe configuration**;
* the measured forecast of all remaining Day-3 work (a range, because the remaining work depends on the stage-2a winner);
* the number of remaining units.

The record is saved in `local_day3\logs\benchmark.json`. **Send me its output before starting.**

## 5. Start, watch, stop, resume

**Before starting:**
* plug in the charger;
* set Power mode to **Best performance**;
* keep the lid open, or set it to *Do nothing* while plugged in;
* keep Chrome closed during the run.

**Start.** This opens its own window, so closing VS Code does not stop it:

```powershell
Start-Process -FilePath $PY -ArgumentList "$D\run_day3_local.py","run" -WorkingDirectory $D
```

* It uses the benchmark's recommended worker count. To set it yourself: `-ArgumentList "$D\run_day3_local.py","run","--workers","2"`.
* It refuses to start until verify, selftest and parity have passed and the benchmark exists.
* If less RAM is free at start, it lowers the worker count by itself.

**Progress, % complete and measured time left:**

```powershell
& $PY "$D\run_day3_local.py" status --watch 60
```

`status` shows:
* units done / remaining and % complete;
* the current candidates (units done / 14);
* the ETA and finish time from the units measured on this laptop.

Ctrl+C leaves the view; the run continues. The log is `local_day3\logs\run_YYYYMMDD.log`.

**RAM protection.**
* Below 1 GB available, the run prints a warning.
* Below 0.6 GB for 20 s, it **stops itself** instead of crashing Windows. Saved units stay.
* Then resume with one worker fewer.

**Stop** (only this run and its workers; at most the unit in progress per worker is lost):

```powershell
& $PY "$D\run_day3_local.py" stop
```

**Resume** after a stop, closing VS Code, a crash or a Windows restart: paste the variables from step 0 and use the same start command. Saved work is skipped.

**Order of the run:**
1. Stage 1: combined CLIP + DINOv2.
2. Stage 2a: MLP and HGB (LR reused).
3. Stage 2b: CF exclude and cap25 (include reused).
4. Stage 2c: shared head.
5. Selection, with no refit.
6. Final units: degraded run, GAN LOGO and probes.
7. G3/G4.
8. Threshold audit and consolidated metrics.
9. The zip.

## 6. Result

The run writes `local_day3\results\day3_results.zip` at the end. To rebuild it on its own: `& $PY "$D\run_day3_local.py" zip`.

**Contents** (JSON and tables only):
* the r2 set: candidates, parity, selection, G3/G4, probes, the threshold audit, metrics and timings;
* `local_run\`: the environment, space, verify, parity, benchmark and run records, and which units were computed on Colab and which on the laptop.

Copy it to `indicator_v3\results\day3\` for the Day-3 review.

| Message | Action |
|---|---|
| `FAIL sha256_equal_transfer_manifest` | import again (identical files are skipped) |
| `FAIL trainer_preflight_and_families…` | stop: send `logs\verify_*.log` |
| `ParityStop` | send `day3\train\cpu_parity_local\*.json`; this is your decision |
| `even 1 worker(s) left < 2.0 GB RAM free` | close programs and run the benchmark again |
| `[ram] … stopping the run` | close programs; resume with `--workers` one lower |
| `another run is active` | a runner is already active: `status`, or `stop` first |

Optional test of this tooling (synthetic, about 12 minutes): `& $PY -X utf8 "$D\test_d3local.py"`
