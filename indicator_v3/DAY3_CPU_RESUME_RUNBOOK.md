# V3 Day 3: resume on a Colab **CPU** runtime (no GPU, no compute units) — revision 2

**Revision 2, built 2026-12-21 (speed; results unchanged).**
* Package `colab/dist/indicator_v3_package_d3cpu_r2.zip`, sha256 **`9cb2963fed875d90abe388beece49f2b6b8f5ced1d0070241a616a96a18f7448`**.
* Notebook `colab/V3_Day3_CPU_Resume_r2.ipynb`, sha256 `7a732d5d462ebf374edd96435e518c3660f95283d3657d5117b402c23bec05ff`. Record: `colab/dist/PACKAGE_D3CPU_R2_SHA256.json`.
* Revision 1 (`…_d3cpu.zip` a3dec16b, `V3_Day3_CPU_Resume.ipynb`) is kept on disk, not deleted. **Every unit and candidate it saved on Drive is reused unchanged**: same unit file format, same trainer, same single-thread rule.

**What it contains:**
* All 56 members of the Day-3 GPU package `f50169bb…`, **byte-identical**: the builder stops otherwise.
* The trainer `global_head/v3_train.py` is the same file that produced the saved candidates (sha256 `676e324c…`, checked in cell 2b and against `families.json`).
* Three new files:
  * `global_head/v3_cpu_resume.py`: the CPU scheduler (revision 2);
  * `eval/v3_consolidate.py`: the threshold audit and consolidated metrics (unchanged);
  * `tests_v3_day3_cpu.py`.

**Unchanged:**
* `dist/indicator_v3_package.zip` (f50169bb);
* `V3_Day3.ipynb`;
* the criteria, the spec, A1 and E1;
* V1, V2 and the thesis.

Tests on the laptop: `tests_v3_day3_cpu.py` 7/7 (about 4.6 min) (full) and 7/7, also from the extracted r2 zip (`--fast`).

## Why revision 1 was slow (cell 9) and what revision 2 changes

**Diagnosis** (code review + single-thread timings at the real size: 17,600–28,000 rows × 3,072 dimensions):

1. **The fits are not the bottleneck.** One sklearn LR fit takes 0.9–2.1 s at C 1e-4…1e-1, even on deliberately ill-conditioned embedding-like data (9–80 L-BFGS iterations). One LR unit (30 fits) is therefore about 0.5–1 min on a laptop core and about 1–2 min on a Colab worker.
2. **Repeated feature-table construction inside every worker.** Each worker built the 3,072-column combined matrix itself, lazily inside its first unit:
   * it read the multicrop CLIP array and both DINOv2 arrays for the whole universe;
   * it made a float32 copy of the 6 views (about 2 GB temporary) before pooling;
   * it kept its own about 1.1 GB copy.
   
   On standard Colab both workers did this **at the same time on one physical core** (2 vCPU = 1 core with hyper-threading) with 12.7 GB RAM. The first unit of each worker therefore included several minutes of setup.
3. **The projection was wrong.** "Minutes left" was elapsed wall time (pool start + table build + matrix build + units) / units done × units left. With 2 units done after 10 minutes it printed about 60 minutes, mostly setup extrapolated. It also covered only the current candidate.
4. **Per-candidate barrier.** Units of the next candidate started only after the current candidate's last unit. At most 1 worker idles (2 vCPU), but up to 6 idle on 8 vCPU.
5. **Final stage serial and not resumable.** Cell 10 recomputed the degraded outer run, the GAN LOGO runs and the probes in one process, and a disconnect lost all of it. It also ran with the default thread count, while the units are single-threaded.
6. Model fitting is **not** repeated. Every unit is a distinct set of fits (different C, classifier, excluded family or CF mode); the reused candidates (W1 LR in stage 2a, "include" in stage 2b) are never refitted. There is no redundant fit to remove without changing the method.

**Revision 2** (identical results; the full test compares every output file with the trainer's own in-process `VT.run`):

| Change | Effect |
|---|---|
| **Feature cache:** each matrix is built once per runtime with the trainer's own `Table.feature`, in blocks of 4,096 rows (no multi-GB temporaries), and written to `/content/xcache/<feature>.npy` | Built once instead of once per worker; a few minutes per new VM |
| Workers **memory-map** the cache (one shared copy in the page cache) after checking universe hash, source arrays, trainer sha, shape and 64 sampled rows recomputed exactly; a mismatching cache stops | Per-worker RAM drops by about 1.1 GB; more workers fit on High-RAM runtimes |
| Workers drop the raw index dictionaries after building the table (only the parent's final needs them) | Lower RAM per worker |
| **All candidates of the current stage queued together**, slowest units first; candidate JSON written as soon as its units are complete | No idle workers between candidates |
| **Calibration:** before each stage, one real outer-fold fit per new configuration is timed (LR at each pending C; MLP and HGB during stage 1, for the forecast) | Realistic forecast before the first unit ends |
| **Forecast for ALL remaining Day-3 work**, per possible stage-2a winner; uses pure unit compute time (setup reported separately) and is recalibrated from measured units | Printed at the start of each stage and after each candidate; `cpu_progress.json`; cell 9b at any time |
| **Final stage (cell 10) as parallel, saved units** (degraded outer run, each GAN family, probes); then the trainer's own `VT.final` assembles G3/G4 from them; everything single-threaded like the units | Resumable; up to (1 + GAN families) × faster |
| Interrupt **terminates** the workers (revision 1's `close/join` waited for queued units) | Clean stop and switch |

**Exactness:**
* the trainer file is unchanged (sha checked);
* the cache holds the trainer's own `Table.feature` output, verified bit for bit (the whole matrix in the test, sampled rows on Colab);
* every unit calls the trainer's `Experiment.nested` / `metrics_main` / `logo`;
* final G3/G4 come from the trainer's `VT.final` on units computed by those same methods.

**Switching from revision 1 while cell 9 is running:**
1. Runtime > **Restart session**. Do not choose "Disconnect and delete runtime": the staged features in `/content` stay. Restarting kills the kernel and its worker processes. At most the units in progress are lost (≤ 1 per worker); every saved unit stays.
2. Upload the r2 package and notebook (A1, A2 below).
3. Open the r2 notebook on the same runtime and **Run all**. Cell 6 sees the staged files and copies nothing again; cell 5 shows the units already saved per pending candidate.

## What the CPU notebook does and does not do

**Does:** it finishes the approved Day-3 sequence from the saved candidates:
* stage 1b: best CLIP feature + DINOv2, 4 C values;
* stage 2a: MLP and HGB (LR is reused);
* stage 2b: CF exclude and cap25 (include is reused);
* stage 2c: the shared head;
* selection;
* final G3/G4;
* probes;
* the threshold audit and the consolidated metrics.

Each candidate is split into **units**: the main nested run plus one LOGO run per modern family, 30 fits each. Each unit is saved to `day3/train/cpu_units/` when it finishes. A candidate JSON is written only when all its units exist, with the same fields as the trainer's own (plus a `compute` provenance block). The trainer's `VT.run` then reuses it and never refits it.

**Proven on synthetic data** (`tests_v3_day3_cpu.py`):
* the scheduler's candidate files, selection, G3, G4, probes and `chosen_outer_scores.npz` are identical to the trainer's own in-process run;
* the feature cache equals `Experiment.X` bit for bit, and a corrupted cache is refused;
* a second `run_final` computes nothing and gives the same G3;
* deleting one unit recomputes only that unit;
* a differing parity record stops the run;
* the threshold audit detects a corrupted threshold.

**Does not:**
* load CLIP or DINOv2;
* read an image;
* extract features (the 184,047 rows are reused);
* regenerate data;
* touch calibration, dev_eval, the pilot or V2 sealed data;
* change a threshold rule;
* compute any candidate outside the approved order.

**Two rules added for CPU, both stated in the code:**
1. **One thread per worker process.** MLP results (torch) change at the floating-point level with the thread count; the synthetic test showed this. Fixing it at 1 makes every unit reproducible on any machine. Parallelism comes from the processes instead.
2. **CPU/GPU parity before any new candidate (cell 8).** The stage-1 best CLIP candidate's main nested run is recomputed with sklearn LR and compared with the saved GPU (TorchLR) result. Both minimise the same objective, and the approved spec names sklearn for CPU.
   * **identical** or **within_tolerance** (every |Δ rate| ≤ 0.005): the run continues.
   * **differs**: the notebook stops. Send `day3/train/cpu_parity/*.json`; you decide whether the remaining LR candidates may run on CPU.

## A. Before you start (laptop / Drive, about 5 minutes)

| # | Action | Check |
|---|---|---|
| A1 | Upload `indicator_v3\colab\dist\indicator_v3_package_d3cpu_r2.zip` to `MyDrive/AAWF_indicator_v3/`. **Keep** `indicator_v3_package.zip` (f50169bb) there; it is not replaced. | Cell 2 prints `package sha256 9cb2963f…` |
| A2 | Upload `indicator_v3\colab\V3_Day3_CPU_Resume_r2.ipynb` and open it in Colab | – |
| A3 | Runtime > Change runtime type > **CPU**. Choose High-RAM if your plan offers it: more cores means more parallel workers. | Cell 1b: `GPU: none (expected)` |
| A4 | Drive free space ≥ 100 MB (results are JSON; the units are a few MB) | – |

## B. Run: Runtime > **Run all**. After a disconnect, reconnect and Run all again; saved work is skipped.

| Cell | Does | Expected | Stop if |
|---|---|---|---|
| 1, 1b | Drive; versions; CPUs, RAM, disk | `GPU: none (expected)`, RAM ≥ 11 GB | assert |
| 2, 2b | Package verified, extracted; trainer sha256 | `package sha256 9cb2963f…`, `v3_train.py 676e324c…` | wrong sha |
| 3 | Synthetic self-test (CPU) | `7/7 passed` (about 2–5 min) | anything else |
| 4 | Recorded state from the GPU session: approvals; preflight PASS 184,047 rows; E1 confirmations; feature folders complete; `families.json` valid and written by the same trainer | the modern family list, the A1 primary list, `universe rows` | assert: send the printed block |
| 5 | **Status of the saved candidates** (M, minimum and worst family, FPR per source, V3-F TPR, all-full TPR), the next approved step and the units already saved per pending candidate | 16 (or more) valid candidates, 0 invalid files, `NEXT: …`, e.g. `combined:…|C0.0001…: 2/14 units saved` | invalid files |
| 6 | Feature arrays staged from Drive to local disk | 5 folders (+ any `supp_*`) | – |
| 7 | The trainer's own checks without fitting: criteria and spec approval, code integrity, E1, preflight on the staged folders, family lists equal to the first run | the `[families] …` line | any error |
| 8 | **CPU/GPU parity** (once; skipped when its record exists) | `verdict identical` or `within_tolerance` | `ParityStop`: send `day3/train/cpu_parity/*.json` |
| 9 | **Remaining candidates** in spec order, as units in parallel single-thread workers. Per stage: a `[cpu] prepare …` line (table, cache, timing fits in s/fit), then `[cpu] N worker(s) … ALL remaining Day 3: a–b h …` | one `[cpu]   unit …: N s` line per unit (pure compute) with the time left for the stage; one `[cand] …` line per candidate followed by the updated all-stage forecast; finally `all candidates present` | an error: send it |
| 9b | (optional, any time) forecast from saved files | JSON: `scenarios_h`, `range_h` | – |
| 10 | Selection by `VT.run` (no refit); final units in parallel (`[final]   unit deg / gan … / probes`); the trainer's `VT.final` on them | `[select] chosen …`, `[G3] …`, `[G4] …` | `a candidate was added …` |
| 11 | Threshold audit and consolidated metrics | `threshold audit pass: True`, every fold `reachable True`, the DAY3_METRICS table | `pass: False`: send `threshold_audit.json` |
| 12 | `DAY3_SUMMARY.md` and `day3_results.zip` | `written …/day3_results.zip` | – |

**Send back:** `MyDrive/AAWF_indicator_v3/day3_results.zip`, which goes to `indicator_v3\results\day3\`. It holds JSON and tables only, with no images and no identifiers:
* candidates;
* parity;
* selection;
* G3/G4;
* probes;
* the threshold audit;
* the consolidated metrics;
* timings.

## C. Estimated runtime, RAM and storage (CPU runtime, 0 compute units)

**Basis:**
* Single-thread fits measured on this laptop at the real size (17,600 fitting rows × 3,072 dimensions, embedding-like synthetic data; universe about 90,000 rows):
  * LR 0.9–2.1 s;
  * HGB 5.4 s;
  * MLP 30.7 s (linear in dimensions: about 15 s at 1,536).
* A unit is 30 fits, about 25 outer-fit equivalents; a candidate is 14 units (13 modern families + main).
* Standard Colab = 2 vCPU = **1 physical core**. Each of the 2 workers runs at about 0.4× a laptop core (hyper-threading + a slower core): **about 2.4× the laptop time per unit**, and about 0.85 laptop cores of total throughput.

Per candidate, wall time on standard Colab (2 workers):

| Candidate | Unit | Candidate (14 units) |
|---|---|---|
| LR (3,072 d) | 1–2 min | 10–15 min |
| HGB | about 5 min | about 35–40 min |
| MLP, 3,072 d (W1 = combined) | about 28 min | **about 3.3 h** |
| MLP, 1,536 d (W1 = CLIP-L/14 multi) | about 14 min | about 1.7 h |

Total remaining from the first combined candidate (including about 5–8 min of preparation per stage and the final). The stage-2a MLP candidate is part of the approved spec and is always computed:

| Stage-2a winner | Standard Colab (2 vCPU) | 8 vCPU / 4 physical cores |
|---|---|---|
| LR | **≈ 5–6.5 h** (W1 combined) / ≈ 3.5–4.5 h (W1 CLIP multi) | ≈ 1.5–2 h |
| HGB | ≈ 7–8 h / ≈ 5–6 h | ≈ 2–2.5 h |
| MLP | **≈ 16–18 h** / ≈ 9–10 h | ≈ 4–5 h |

Uncertainty is about ±40%: real fitting-row counts and the Colab CPU model are not known here. **The run calibrates itself.** Within about 10 minutes of starting cell 9, the `ALL remaining Day 3` line gives the forecast for this runtime, from real timing fits. After every candidate it is updated from measured units. Cell 9b prints it at any time.

**Sessions:**
* A free CPU session lasts at most about 12 h and disconnects when idle; keep the tab open.
* The LR and HGB paths fit in one session. The MLP path needs two. Nothing is lost: units resume.

| Resource | Need |
|---|---|
| RAM | Per worker about 1.5 GB (table) + about 1.3 GB (fitting copies at 3,072 d), plus one shared cache (≤ 1.1 GB per feature, in the page cache). Workers = CPUs, limited by available RAM. **Standard 12.7 GB runtime → 2 workers, peak ≈ 7–8 GB.** |
| Colab local disk | ≈ 3 GB staged arrays + ≤ 2.5 GB `/content/xcache` |
| Drive | < 60 MB added (units, final units incl. one about 2 MB `.npz`, candidates, gates, `chosen_outer_scores.npz`, zip) |
| GPU / compute units | **none** |

**If the forecast is too long for you, the options are not automatic and need your decision:**
* (a) a runtime with more cores: the scheduler uses all of them, and the results are the same;
* (b) run the same scheduler on this laptop (4 physical cores, about 3–4× standard Colab). This needs the staged features copied locally; not prepared;
* (c) the original approved GPU notebook for the remaining candidates (TorchLR / MLP on CUDA), which costs compute units.

## D. After the run

* **Day 3 review** on the laptop: read `results/day3/`, record `DAY3_REVIEW.md` with every G3/G4 verdict as computed, and update `V3_COMPLETION_PLAN_DAY4_7.md`.
* **Then Day 4:**
  * a Day-4 spec, for your approval before any fit;
  * the GPU need for the patch features, which is not scheduled.
