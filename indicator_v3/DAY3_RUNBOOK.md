# V3 Day 3: execution instructions (feature extraction, global photo head, CF comparison, G3/G4)

**Status 2026-12-18, FINAL (E1 approved):** package **`f50169bb46ed28210e42378b746b2b59f67014b4b68581de95afd904f70c3f6c`** (56 members), notebook sha256 `949b26b09cb4a712d4bec5cec21eed56520f3187f4cb792f575c37287d94ff3d`.
* Eligibility amendment E1 was APPROVED 2026-12-18 (`915fd9e7…`). Nothing needs setting in the notebook.
* The pre-fit confirmations (cell 10b-audit and the end of cell 10c) must all be true before cell 11 runs.
* Tests: Day 3 13/13, `--fast` 12/12, Day 2 6/6, Day 1 5/5.
* The notes below about the `6fdc1a8b` package are superseded.

**Status 2026-12-18 (rebuild after incident D3-002, `results/day3/INCIDENT_D3-002.md`, AUDIT_HISTORY_V3.md AUD-V3-005):**
* Package **`6fdc1a8ba5c091456af8b482309810363d5a31d6bcfb2d262b7a3fda8d7b991d`** (56 members), notebook `colab/V3_Day3.ipynb` sha256 `0de676853a08911c3de5d180d6a6f884ba666c4920d68249ed0d633629cfff09`. The previous package and notebook are preserved in `colab/dist/frozen_D3-001_69173020/`.
* Tests: `tests_v3_day3.py` 12/12 (laptop), 11/11 `--fast` from the extracted package; `tests_v3_day2.py` 6/6; `tests_v3_day1.py` 5/5; `vendor_v2.py --check`: no V2 copy changed. `v3guard.py` is unchanged (`a4d5bf64…`).
* The 127 images that cell 10c could not recover are V2-reused images from the V1 held-out split. Their source paths are refused by the guard and are never read.
  * Cell 10b-audit counts them (paths only).
  * Cell 10c stops with `OwnerDecisionRequired`, after recovering any eligible rows.
  * Proposed eligibility amendment **E1** (`config/v3_eligibility_amendment_E1.json`, sha256 `915fd9e7…`) is **NOT approved**. It is activated either by the owner setting `APPROVE_E1 = True` in cell 10 (the record goes to `day3/e1_approval.json`), or by an APPROVED entry in `approvals_v3.json`. Then cell 11 trains on 184,047 rows.

**Status 2026-12-16 (final Day-3 build):**
* Day 2 is reviewed (`results/day2/DAY2_REVIEW.md`): G1 and G2 PASS; the hashes match; the 298 FLUX images are kept.
* Package **`691730208c49a9dffe9f061301ec7c0e52eb07b42e5ec32b64931cdca9bb3677`** (55 members), notebook `colab/V3_Day3.ipynb` (sha256 `e7a9d5ac9edbbe609e7f61ad42575805d250c6196a494b1e80076f456aef231b`). Rebuilt 2026-12-17 after incident D3-001 (`results/day3/INCIDENT_D3-001.md`).
* Tests: `tests_v3_day3.py` 11/11 (laptop), 10/10 `--fast` from the extracted package; `tests_v3_day2.py` 6/6; `tests_v3_day1.py` 5/5; `tools/vendor_v2.py --check`: no V2 copy changed.
* The Day-2 package and notebooks stay pinned in `colab/dist/frozen_day2_25cb5b3d/`.

**Owner decisions recorded 2026-12-16** (`config/approvals_v3.json`; both files read-only):
1. `config/v3_day3_spec.json` APPROVED (sha256 `4b0bde8306de749aafffc9cd8e2fc5cab3d51268225586e4ac47293f459159ad`).
2. `config/v3_criteria_amendment_A1.json` APPROVED (sha256 `ff5ed3c15da5e60120dcfacb369f7c0957516eeeedbd68da4f77cf66c706cc9b`): post-data, pre-model-fitting. Primary G3 (b) = modern families with ≥ 30 distinct eligible images (augmented versions not counted); targets 0.60 / 0.30 kept; families with 10–29 images descriptive; the original rule's verdict is reported beside it. The criteria file is unchanged (`c5ec4e42…`). The family lists are written to `families.json` before the first fit; a later run that would change them stops.

## Resuming after incident D3-001 (2026-12-17)
1. Upload the new package and notebook (A1, A2 below). **Do not reuse the patched notebook.**
2. In Colab: **Runtime → Restart session**. This clears every session-side patch and keeps `/content`, so the staged store and features stay. Then **Run all**.
3. Nothing extracted is redone. Cells 5–9 verify and skip, because cells 7 and 8 return immediately when `run_info.json` exists.
4. Cells 10a–10c then:
   * preserve the invalid `families.json` in `day3/train/incidents/D3-001/`;
   * reconcile every row (preflight);
   * extract **only** missing rows into `day3/features/supp_*`.
5. Cell 11 runs only if the preflight passes.
6. If cell 10c stops (a problem re-extraction cannot fix, or an image that cannot be re-extracted), send `MyDrive/AAWF_indicator_v3/day3/preflight/preflight.json`. No image is excluded without your decision.

## A. Laptop / Drive (owner, about 5 minutes)

| # | Action | Check |
|---|---|---|
| A1 | Upload `indicator_v3\colab\dist\indicator_v3_package.zip` to `MyDrive/AAWF_indicator_v3/`, replacing the Day-2 zip. The Day-2 copy stays on the laptop. | Cell 2 prints `package sha256 69173020…` |
| A2 | Upload `indicator_v3\colab\V3_Day3.ipynb` and open it with Colab | – |
| A3 | Drive space: Day 3 adds about 3 GB (`day3/features`). Colab local disk is used for staging (about 8 GB). | ≥ 5 GB free on Drive |
| A4 | Runtime: **L4 GPU, High-RAM if offered** (the feature tables need about 6–10 GB RAM) | – |

## B. Notebook `V3_Day3.ipynb`: Run all. After a disconnect, Run all again; finished work is skipped.

| Cell | Does | Expected | Stop if |
|---|---|---|---|
| 1, 1b | Drive; versions; GPU name; CPU count | `GPU: NVIDIA L4` | no GPU |
| 2 | Package verified and extracted | `package sha256 69173020…`, 55 files | wrong sha |
| 3 | Synthetic self-test (about 1–2 min) | `10/10 passed` | anything else |
| 4 | Approvals, Day-2 gates, store count, shortfall record | `approvals: {… 'APPROVED c5ec4e42d252' …}`, `store rows 5998`, a `rejected_generated` count for flux_schnell (2) | assert |
| 4b | **V2 threshold verification** (read-only: frozen bundle, V2 development fusion report, V2 out-of-fold scores) | `check1_same_threshold: true`, `reachable: false`, `rows_s_gt_t: 0` | send the block if `reachable` is true |
| 5 | Stages the store's originals locally (sha256 verified), about 10–20 min | `5998 originals verified`; images `5998 / 2750 / 1000` | a sha mismatch |
| 6 | **Timed extraction smoke** (32 images × 18 conditions) | `s_per_image`, `projected_total_hours` | projection > 6 h: send the block (or set `CONFIRM_EXTRACTION = True`) |
| 7 | V3 store: 5,998 × 18 conditions (native path), sharded on Drive | `107964 rows` | `integrity check failed` (store changed) |
| 8 | V2 images: only the 6 new codec conditions | `traindev_v1 16500 rows`, `v1_250src 6000 rows` | a sha mismatch |
| 9 | Stages the feature arrays locally (index sha256-verified against Drive; `supp_*` recovery folders included when complete) | 5 folders (+ any `supp_*`) | – |
| 10 | Verifies both approvals (spec, amendment A1) | `{'day3_spec': 'APPROVED 4b0bde8306de', 'criteria_amendment_A1': 'APPROVED ff5ed3c15da5'}` | PermissionError |
| 10a | Incident D3-001: preserves an invalid `families.json` (and any other training artifact) in `day3/train/incidents/D3-001/` with sha256 | the incident record, or `no incident record needed` | an error |
| 10b | **Preflight**: rows per folder and origin (v3_dev 107,964; v2_ext 22,500; v2 56,250), array alignment, duplicates, label consistency, all 18 conditions per image, no image absent, planned families ≥ 30 | `pass: true`; or the problems and the incomplete images | – (10c decides) |
| 10c | Recovery, only if 10b failed: extracts only the missing rows (`supp_*`), restages, repeats the preflight | `pass: true`, rows by origin as above | assertion: send `day3/preflight/preflight.json` |
| 11 | Families → stage 1 (20 LR candidates) → stage 2 (MLP, HGB, CF include / exclude / cap25, shared head) → final G3/G4 → probes | `[families] modern […]; … A1 primary […]; descriptive (10-29) […]; planned five {…}` (each of the five ≥ 30); one `[cand]` line per candidate; `[G3] …`, `[G4] …` | an error: send it |
| 12 | Summary and `day3_results.zip` | `DAY3_SUMMARY.md` printed | – |

If cell 11 says `trainer code replaced in this session`, restart the session; never patch `VT`.

**Send back** `MyDrive/AAWF_indicator_v3/day3_results.zip` (extract to `indicator_v3\results\day3\`). It contains:
* timings, the extraction smoke, the Day-2 shortfall record and the V2 threshold check;
* the feature `run_info` files;
* families, selection, probes, every candidate JSON, and G3/G4.

It contains no images and no identifiers.

**What Day 3 never does:**
* read the pilot, V2 sealed data or V2 evaluation outputs (`v3guard`);
* use calibration or dev_eval groups (Day 5) or any pilot outcome;
* write into `MyDrive/AAWF_indicator_v2/`;
* change the criteria.

G3/G4 failing does not stop the plan (criteria `stopping`); every failed gate is reported.

## C. What the code does (reference)
* `features/run_extract_v3.py`: V3 extraction.
  * V3 store: the condition is applied to the original at native resolution, then normalised (pilot path); the clean row is checked against the store's normalised file.
  * V2 extension: only 6 conditions, on the V2 stored files (as V2 did); each file's sha256 is checked.
  * Output is merged and verified by the unchanged V2 `run_extract.merge`.
* `global_head/v3_train.py`: Day-3 experiment.
  * Train role only, outer and inner group folds by hash, the criteria's nested threshold.
  * LOGO per modern family; the CF modes keep CF in every threshold and test.
  * Staged selection and the CF rule from the spec; G3 (a)–(e), G4 and the probes.
* `eval/v2_comparator.py`: the frozen V2 bundle (sha-verified) for G3 (d) and (e). At its original threshold the V2 photo head needs p > 1.0029, so G3 (e) reports 0 detections by construction.
* `eval/families_v3.py`: the criteria's family rule.
* `vendor_v1/ai_detection_module/`: the V1 forensic module, byte-exact (same sha as in the V2 package).

## D. Remaining GPU requirements and schedule (from the measured Day-2 runtime)

Day 2 took 9.97 GPU-h against a 4.5 h plan (2.2×). The estimates below are scaled to that; extraction is replaced by the cell-6 measurement.

| Day | Work | L4 runtime h (estimate) | Basis |
|---|---|---|---|
| 3 | Staging + extraction: 108k V3 rows + 22.5k V2 rows | 2–3.5 | CPU-bound (native conditions, AVIF, forensic16); GPU embedding ≈ 0.5 h |
| 3 | Training: 20 LR + up to 5 stage-2 candidates, each 30 × (1 + ~12 modern families) fits; final; probes | 2–4 | measured LR fit 0.3–2 s (laptop CPU); MLP ≈ 3 s, HGB ≈ 4–6 s per fit |
| 4 | Native-resolution patch features (2,100 images) + local branch, G5 | 2–4 | plan 2 h × overrun |
| 5–6 | Calibration (G6), fixed-weight fusion, runtime (G7), freeze (G8) | 1–2 | |
| 7 | Pilot scoring once (360 × 6 conditions) + V2 comparator | ≈ 1 | |
| **Remaining** | | **8–14.5 h ≈ 40–70 compute units at about 4.8 units/h** | |
| V3 so far | Day 2 development data: 9.97 GPU-h (≈ 48 units at that rate); pilot not yet reported | | |

Overall V3 GPU is expected to be about **19–25 L4 hours**, against the protocol's 13 (18 with reruns). Under PROTOCOL §13, Day 3 has slipped by more than half a day, so **Day 5 fusion is reduced to fixed-weight fusion only, and the pilot day is kept**.

| Day | Date (revised) | Work | Gates |
|---|---|---|---|
| 3 | 2026-12-17 | This notebook: extraction, global head, CF comparison | G3, G4 |
| 4 | 2026-12-18 | Native-resolution local/partial branch | G5 |
| 5 | 2026-12-19 | Calibration split, per-source thresholds, fixed-weight fusion | G6 |
| 6 | 2026-12-20 | Selection, laptop runtime, app, **freeze** | G7, G8 |
| 7 | 2026-12-21 | Single pilot evaluation, report | – |
