# V3 Day 2: review of the returned results (2026-12-16)

Reviewed by Claude from `results/day2/` (owner's `day2_dev_results.zip`: counts, timings, gates; no images, no identifiers). Nothing was rerun or changed. The pilot folder, the pilot identifier list and the V2 sealed list were not opened.

## 1. Approved configuration hashes (match)

| Item | Recorded (approvals_v3.json, APPROVED 2026-12-14) | Laptop file now | In the Day-2 run |
|---|---|---|---|
| `config/v3_dataset_rules.json` | b25cff7a13f4… | b25cff7a13f4… (read-only) | `day2_summary.approvals`: APPROVED b25cff7a13f4 |
| `config/v3_pilot_design.json` | 0cd51f174927… | 0cd51f174927… (read-only) | APPROVED 0cd51f174927 |
| `config/v3_dev_criteria.json` | c5ec4e42d252… | c5ec4e42d252… (read-only) | G1/G2 `criteria`: APPROVED c5ec4e42d252 |
| Package | 25cb5b3d75520557… | `colab/dist/frozen_day2_25cb5b3d/` (kept) | `day2_summary.package_sha256` = 25cb5b3d… |

The full run was confirmed by the owner after the smoke review (`full_run_confirmation.json`, 2026-12-16T05:01:42, smoke-report sha f80c520f…).

## 2. Dataset counts (consistent)

| Cell | n | train / calibration / dev_eval |
|---|---|---|
| A (authentic: 1,500 pair + 600 partial sources) | 2,100 | 1,237 / 411 / 452 |
| A_reenc | 600 | 356 / 119 / 125 |
| F (SDXL, PixArt-Σ, Playground v2.5, SD3.5-M 300 each; FLUX.1-schnell 298) | 1,498 | 881 / 292 / 325 |
| P (SD2-inpaint 300, SDXL-inpaint 300) | 600 | 356 / 119 / 125 |
| of_real (LAION 300, Pexels 300) | 600 | 353 / 119 / 128 |
| of_fake (52 open generators, ≤ 60 each) | 600 | 347 / 128 / 125 |
| **Total** | **5,998** | |

Cross-checks: the cells sum to 5,998. Each cell's role counts sum to its total. The G2 family sizes follow: oi_pairs 2,998 = 1,500 A + 1,498 F; oi_partial 1,200; oi_partial_reenc 1,200; openfake_pairs 1,200; photo_pooled 5,398 = 5,998 − 600 A_reenc. P has 300/300, so no inpainting was discarded after the black-output retry. The Day-3 notebook re-counts the store (cell 4) and stops if it is not 5,998.

## 3. The two missing FLUX.1-schnell images: handled as the frozen rules require

* **What happened.** FLUX generated 300 images (smoke 8 + full 292, `timings.jsonl`). Two failed the exclusion gate after generation. The gate is the rules' `open_images.near_duplicates` check (normalised-512 pHash within Hamming 8 of a registered image), applied by `v3data.Dev._gen` (`gate.check(..., register=True)`). That code logs each rejection in `day2_dev/rejected_generated.jsonl` and moves on. It never regenerates, re-seeds, replaces or pads.
* **Rule.** The frozen rules allow a second attempt only for black (safety-checker) inpainting outputs (`editors.settings`: one retry with the next seed). They allow a top-up only before generation, for prompt sources (`prompts.unique`). Neither applies to a generated full-AI image. The summary reports `F|flux_schnell 298`, which is reported, not padded, as the rules and the runbook state.
* **Decision: no change.** 298 stays. Generating two more images would be an unapproved protocol change.
  * The two paired authentic sources stay authentic negatives in their own groups and roles.
  * FLUX keeps 170 / 65 / 63 images across the three roles. The flux LOGO family stays far above the minimum of 30.
  * Nothing in G3–G6 depends on exactly 300 per generator.
* **Still to record.** The rejection reason category comes from `rejected_generated.jsonl` on Drive, which is not in the zip. Day-3 notebook cell 4 writes it, as counts by (generator, reason), to `day3/day2_shortfall_record.json`, which is included in `day3_results.zip`.

## 4. Independent 360-image pilot: sealed and protected

Evidence, all without opening the pilot:
* **The seal existed before any development data.** `Dev.__init__` refuses to run unless `v3_pilot_sealed/PILOT_SEALED.json` and the identifier-only `config/v3_pilot_exclusions.json` exist. The development notebook ran, so the pilot was sealed first.
* **The pilot's identifiers were registered in the development exclusion gate** (`day2_summary.gate_counts.v3_pilot`): 786 sha256, 485 source ids, 119 prompt ids, 483 pHashes.
* **G1 part A (development data vs pilot) is all 0:** pilot_sha256, pilot_ids_or_prompts and pilot_phash_le_8.
* **G1 part B (the pilot and its sources vs V1/external, V2 development and V2 sealed) is all 0.** All 8 counts are zero.
* **Protection going forward:**
  * `v3guard` refuses `v3_pilot*` folders and any folder holding `PILOT_SEALED.json`.
  * Every Day-3 reader passes the guard, which tests check (`t_extract_integrity_and_guard`, `t_guard_on_trainer_and_v2_bundle`).
  * No Day-3 file or notebook names the pilot folder. Day-3 cell 4 checks only that the hash-only record `day2_pilot_record.json` exists, and it sits outside the pilot folder.

Not reviewed here: `day2_pilot_results.zip` (pilot build counts and timings) is not in `results/day2/`. Please extract it to `results/day2/pilot/` for the record; the pilot's GPU time is not included in the costs below.

## 5. G2 positive control per required family (all valid)

| Family (criteria G2) | n | max(AUC, 1−AUC) | Limit | Positive control | Result |
|---|---|---|---|---|---|
| oi_pairs | 2,998 | 0.5149 | ≤ 0.60 | 1.0 (≥ 0.95) | PASS |
| oi_partial | 1,200 | 0.5154 | ≤ 0.60 | 1.0 | PASS |
| oi_partial_reenc | 1,200 | 0.5000 | ≤ 0.60 | 1.0 | PASS |
| openfake_pairs | 1,200 | 0.5000 | ≤ 0.60 | 1.0 | PASS |
| photo_pooled | 5,398 | 0.5123 | ≤ 0.60 | 1.0 | PASS |

* Exactly 0.5 for oi_partial_reenc and openfake_pairs is expected. History matching gives both sides identical size, aspect, format, quantisation estimate and subsampling, so the probe has nothing to learn. The control proves the probe would have found a planted shortcut on the same rows.
* **Metadata probe (descriptive, not gated).** AUC is 0.69 for oi_pairs, 0.67 for oi_partial and 0.58 for openfake_pairs. EXIF presence is 0 on the Open Images side, so the residual comes from other metadata (ICC / progressive flags of the authentic downloads).
  * Detectors never see metadata: normalise strips it, and V3 reads pixels only (rules `history_matching.consequence`).
  * It stays a documented residual, as the rules list it.
* G2 tests file properties only. The Day-3 probes (forensic16 and context/frequency statistics per source family, and real-source identity) are written to `day3/train/probes.json`.

## 6. Actual GPU hours, storage and compute

| | Plan (PROTOCOL §11) | Smoke projection | Actual |
|---|---|---|---|
| Development generation + inpainting | ≈ 4.5 GPU-h | 11.35 h remaining after the smoke | **9.973 GPU-h**: 35,151 s generation + 752 s model loading (smoke 0.45 h, full run 9.52 h) |
| Storage on Drive (`day2_dev`) | ≈ 5.5 GB | 8.96 GB | **8.894 GB** |
| Wall clock, full run | – | – | 2026-12-16 05:01 → 15:12 (10.2 h) |

Measured seconds per image on the L4 (full run): SDXL 12.1, FLUX.1-schnell 30.7 (float8 storage + CPU offload), PixArt-Σ 8.1, Playground v2.5 19.8, SD3.5-Medium 27.1, SD2-inpaint 4.2, SDXL-inpaint 14.5. The smoke over-projected SDXL (34 s/img, measured on a cold Dec-15 session).

Cost: the compute-unit rate was not entered in the smoke cell (`cu_per_hour: null`), so no measured figure exists.
* At the published L4 rate of about 4.8 units/h, the 9.97 GPU-h are about **48 compute units**.
* The billed runtime is longer, because the CPU stages (sources, captions, OpenFake) also ran on the GPU runtime.
* Please read the actual consumption from Colab (Resources) and send it; it replaces this estimate.

Overrun: generation took 2.2× the plan, mainly FLUX (offload) and SD3.5. The protocol's ≈13 GPU-h total (18 with reruns) is no longer realistic; see `DAY3_RUNBOOK.md` §4.
