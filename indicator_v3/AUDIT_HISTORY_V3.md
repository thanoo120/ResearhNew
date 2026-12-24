# V3 audit history (append-only)

Records every access incident, deviation and corrective action in V3 development. Entries are never edited or deleted; a correction is a new entry.

Protected material means:
* the V2 sealed test (`v2_final_results/sealed_v2/`);
* the V2 per-image evaluation outputs (`v2_final_results/eval_v2/`);
* restricted research data (`frozen_test_split`, TGIF testing, `tgif_sample`, `pilot_plan`);
* F-series held-out and testing material (`*testing*`, `experiments/r3d8|r3d9/laptop/raw`);
* V1 held-out records.

The thesis audit history (`docs/thesis_preparation/13_RESEARCH_AUDIT_HISTORY.md`) belongs to the frozen thesis checkpoint and is not edited. V3 incidents are recorded here.

| ID | Date found | Date of access | What happened | What was accessed | What was shown or used | Assessment |
|---|---|---|---|---|---|---|
| AUD-V3-001 | 2026-12-13 | 2026-12-13 (Day 1, final protection check) | Claude ran `find v2_final_results thesis_draft -newer indicator_v3/V2_REUSE.json -type f -not -path "*sealed*"`. `-not -path` only filters the printed results: `find` still descended into `sealed_v2/` and `eval_v2/`. | Directory entries of `v2_final_results/sealed_v2/` and `eval_v2/` were enumerated and their modification times read (`stat`). No file was opened, read or hashed. | Nothing was printed (no file was newer). Nothing was recorded or used. | Breach of the rule "never list sealed_v2". Reported to the owner the same day. |
| AUD-V3-002 | 2026-12-14 (session review) | 2026-12-13 (read-only V3 assessment) | Claude ran `grep -rl -i "blockchain" --include=*.py --include=*.sol --include=*.js .` from the repository root. Excluded folders were filtered from the OUTPUT (`grep -v`), not from the traversal. | Every directory of the repository was traversed, including `sealed_v2/`, `eval_v2/`, the restricted `data/` folders, F-series testing folders and V1 held-out folders. Only files named `*.py`, `*.sol` or `*.js` were opened and searched for the word. Image, manifest and score files do not match these names, so they were not opened. | Nothing was printed. Nothing was recorded or used. | Breach of the traversal rule. Not reported on the day: found by the 2026-12-14 review. |
| AUD-V3-003 | 2026-12-14 | 2026-12-14 (verification of the corrective tool) | The first repository-wide verification of `tools/safe_find.py` used the protected list of the time. That list lacked the F-series `testing_candidate` folders under `experiments/*/laptop/raw` and `*/colab_sim/*_raw/`. | The contents of 7 `testing_candidate*` folders were listed (twice: the verification and a follow-up keyword check). Only `*.py` files there would have been opened for the word search. | The 7 folder paths were printed; no file name inside them was printed. Nothing was used. | Gap in the protected list. Fixed: any folder name containing "testing" or "held_out" is now protected (`v3guard.py`), and `experiments/r3d8/laptop/raw` was added. |
| AUD-V3-004 | 2026-12-14 (session review) | 2026-12-13 (read-only V3 assessment) | Claude ran a ripgrep content search (`(?i)blockchain\|ethereum\|…\|watermark`) over the repository. It excluded `data/`, virtual environments, `v2_final_results/`, `thesis_draft/` and `docs/`, but NOT `experiments/`. | ripgrep traversed `experiments/`, including `experiments/r3d9/laptop/raw` (the mixed testing/validation folder of incident C, 2026-12-02) and the `testing_candidate` folders. It reads the start of each file to detect binary files and searches text files. | The 40 matches shown were all outside `experiments/`. Nothing from the protected folders was shown or used. | Breach of the "never access r3d9/laptop/raw" rule. Not reported on the day: found by the 2026-12-14 review. |

## Consequences
* No image, manifest row, score or result from any protected folder was displayed, recorded or used.
* No V3 design decision depends on these accesses. The V3 design rests only on:
  * the V2 development records;
  * the V2 aggregate results;
  * the Day-1 development diagnosis, which ran through `v3guard`.
* The V2 sealed evaluation (completed 2026-12-12) is unaffected: every access is later than its single run.
* F-series testing folders: only directory listings (AUD-V3-002/003) and possible binary-detection reads (AUD-V3-004) occurred. If F3 or another F-series test later uses these candidates, this entry must be disclosed with it.

## Corrective actions (2026-12-14)
1. **`tools/safe_find.py`:** decides from the path alone, BEFORE opening a directory, whether it is protected. A protected directory is never passed to `os.scandir`, never stat'ed inside and never content-searched. A protected start folder is refused.
2. **Tests:**
   * `t_safe_find_prunes_before_traversal` checks the pruning with an `os.scandir` spy: protected folders are never opened, including folders marked only by `SEALED.json`.
   * The repository-wide verification (`eval/safe_find_repo_verification_20261214.txt`) found **0 protected directories opened** out of 1,656 opened, with 22 pruned before traversal.
3. **`v3guard.py` rules extended:** "testing" and "held_out" in any folder name.
4. **Working rule for Claude, from 2026-12-14:**
   * repository-wide or multi-folder searches go only through `tools/safe_find.py`, or through Grep/Glob given an explicit path that is not a protected folder or its parent;
   * shell `find`, `grep -r`, `ls -R` and `du` are not used on the repository root, `data/`, `experiments/`, `v2_final_results/` or `indicator_v1/`;
   * filtering output (`grep -v`, `-not -path`) is never treated as exclusion.

## D3-001 (2026-12-17): execution incident, not an access incident
The Day-3 cell 11 run was made with session-side patches: `_check_conditions` replaced, images excluded dynamically. The training universe came out empty, `families.json` was written with empty family lists, and `fit_base` raised a TypeError. No protected data was accessed. Full record: `results/day3/INCIDENT_D3-001.md`. The invalid artifacts are preserved on Drive under `day3/train/incidents/D3-001/` by notebook cell 10a.

## AUD-V3-005 / D3-002 (2026-12-18): blocked access attempt to V1 held-out-split source images (refused by the guard)
| ID | Date found | Date of access | What happened | What was accessed | What was shown or used | Assessment |
|---|---|---|---|---|---|---|
| AUD-V3-005 | 2026-12-18 (owner report) | 2026-12-17/18 (Colab, `V3_Day3.ipynb`, package `69173020…`, cell 10c) | `PF.recover_missing()` passed 127 incomplete V2-reused images (each missing the 6 codec conditions: 762 rows, the D3-001 shortfall) to `features/run_extract_v3.run`. Their source images lie under `AAWF_indicator_v1/devgen/images/heldout/`. `run()` checks every row's path with `v3guard.check` before creating the output folder or opening any file, and the guard raised `PermissionError` on the first one. | **No file under `devgen/images/heldout/` was opened, listed or stat'ed**: `v3guard.reason` refuses a `heldout` path component before any filesystem call, and no output folder was created. Metadata only: the 127 rows of the V2 feature index `features/v1_250src/index.jsonl` (file path, sha256, V1 split, labels), which V3 reads as approved V2 development data. | The PermissionError printed one held-out source path. Cell 10b of that package printed up to 20 incomplete-image identities; these are V2 file paths and, for these images, V1 held-out-split paths. `day3/preflight/preflight.json` on Drive lists the 127 identities (not copied to the public results). No image, score or result of the V1 held-out evaluation was shown or used. | Guard worked as designed; recovery code was wrong to plan protected sources. Cause and resolution below. |

**Cause.** Two approved V3 rules conflict for these images:
* `config/v3_day3_spec.json` (APPROVED `4b0bde83`) counts all 1,000 V2 `v1_250src` images as reused V2 development data (3,750 V2 image rows, 3,749 distinct sha256) and asks for 6 codec conditions from their stored files.
* `PROTOCOL_V3_DEV.md` §3 and `v3guard.py` refuse any `heldout` path and protect "V1 held-out records".

The frozen V2 protocol used all 250 V1 sources, including the 34 sources of the V1 held-out split, as V2 development data after the single V1 held-out evaluation (`PROTOCOL_V2.md` data table; `indicator_v2/feasibility/sim_decision_layer.py`). The V1 devgen records give the split sizes: `verification.json` `groups_per_split` 178 / 38 / 34, and 238 non-Kandinsky, non-V rows under `images/heldout/`, computed from aggregate counts only. V3 never re-examined that V2 choice.

**Already in V3 (disclosed):**
* The 15 reused V2 feature rows of these 127 images (1,905 rows) are in the staged V3 training table (`v2_v1_250src`).
* The same rows were in the Day-1 diagnosis (56,250 rows, descriptive).

They entered through the approved V2 development reuse, not through a read of protected folders. No V3 model has been fitted (D3-001).

**How the 873-image codec folder was made.** The existing `day3/features/v2ext_v1_250src` holds 873 images (5,238 rows), not 1,000. 185,952 = 107,964 + 16,500 + 5,238 + 56,250. The shipped `run()` refuses the whole job if any row is protected, so this folder must have been built from a filtered row list in the patched D3-001 session. Cell 10b-audit checks this from `args.json` `rows_sha256`: the folder should match "eligible_rows_only".

**Corrective actions (local source; package rebuilt; guard unchanged):**
1. `global_head/v3_preflight.py`:
   * `partition_by_guard` / `source_guard`: path-only classification.
   * `protected_source_audit`: counts only, no file names.
   * `recover_missing` passes only eligible rows to the extractor, then raises `OwnerDecisionRequired` for refused sources. Nothing is silently excluded.
   * Exclusion happens only through an owner-approved amendment, `eligibility_amendment()`.
2. `global_head/v3_train.py`: `Table.excluded` mask and universe `& ~excluded`, active only under an approved E1. `families.json` records the E1 state.
3. Notebook:
   * cell 8 never passes refused sources;
   * cell 10 prints the E1 status;
   * cell 10b no longer prints identities;
   * new cell 10b-audit;
   * cell 10c stops with the owner-decision message.
4. Test `t_protected_source_guard_and_e1`: the held-out files do not exist in the test, so any read would fail; a spy asserts that no held-out path reaches the extractor.
5. Proposed `config/v3_eligibility_amendment_E1.json` (PROPOSED, **not approved**): exclude the V1 held-out-split images from all V3 development use, with all their rows.

**Not changed:**
* `v3guard.py` and the protected folders: none renamed or copied;
* every extracted feature folder and checkpoint;
* the D3-001 records;
* V1, V2, F3, the V3 pilot and the thesis checkpoint;
* the criteria, A1, the spec and the targets.

Record: `results/day3/INCIDENT_D3-002.md`.

## E1 approval (2026-12-18): post-data, pre-model-fitting eligibility amendment
* **The owner approved V3 Eligibility Amendment E1 on 2026-12-18.** File `config/v3_eligibility_amendment_E1.json`, sha256 `915fd9e75a7b70df78f249aa41b85ee9690465a98ec5261cdbc656fa693ea6f2`, unchanged since it was proposed and now read-only. The approval is recorded in `config/approvals_v3.json`. It excludes the 127 V2-reused V1 held-out-split images and their 1,905 reused feature rows from all later V3 development. No V3 model, candidate, threshold or gate result existed at approval.
* **Disclosure.** The Day-1 diagnosis (2026-12-13, 56,250 rows) used these 1,905 rows as V2 development data. That diagnosis is kept unchanged; it is not re-run or edited. The excluded features were therefore used once before the exclusion, descriptively, in Day 1.
* **The owner's pre-fit conditions are enforced as hard stops before any fit:** cell 10b-audit, the confirmation block at the end of cell 10c (`day3/preflight/e1_prefit_confirmations.json`) and the trainer's own preflight. The conditions are:
  1. 127 excluded images and 1,905 rows;
  2. no other held-out-split row remains, and no remaining image shares a sha256 or a source group with an excluded image;
  3. the duplicated sha256 has no label, role or fold conflict, and is weighted once (`Table.dup_drop`; the rows stay in the table);
  4. the table holds 184,047 rows, every image has all 18 conditions, and all 5,998 V3 images are unchanged;
  5. each of the five planned families has ≥ 30 distinct train-role images.
* **Unchanged:** `v3guard.py` (`a4d5bf64…`), the criteria, A1, the spec, the targets, every feature folder, and the V1 and V2 records.
* **Packages:** final package `f50169bb…`. Earlier packages are preserved in `colab/dist/frozen_D3-001_69173020/` and `colab/dist/frozen_D3-002_pre_E1_6fdc1a8b/`.

## AUD-V3-006 (2026-12-20): one V1 held-out file path displayed from an authorised aggregate file
| ID | Recorded | When / where | What happened | What was accessed | What was shown / used | Assessment |
|---|---|---|---|---|---|---|
| AUD-V3-006 | 2026-12-20 | 2026-12-20, read-only supervisor model-evidence audit (`docs/supervisor_model_evidence/`), V1 evidence extraction (a sub-agent of Claude) | `indicator_v1/data_dev/colab250/devgen/verification.json` is an authorised aggregate QC file. It was opened by exact path, and its contents were printed. Its `provenance_incomplete_flagged` list contains one V1 held-out-split file path: a source id plus a `P_kandinsky_*` file name. | Only `verification.json`. **No held-out file or folder was opened, listed or stat'ed.** `heldout_scores.jsonl`, `v1_heldout_run.log` and held-out images were not accessed. | The one path appeared in the working output of the audit. It was **not** copied into any audit deliverable: the 5 files in `docs/supervisor_model_evidence/` were screened and contain no held-out file path. Nothing was used. | Minor display incident. Cause: the JSON was printed without first checking its list fields for held-out identifiers. Corrective rule: print only counts from QC/verification files, never their identifier lists. |

## D3-003 (2026-12-22): laptop-vs-Colab HGB unit difference; scope of the local parity gate (execution record, not an access incident)
**Context.** Day 3 is being finished on the owner's laptop (Windows, i7-1165G7, CPU, 1 thread per worker; `laptop/day3_local`, r2 package `9cb2963f…`, trainer `676e324c…` unchanged).

**State before the run:**
* 23 saved candidates and 326 of 360 units;
* stage 2a already decided on the saved Colab results by `VT.pick`: winner MLP. The M values were MLP 0.5694, LR (C 0.001) 0.5004 and HGB 0.2485.

**Local parity check.** `d3local.parity` has two parts. Only the first is part of the approved r2 procedure:
1. CR.parity's rule, which is part of r2: CPU recomputation vs the saved GPU candidate. Result: identical.
2. A stricter laptop-only addition: one saved Colab CPU unit per classifier recomputed on the laptop (tolerance 0.005, unchanged). Results:
   * LR: identical;
   * MLP: identical;
   * **HGB, chroma LOGO unit: differs**. Colab flagged k = 2 of 14 images, the laptop k = 3. That is |Δrate| 0.0714, and the thresholds are up to 0.54 apart.

**Diagnosis** (`local_day3/day3/train/cpu_parity_local/hgb_diagnosis.json`; `laptop/day3_local/diag_hgb_parity.py`). Every recomputation was in memory only: no checkpoint was written or deleted. All runs used the same feature cache, verified against `Table.feature`, and the same universe, folds and seeds (PCA and HGB `random_state` 0, no early stopping).

| Variant (laptop) | k / 14 | Max threshold change |
|---|---|---|
| A: baseline, 1 thread | 3 | 0 vs the local record (repeatable) |
| B: 2 BLAS/OpenMP threads, nothing else changed | 3 | 0.44 vs A |
| C: inputs × (1 ± 2⁻²³), about 1 float32 ulp, seed 1 | **2** (= Colab) | 0.24 vs A |
| D: as C, seed 2 | 3 | 0.28 vs A |
| E: LR, perturbation C | 3 (= Colab) | 0.000 vs Colab |
| F: MLP (cf-cap25), perturbation C | 5 (= Colab) | 0.010 vs Colab (thresholds ≈ 6) |

**Cause.** The HGB pipeline is numerically sensitive to last-bit floating-point differences. It runs float32 standardisation, then randomised PCA, then quantile histogram binning, then 200 boosting rounds. On one machine, changing only the reduction order (thread count) or applying a 1-ulp input change moves its thresholds by 0.2–0.4 and k between 2 and 3. Colab's value lies inside this same-machine spread.
* It is not a data, feature-order or seed error: LR and MLP reproduce Colab's counts under the same perturbation, and the GPU parity is identical.
* Library versions are not needed to explain it: the thread count alone reproduces the size of the difference. The Colab library versions were not recorded.

**Decision (smallest valid change; criteria, spec, A1, E1, tolerance and trainer unchanged):**
* The purpose of the laptop-vs-Colab check is that laptop units combined with Colab units come from equivalent computation.
* The record of that check now **gates only the classifiers the laptop will still fit**. `laptop_classifiers` derives them from the approved sequence (`CR.pending`) and the saved decisions, never from a parity outcome. The stage-2a winner is used once stage 2a is decided, plus LR for the final probes. Here that is {MLP, LR}, and both are identical.
* The CPU-vs-GPU record always gates.
* The HGB record is kept, logged and zipped as **informational**.

**Effect on selection.**
* No HGB unit remains, and none is recomputed or mixed. The 14 Colab HGB units and the HGB candidate are used unchanged, all computed in one environment.
* Stage 2a is unaffected: HGB trails MLP by 0.32 in M. Even if every one of the 13 LOGO families moved by one image (n = 10–248), M would change by at most 0.047. Ties go to the cheaper classifier, and HGB has the highest cost rank.
* Stages 2b, 2c and final use only MLP.
* **No amendment to the approved methodology or criteria is required.** This record discloses the change to a local, non-approved, stricter verification step.

**Reporting.** In Day-3 / thesis text, describe the HGB stage-2a result as "M = 0.25 (single Colab CPU run; HGB unit-level results are not bit-reproducible across machines; one-image variation per LOGO family)".

## D4-001 (2026-12-23): Day-4 V1 feature-file key collision and V1 P eligibility error (execution record; not an access incident)

**What the owner saw:**
* Extraction reported 100 % twice, yet every feature set stayed at 1,311/1,439 verified files.
* G5 then stopped with "s224: 128 images not extracted yet".

**Root cause 1: key collision.**
* `colab_day4_census.py` keyed V1 images as `cell/group`. One V1 source has up to 4 P variants (`P_sd2_fr`, `P_sd2_sp`, `P_sdxl_fr`, `P_sdxl_sp`).
* In the train role, 215 V1 P images shared 87 keys, and therefore 87 feature-file names.
* Each variant overwrote the previous one's file. The completeness check (image sha256 inside the file) then failed for all but the last writer. Every rerun recomputed the same 128 images and overwrote them again, so the count never moved.
* The 129 scheduled images versus 128 missing per set: in one key group, the surviving file belonged to different variants in different feature sets (an interrupted run had resumed mid-group). Two images were therefore missing in only some sets: 127 + 2 = 129.
* The extraction log counted work done in the loop, not verified files on disk.
* No V3 image and no V1 A image was affected: 1,195 of 1,195 verified.
* The G5 check worked as intended. It refused to evaluate an incomplete set, so no result was ever computed on wrong features.

**Root cause 2: eligibility error, found while investigating.**
* The census took every clean V1 P. In v1_datagen, `_fr` = **ai_regenerated** (the whole image passed through the VAE) and `_sp` = **ai_spliced**.
* The approved criteria (`photo_partial_positives`: "V3 P + V1 P (ai_spliced)") and the approved Day-4 spec ("V1 P (ai_spliced, with mask)") admit spliced only.
* 115 of 244 train-role V1 P images were ai_regenerated. The masks of those images do not describe their AI pixels.
* The correction applies the approved rule. The spec and criteria are unchanged.
* It was made before any G5 fit, result, selection or model existed. No evaluation output existed (`eval/`, `models/` and `results/` were empty).

**Fix (`laptop/day4_local/d4local.py`).**
* One unique key per image: V1 P keys carry the file variant. Loading refuses if two images would share a feature-file name, compared case-insensitively.
* `images()` excludes ai_regenerated V1 P. The Day-4 train set is 1,324 images (was 1,439), and `status` reports the 115 excluded.
* `save_feat` refuses to overwrite a file that holds another image's features, and verifies every file it writes.
* `extract` recounts verified files from disk at the end and stops if the set is incomplete. Progress lines show verified saved counts, and the % refers to the whole set.
* `require_complete` is a hard gate before `evaluate` and `fit_final`.
* `migrate_keys` moves old-name files, unchanged, to the unique name of the image whose sha256 they contain.
* The synthetic test now covers the real V1 layout, the exclusion, refusal on an incomplete set, migration and overwrite refusal. ALL PASSED.

**Preservation.**
* sha256 inventory of all 6,555 pre-fix feature files: `local_day4/logs/feature_inventory_before_D4-001.json`.
* 580 files were moved (116 per set: 74 spliced + 42 regenerated). 0 were unresolved.
* After the move, all 6,555 files are present with an identical sha256.
* The 42 regenerated files per set are kept but are not used.
* 55 spliced V1 P images per set had features that were overwritten, and they could not be recovered. Only those are recomputed.
* Two-image test: verified count went from 1,269 to 1,271 in every set, confirmed from disk.

**Effect.**
* Images, Day-3 results, the spec, the criteria, A1 and E1 are unchanged. The pilot was not accessed.
* The benchmark's time estimate was based on 1,439 images. The set is now 1,324, so the estimate is an upper bound.
* Calibration and dev_eval are scored on Day 5 under the same fixed key and eligibility rules (85 + 71 V1 P records in those roles shared keys too).

## D5-001 (2026-12-24): fusion read stage B scores before stage B had run

**What happened.** The approved Day-5 run finished stage A (3,461 of 3,461 units verified, 7.73 h). `fuse()` then stopped with FileNotFoundError on a `jpeg60.npz` file.

**Cause.** `fuse()` correctly required stage A only, but `local_scores()` always loaded the rows of BOTH stages. The existing logic test wrote both stages before calling `fuse()`, so it could not show the fault.

**Effect.** None on results. No fusion model, threshold or G6 output had been written. No stage B unit existed.

**Preservation.** sha256 inventory of all 3,461 files: `local_day5/logs/stageA_inventory_D5-001.json`. Verified read-only copy: `local_day5/backup/stageA_scores_D5-001.zip` (sha256 4afe0733...).

**Fix (`laptop/day5_local/d5local.py`, `run_day5_local.py`).**
* `local_scores()` takes an explicit row mask. It checks every requested unit first and loads nothing if one is missing or invalid.
* `fuse()` requests clean calibration rows only (1,706). dev_eval local scores are no longer opened during fitting.
* `g6()` requires, before loading any dev_eval score: full row coverage (817 negatives x 17 degraded conditions + clean), stages A and B verified, parity PASS, and a fusion model that matches its record and the approved spec.
* Stage B refuses to start without a valid fusion model.

**Tests.** New staged test `test_d5_order.py` and the existing `test_d5_logic.py`: PASS (synthetic scores). `fuse()` dry run on the real calibration scores, outputs in a scratch folder: completed, checks PASS; G6 refused because stage B is absent.

**Disclosure.** The dry run showed the calibration-role outcome before stage B: `global_only` is selected (TPR over all AI rows 0.517 vs 0.493, margin above the 0.01 tie rule) and the partial and full rules are both off. No dev_eval number was computed.

**Unchanged.** Spec 1.1, criteria, A1, E1, models, stage A scores, earlier results. The sealed pilot was not accessed.
