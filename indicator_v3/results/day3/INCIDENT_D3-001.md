# Incident D3-001: Day-3 cell 11 failed after session-side patches (2026-12-17)

**Reported by the owner on 2026-12-17.** The notebook was `V3_Day3.ipynb` with package `8f7a7505…`. This record was written on the laptop from the owner's report. The run's own logs and records on Drive are not available locally yet.

## What happened
1. Feature extraction finished: cells 7 and 8 completed. Cell 11 loaded **185,952 rows from 5 folders** covering **9,747 images**.
   * 9,747 is the expected number of distinct images: 5,998 V3 plus 3,749 unique V2 images.
   * **185,952 rows is not the expected number.** The approved spec gives 107,964 (v3_dev) + 22,500 (V2 codec extension) + 56,250 (V2 reused) = **186,714**, so 762 rows are unexplained.
2. The shipped trainer's completeness check (`Experiment._check_conditions`) stopped the run: some train-role images lacked some of the 18 K_TRAIN_V3 conditions.
3. In the Colab session, the check was then replaced (`VT.Experiment._check_conditions = relaxed_check`) and images were excluded dynamically ("two incomplete images", "185,922 CLIP feature rows loaded"). **That code is not part of the approved implementation.** It bypassed a scientific requirement of the approved Day-3 spec: every image has every training condition, and nothing is excluded without an owner decision.
4. With the patch in place, the training universe (train role × 18 conditions × kinds full/neg/graphic) came out empty. As a result:
   * `families()` found no full-AI image, so all five planned families showed 0 images and the modern, GAN, A1-primary and descriptive lists were all empty;
   * **`families.json` was written with these empty lists**: the shipped code did not refuse an empty list;
   * `_aug_rows` built the augmentation mask with `np.array([...])`. For an empty list that gives a float64 array, so `m &= ...` in `fit_base` raised `TypeError: ufunc 'bitwise_and' not supported`.

## Root causes (in the shipped code)
* **Unsafe mask construction:** the boolean mask could take a non-bool dtype when empty.
* **No validation before fitting:** empty or under-threshold family lists were accepted and saved. There was no reconciliation of rows against the approved counts and no guard against a modified trainer.
* **Incomplete images:** the reason is not yet known. The extraction code writes exactly images × conditions rows per shard and cannot skip one, so the 762-row shortfall must come from the folders on Drive. Cell 10b now finds it before anything is fitted.

## Was anything fitted or selected?
`candidate()` writes a candidate file only after both its nested run and its LOGO run have finished. `selection.json` is written only after stage 1 finishes. The failure happened in the very first `fit_base` call, so **no candidate, selection, gate or probe file can have been written.** The invalid `families.json` is the only training artifact expected. Cell 10a moves every training artifact present into `day3/train/incidents/D3-001/`, including any unexpected one, and records the sha256 of each file. Feature folders are never touched.

## Fixes (local source; package rebuilt)
| Problem | Fix |
|---|---|
| float64 mask | `_aug_rows` now uses `np.fromiter(..., dtype=bool)`. Every fitting mask is checked to be bool with the universe's shape. |
| empty universe | `Experiment` stops before any fit with a clear message if the universe has no full-AI or negative rows |
| invalid family lists saved | `families_valid()` requires a non-empty modern list, a non-empty A1 primary list and at least 30 distinct images for each of the five planned families. Otherwise nothing is written and nothing is fitted. An existing invalid `families.json` is refused until it has been quarantined. |
| silent data problems | `global_head/v3_preflight.py`, run by `VT.run` before anything else, checks: rows per folder and origin against the spec; every array's rows matching its index; each (image, condition) exactly once; labels consistent between V2 rows and their codec rows; all 18 conditions for every image; no store or V2 image absent; the planned family counts |
| missing rows | `recover_missing()` extracts **only** the missing (image, condition) rows with the approved extraction code, using the same conditions, the same path per origin and the sha256 checks, into `features/supp_*`. Nothing is excluded. If an image cannot be re-extracted, it stops for an owner decision. |
| session-side patches | `code_integrity()` stops the run if any trainer method or function has been replaced in the session |
| invalid record | `quarantine_invalid()` is the documented recovery: it moves the artifacts into `incidents/<id>/` with sha256 and a reason. It refuses to move a valid record. |

## Not changed
The G0–G8 criteria, amendment A1, the Day-3 spec (`4b0bde83…`), the candidate grid, the dataset selection, the targets, every extracted feature folder, the Day-2 data including the 298 FLUX images, V1, V2, F3, the pilot and the thesis checkpoint.

## Open items (needed from the Colab run)
1. The preflight report from cell 10b: which folder or origin lacks the 762 rows, and which images are incomplete.
2. Whether recovery succeeded (cell 10c), or whether some images cannot be recovered. That would need an owner decision, which has not been made.
