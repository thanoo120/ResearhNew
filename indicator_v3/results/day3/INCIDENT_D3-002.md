# Incident D3-002: Day-3 recovery blocked by the access guard (V1 held-out-split sources), 2026-12-18

**Reported by the owner:**
* notebook `V3_Day3.ipynb`, package `69173020…`, cell 10c;
* 127 incomplete images × 6 codec conditions = 762 rows;
* `v3guard.check()` refused a source under `AAWF_indicator_v1/devgen/images/heldout/`.

**Audit entry:** `AUDIT_HISTORY_V3.md`, AUD-V3-005.

**Local evidence:** the V2 code and protocol, the V1 devgen aggregate records (`verification.json`, `qc.json`, and the manifest counted by split and path prefix only), and the V3 spec and protocol. No held-out image, score or result was opened.

## 1. Why the recovery list held V1 held-out paths
* **V2 reused the V1 held-out split.** The frozen V2 protocol (`PROTOCOL_V2.md`, data table) reads "V1 data | 250-source set, without Kandinsky and without V". V2 used all 250 V1 sources, including the 34 sources of the V1 held-out split, as development data. This came after the single V1 held-out evaluation; `indicator_v2/feasibility/sim_decision_layer.py` gives the reason: "Its single V1 evaluation is complete, so it is used here as ordinary DEVELOPMENT data for V2. It is never a V2 test set." V2's `rows_of(v1=True)` keeps the V1 split as `v1_split`, and each image path as `images/<split>/…` under `AAWF_indicator_v1/devgen`.
* **V3 counted the same images.** V3 reused V2's `features/v1_250src` folder (1,000 images). The approved Day-3 spec counts all 1,000 of them and asks for 6 new codec conditions from their stored files (`v2_ext`). V3's own access rule (`PROTOCOL_V3_DEV.md` §3, `v3guard.py`) refuses any `heldout` path. Neither V3 document examined this overlap.
* **How the gap arose and was hit.** The existing `day3/features/v2ext_v1_250src` folder holds 873 images: 185,952 = 107,964 + 16,500 + **5,238** + 56,250. The shipped `run()` refuses a whole job that contains a protected path, so the folder must have been built from a filtered row list. That most likely happened in the patched D3-001 session; cell 10b-audit confirms it from `args.json`. Cell 10b then found the 127 images without codec rows. Cell 10c passed them to the extractor, and the guard refused the first one.

## 2. Protected vs eligible (of the 127)
* **From the V1 devgen records (aggregate counts only):**
  * 250 sources: train 178, dev 38, held-out 34.
  * Of the 1,750 rows V2 could use (no Kandinsky, no V): 1,246 under `images/train/`, 266 under `images/dev/`, 238 under `images/heldout/`.
  * The guard refuses exactly the 238 held-out rows and none of the others. V2's `usage.json` kept 1,000 of the 1,750.
* **Expected:** all 127 incomplete images are V1 held-out-split images, and 0 are eligible. This fits the guard message and the arithmetic (873 + 127 = 1,000).
* **Confirmation on Drive:** the counts by folder, split, cell and role come from new cell 10b-audit (`day3/preflight/protected_source_audit.json`, counts only). The code stops if the guard-refused set differs from the V1 held-out split.

## 3. Protected material already in the V3 training table
| What | In V3? | Route | Status |
|---|---|---|---|
| V1 held-out **image files** (`devgen/images/heldout/`) | **No.** No V3 code opened, listed or stat'ed one. The guard refused before any read. | — | protected, never read |
| V1 held-out **results** (`heldout_scores.jsonl`, `v1_heldout_run.log`) | No | refused files | protected |
| V2 **feature rows** of the 127 images (15 conditions = 1,905 rows) | **Yes**: staged folder `v2_v1_250src`; used in the Day-1 diagnosis (descriptive) | approved V2 development reuse (frozen V2 protocol; V3 spec counts 1,000 v1_250src images) | authorised V2 development reuse, but in conflict with V3 §3. Not used in any fitted V3 model (none exists, D3-001) |
| V3 codec rows of the 127 images | No (0 rows) | — | — |

**The distinction.** The V2 reuse was explicitly authorised in V2: V1's held-out split was turned into development data after V1's single evaluation. A V3 read of the held-out folder was never authorised, and it was refused. Whether V3 keeps the V2-derived rows is the open decision (E1 below).

## 4. Reconciliation
| Quantity | Value | Explanation |
|---|---|---|
| V2 image rows | 3,750 = 2,750 traindev_v1 + 1,000 v1_250src | 56,250 / 15 V2 conditions |
| Distinct sha256 | 3,749 | One sha256 occurs twice among the 3,750 rows. The preflight identity is (folder, file), so both rows count; the expected rows use 3,750. Cell 10b-audit reports the pair's folders, cells, groups, roles and labels (no file names). |
| Spec rows | v3_dev 107,964 + v2_ext 22,500 + v2 56,250 = 186,714 | 5,998 × 18; 3,750 × 6; 3,750 × 15 |
| Found (D3-001) | 185,952 | v2ext_v1_250src 5,238 = 873 × 6; shortfall 762 = 127 × 6 |
| After E1 (if approved) | v3_dev 107,964 + v2_ext 21,738 + v2 54,345 = **184,047** | 3,623 V2 images × 6 and × 15. The 1,905 excluded V2 rows stay on Drive, masked. |
| Condition coverage | every remaining image × all 18 K_TRAIN_V3 conditions | checked by the preflight. No image runs with partial conditions. |

## 5. Recovery of eligible rows
`recover_missing` now:
* extracts only images whose source passes the guard;
* never passes a refused source to the extractor;
* stops afterwards with `OwnerDecisionRequired`.

The expected number of eligible incomplete images is 0, so nothing needs extracting. If the audit finds any, they are recovered first.

## 6. Proposed resolution: eligibility amendment E1 (for owner approval; NOT active)
`config/v3_eligibility_amendment_E1.json`:
* **What is excluded.** The 127 V2-reused images whose V1 split is `heldout` are excluded from all V3 development use, with all their rows.
* **Timing.** Post-data, pre-fitting; the rule comes from provenance only.
* **Smallest defensible option.** It keeps the guard intact and stays consistent with V3 §3. Every remaining image keeps all 18 conditions. It costs 3.4% of the reused V2 images (V1 A/N/P/F only). The five planned families are unaffected: SDXL loses at most a few of the 29 V1 F images.
* **Guards against a mistaken count.** The preflight and cell 10b-audit stop if the rule matches anything other than 127 images or 1,905 present rows. They also stop if the guard-refused set is not the held-out split.

Alternatives, not recommended:
* **B. A scoped guard exception** that reads the 127 files: it weakens the guard.
* **C. Keep the 15 rows without codec rows:** it breaks the all-18-conditions rule and keeps V1 held-out-derived data that V3 §3 protects.

**Activation, after the owner approves.** Add an APPROVED entry `eligibility_amendment_E1` with the file's sha256 to `config/approvals_v3.json`, make the file read-only and rebuild the package. Then resume from cell 10.

## 7–8. What was not done or changed
* No image excluded or fabricated.
* No guard change, no rename or copy of protected folders.
* No feature folder, checkpoint or D3-001 record touched.
* The current package and notebook are preserved in `colab/dist/frozen_D3-001_69173020/`.

## 9. Owner decision (2026-12-18): E1 APPROVED
* **Approval.** The owner approved E1 on 2026-12-18 as a post-data, pre-model-fitting eligibility amendment. The file is unchanged (sha256 `915fd9e7…`) and is now read-only; the entry is in `config/approvals_v3.json`.
* **Earlier use, disclosed.** The Day-1 diagnosis (2026-12-13) used the 1,905 now-excluded reused rows. That diagnosis is kept as it is. These features were used before the exclusion; they are not described as never used.
* **Pre-fit conditions, checked on Drive before cell 11 (any failure stops):**

| Condition | Where checked |
|---|---|
| exactly 127 excluded images, 1,905 reused rows | cell 10b-audit (`protected_images`, `protected_rows_in_staged_folders`); preflight (`amendment_E1`) |
| no other held-out-split image; no remaining image sharing a sha256 or source group with an excluded one; guard-refused set = held-out split | preflight `heldout_split_rows_remaining`, `excluded_related_remaining`; audit `protected_equals_v1_split_heldout` |
| duplicated sha256: no label conflict, no role / outer / inner fold split; weighted once | preflight `duplicate_sha256` (stops on conflict); trainer `Table.dup_drop` (second identity outside the universe; rows stay in the table) |
| 184,047 rows (107,964 + 21,738 + 54,345), all 18 conditions per image, 5,998 V3 images unchanged | preflight totals and completeness; cell 10c confirmations |
| five planned families ≥ 30 distinct train-role images | preflight `planned_five` (A1 rule) |

* **Release.** The final package is `f50169bb…`. Tests: Day 3 13/13 on the laptop, 12/12 `--fast` from the package; Day 2 6/6; Day 1 5/5; no V2 copy changed.
