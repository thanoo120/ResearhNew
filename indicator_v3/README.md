# AAWF AI Indicator V3: development folder

Development prototype, separate from V1 (`../indicator_v1/`) and V2 (`../indicator_v2/`, the thesis checkpoint). Those folders, `../v2_final_results/` and `../thesis_draft/` are never modified. Read `PROTOCOL_V3_DEV.md` first.

| Path | Contents |
|---|---|
| `PROTOCOL_V3_DEV.md` | 7-day development protocol: rules, diagnosis hypotheses, data plan, conditions, selection, gates, pilot, resources, access |
| `config/v3_dev_criteria.json` | Nine go/no-go gates G0–G8, draft 3 with exact calculation rules (pending owner approval; fixed before Day 3) |
| `config/v3_pilot_design.json` | Preliminary independent pilot, draft 2 (APPROVED 2026-12-14): 360 images in 6 groups (PA 120; PF_seen, PF_unseen, PP 60; GH, GM 30), unseen conditions, indicators P1–P7 |
| `V2_REUSE.json`, `tools/vendor_v2.py` | Byte-exact V2 code copies and their hashes; `--check` lists diverged copies |
| `v3guard.py` | Refuses sealed, evaluation, pilot and restricted paths for every development read |
| `processing/conditions_v3.py` | V3 conditions: WebP/AVIF training augmentation; pilot-only unseen conditions |
| `diag/day1.py` | Day 1: reusable-feature inventory and V2 photo-failure diagnosis (CPU, resumable) |
| `laptop/export_v2_sealed_exclusions.py` | **Owner runs:** hash/ID-only exclusion list from the V2 sealed manifest |
| `colab/build_v3_package.py`, `colab/dist/` | Colab package and notebooks pinned to its sha256 |
| `tests_v3_day1.py` | Synthetic tests (guard, conditions, diagnosis, safe search, V2 copies): 5/5 |
| `results/day1/` | Day 1 diagnosis results (owner run 2026-12-13, package `091e9334…`, kept in `colab/dist/frozen_day1_091e9334/`) |
| `config/v3_dataset_rules.json` | Frozen dataset selection rules (approved strategy, 2026-12-14): counts, salts, model pins, history matching, roles |
| `config/approvals_v3.json` | Owner decisions with file hashes; builders refuse unapproved or changed files |
| `v3data.py` | Day-2 builders: `Pilot` (build and seal) and `Dev` (sources, prompts, OpenFake pairs, timed smoke, full run, G1/G2) |
| `v2data.py`, `v1_datagen.py`, `eval/check_candidate.py`, `config/v2_test_exclusions.json` | Byte-exact V2/V1 data code and exclusion list (V2_REUSE.json) |
| `tests_v3_day2.py` | Synthetic Day-2 tests (pilot + development end to end, gates, approvals): 5/5 |
| `colab/V3_Day2_Pilot.ipynb`, `colab/V3_Day2_DevData.ipynb` | Day-2 notebooks pinned to the package sha |
| `DAY2_RUNBOOK.md` | Day 2 execution instructions (pilot build and seal, development data); starts only after both approvals |
| `AUDIT_HISTORY_V3.md` | Append-only record of access incidents and corrective actions (AUD-V3-001 to 004) |
| `tools/safe_find.py` | Repository search that prunes protected folders before opening them |
| `results/day2/DAY2_REVIEW.md` | Review of the Day-2 results (counts, hashes, FLUX shortfall handling, pilot seal, G2 controls, GPU/storage/cost) |
| `DAY3_RUNBOOK.md`, `colab/V3_Day3.ipynb` | Day-3 execution instructions and notebook (package a805840c…); remaining GPU and revised schedule |
| `config/v3_day3_spec.json` | Day-3 training specification (PROPOSED; model fitting refuses until the owner approves its sha256) |
| `features/run_extract_v3.py` | Day-3 extraction: V3 store under K_TRAIN_V3 (native path) and the 6 new codec conditions for the V2 development images |
| `global_head/v3_train.py` | Day-3 global photo head: candidates, CF include/exclude/cap25, nested thresholds, LOGO, staged selection, G3/G4, probes |
| `global_head/v3_preflight.py` | Day-3 data reconciliation before any fit (counts, alignment, duplicates, labels, 18 conditions per image, planned families) and recovery of missing rows only (incident D3-001) |
| `config/v3_criteria_amendment_A1.json` | Owner-approved (2026-12-16) post-data, pre-model-fitting amendment of G3 (b): primary families with >= 30 distinct images; original rule reported beside it |
| `eval/v2_threshold_check.py` | Read-only check of the frozen V2 photo operating point on its own scale (V2 development records only) |
| `eval/v2_comparator.py`, `eval/families_v3.py` | Frozen V2 photo comparator (sha-verified) for G3 (d)/(e); criteria family rule |
| `vendor_v1/ai_detection_module/` | V1 forensic module (config.py, features_forensic.py), byte-exact, as in the V2 package |
| `tests_v3_day3.py` | Synthetic Day-3 tests (extraction, trainer rules, end to end): 8/8; `--fast` 7/7 for Colab |
| `colab/dist/frozen_day2_25cb5b3d/` | Day-2 package and notebooks, kept pinned |
| `_versions/` | Earlier drafts of the protocol, criteria and pilot design (never edited) |

Tests: `..\.venv\Scripts\python.exe tests_v3_day1.py`
