# AAWF AI Indicator V3: development protocol (7-day accelerated plan)

**Status: DRAFT 1, 2026-12-13.** The 7-day plan, the CPU diagnosis, data generation, feature extraction, training, development experiments, and WebP/AVIF augmentation are approved by the owner (2026-12-13).

Two parts are fixed only by a separate explicit owner approval:
* the development go/no-go criteria (§8): before any V3 candidate experiment (Day 3);
* the pilot design (§9): before the pilot is built (Day 2).

V3 is a **development prototype with a preliminary pilot**. It is not a confirmatory evaluation, and it does not change any V1/V2 result.

## 1. Relationship to V1 and V2

* **V2 is the thesis checkpoint** (submission 2026-12-15). Nothing in `indicator_v2/`, `v2_final_results/` or `thesis_draft/` is modified, and that includes:
  * the frozen protocol, models, thresholds and sealed data;
  * the final report and thesis documents;
  * Erratum E1.
* **Reused code** is copied into `indicator_v3/` byte-exact (`V2_REUSE.json`; all 22 copies equal the V2 model-freeze hashes). `tools/vendor_v2.py --check` lists any copy that later diverges, and every divergence is recorded in §10.
* **New V3 code** lives in new modules, for example `processing/conditions_v3.py` and `v3guard.py`.
* **Not used:**
  * V1 COCO-trained models (owner decision 2026-12-13);
  * COCO-derived data (V2 rule kept, so later F-series tests stay uncontaminated);
  * F3 and its approval gates (untouched).
* **V2 sealed data:** no V2 sealed image or per-image sealed result is ever read. The forbidden files are `sealed_v2/`, `eval_v2/v2_scores.jsonl` and `v1_scores.jsonl`.
  * V2 aggregate findings may motivate hypotheses only.
  * V3 development and pilot data exclude every V2 sealed image, source and prompt. They do this through a hash/ID-only list that **the owner** exports (`laptop/export_v2_sealed_exclusions.py`); Claude never opens it or the manifest.
* Nothing is committed or pushed.

## 2. Objectives and priorities
1. Photographic AI detection: fully AI-generated photographs, including generators outside training.
2. Partial AI detection (inpainted regions) in photos, then graphics.
3. Robustness to WebP/AVIF compression, using **unseen** pilot conditions.
4. Laptop CPU runtime of 6 s or less per image.
5. A frozen, working browser app.

Graphics full-AI detection (V2's working part) is kept as V2 had it unless a change is required by 1–4.

## 3. Data-access rules (enforced by `v3guard.py`)
Every V3 development read passes `v3guard.check`, and `safe_walk` never enters a refused folder.

**Refused folders:**
* `sealed`, `sealed_v2`, `eval_v2`;
* any folder holding `SEALED.json`;
* the V3 pilot (`v3_pilot*`, `PILOT_SEALED.json`) until the V3 freeze;
* `frozen_test_split`, `tgif*`, `pilot_plan`, `testing`.

**Refused files:**
* `v2_scores.jsonl`, `v1_scores.jsonl`, `heldout_scores.jsonl`, `v1_heldout_run.log`;
* `sealed_report*`, `seal_records_summary*`.

**Other rules:**
* EXT-001 is never a sample.
* Only the Day-7 pilot scorer may read the pilot, and only after `models/freeze_v3.json` exists.

## 4. Day 1: diagnosis of the V2 photo failure (development data only)
`diag/day1.py` runs on a Colab CPU runtime over `features/traindev_v1` and `features/v1_250src`: 56,250 rows, 3,749 images, and the selection out-of-fold global score (hash-checked against the V2 model freeze).

Hypotheses from the read-only assessment, each tested by one stage:

| ID | Hypothesis | Stage | Supported if |
|---|---|---|---|
| D1 | The photo threshold set contained almost no fully AI photos (29 V1 F), so dev TPR 0.106 measured partial splices | `threshold` | Fusion-set positives dominated by v1_P; TPR at the V2 rule much higher for cf/of fakes and v1_F than for v1_P |
| D2 | The pooled 97.5th-percentile rule is inflated by degraded-condition negatives | `threshold` | The highest negative percentiles come from noise/resize/blur conditions; the clean-only threshold is lower and its TPR higher |
| D3 | Source shift: a head trained on CF/OpenFake transfers its ranking but not its threshold | `transfer` | Transferred AUC high but transferred-threshold TPR/FPR far from 0.95 / 0.05 |
| D4 | Regularisation was under-explored (every C at the grid edge 0.01) | `regularisation` | AUC or TPR at 5 % FPR improves below C = 0.01 |
| D5 | Weak, generator-specific families (sdxl LOGO AUC 0.767) | `regularisation` LOGO | Low LOGO TPR at 5 % FPR for sdxl and related families |
| D6 | Content/source shortcut among photo reals (FFHQ faces, LandscapesHQ, LAION/Pexels, Open Images) | `shortcut` | Real-source probe accuracy far above the majority baseline |

**Feature-reuse check (gate G0):** `inventory` records every V2 development folder with shapes, row consistency, finite values and completion records, plus sha256 if run with `--hash`.

**Limitation of reuse:** V2 traindev images were stored **normalised (centre crop, 512 px PNG)**. The V2 originals are not available for native-resolution work, so the Day-4 local/patch branch needs the **new V3 data, stored at native resolution**.

## 5. Data plan (Day 2)

| Set | Source | n | Storage |
|---|---|---|---|
| Full-AI photos (training/dev) | Open Images V7 **train** captions → SDXL, FLUX.1-schnell, PixArt-Σ, Playground v2.5, SD3.5-Medium (if access accepted), ≈300 each | ≈1,500 | original PNG + 512 normalised |
| Matching authentic photos | Open Images V7 **train** images of the caption sources (one-to-one), same resize/codec strata | ≈1,500 | original + 512 normalised |
| Partial-AI photos | Open Images V7 train sources, inpainted (SDXL-inpaint, SD2-inpaint; FLUX.1-Fill-dev if accepted), masks 1–35 % in strata | ≈600 | original + mask + 512 |
| Reused V2 development data | traindev_v1 + v1_250src features (CF, OpenFake, V1 A/N/P/F, graphics) | 3,749 images | features only; new WebP/AVIF rows extracted from the stored 512 PNGs |
| Pilot (§9) | Open Images **test**, OpenFake core test, CGL test, disjoint from everything above and from V2 sealed | 300 | sealed |

* **Groups:** Open Images source id (a real photo, its caption-generated fake and its inpainted versions form ONE group). Prompts are unique.
* **Matching and leakage:** fakes take the resize and codec history of their paired real (V2 A2 rule), so the processing history carries no label information.
* **Gate G1 (leakage), checked before any extraction:** sha256, source id, prompt hash and pHash ≤ 8 must not overlap with V2 sealed, V1/V2 training or the pilot, and unseen pilot families must be absent.
* **Gate G2 (shortcut probe), checked before any extraction:** the V2 A2 processing-history rule, AUC ≤ 0.60.

## 6. Conditions (`processing/conditions_v3.py`)
* **Training and development (`K_TRAIN_V3`):** V2 K_TRAIN plus `webp_q90`, `webp_q70`, `webp_q50`, `avif_q60`, `avif_q40`, `resize0.75+webp_q70`.
* **Unseen development check (`K_UNK_V3`):** V2 K_UNK plus `avif_q50+crop0.8`.
* **Pilot only (`PILOT_V3`, refused in every development phase):**
  * `webp_q35` and `avif_q25` (below the training quality range);
  * `jpeg90+webp_q60` (double compression);
  * `social_v3_1280_webp75`;
  * `screenshot_v3_0.67_sharpen`.
* V2's RESERVED conditions are not used.
* In the pilot, conditions are applied to the stored original file (upload-realistic). Development therefore also scores native-applied conditions for the V3 data, so the same path is measured.

## 7. Candidates and selection (Day 3–5)
* **Global photo head:** CLIP L/14 (single and multicrop), CLIP B/32 and DINOv2 on V2 + V3 data.
  * Classifiers: logistic regression over a wider C grid (1e-4 to 1e-1), a small MLP, and gradient boosting on the pooled embeddings.
  * Photo-only and shared heads are both tried.
* **Local/partial branch:** native-resolution patch features (DINOv2 small/base on native 224/448 crops without resizing the image, plus noise-residual statistics), trained on the V3 partial set with masks.
  * Image-level score: top-k patch mean.
  * The V2 local method is kept as a comparator.
* **Selection measure (fixed now):**
  * full AI: LOGO-family **TPR at 5 % FPR** (threshold from training-fold negatives), averaged over families with ≥ 10 images;
  * partial: image-level AUC and pixel F1.
  * Ties within 0.01 go to the cheaper candidate (CPU seconds).
  * Mean AUC is reported but no longer decides.
* **Operating point and calibration (Day 5):**
  * thresholds are set on a **calibration split disjoint from training** (grouped), using **clean** negatives, with a per-condition-family FPR check;
  * isotonic calibration;
  * the "uncertain" band is kept.
* **Fusion (Day 5):** fixed-weight only, unless adaptive fusion beats it by the selection measure **and** meets the FPR check. Partial versus full is decided by the local branch's region evidence, and abstains when evidence is weak.

## 8. Development go/no-go criteria
These are in `config/v3_dev_criteria.json` (G0–G8).

* **They must be fixed by the owner before Day 3.** A failed gate is reported and the plan revised; a criterion is never relaxed after the data are seen.
* **Gates that stop the pipeline:** G1 and G2 (data), and G8 (freeze).
* **Gates that do not stop the pilot:** G3–G7 (performance). Each failed gate is reported with the pilot.

## 9. Preliminary independent pilot
The design is in `config/v3_pilot_design.json`: 300 images, 6 cells and 6 conditions.

* **Build and seal on Day 2**, before any candidate experiment. Sealing writes `PILOT_SEALED.json` (manifest sha256) on Drive and a hash-only record in `config/`.
* **Pilot images are never used** for training, calibration, thresholds or selection.
* **Evaluated once, on Day 7**, after `models/freeze_v3.json`.
* **Reporting:**
  * results are labelled **PRELIMINARY PILOT**, with k/n and 95 % Clopper–Pearson intervals;
  * every pre-specified indicator (P1–P7) is reported met or not met;
  * the frozen V2 bundle is run on the same images as the comparator.
* **What the pilot can show:** with 60 images per cell, a 95 % interval spans about ±0.12, so the pilot can show gross success or failure only.
* **What a confirmatory claim needs:** a separate, power-analysed sealed test (about 1,700 images, as in V2) under a frozen V3 protocol. That is outside the 7-day plan.

## 10. Change record (V2 copies changed in V3)
None yet. `tools/vendor_v2.py --check` → `none` on 2026-12-13.

## 11. Resource estimates (Colab L4; estimates, to be replaced by measured values)

| Day | Work | L4 GPU-h | Drive storage added |
|---|---|---|---|
| 1 | Inventory and diagnosis | 0 (CPU runtime) | < 50 MB |
| 2 | 1,500 full-AI generations (≈4.5 s each), 600 inpaintings, pilot generation and inpainting (≈200) | ≈3 | ≈5 GB (originals + 512 copies + masks) |
| 3 | Features: ≈3,600 new images × 18 conditions plus V2 images × 6 new codec conditions (≈65k + 22k rows, selected backbones only) | ≈5 | ≈2 GB |
| 4 | Native-resolution patch features and local training | ≈2 | ≈1.5 GB |
| 5 | Calibration, fusion (mostly CPU) | ≈0.5 | small |
| 6 | Freeze and precision check | ≈0.3 | small |
| 7 | Pilot scoring (300 × 6 conditions) plus the V2 comparator | ≈1 | < 0.5 GB |
| **Total** | | **≈12 (plan for 15–20 with reruns)** | **≈9–10 GB; keep ≥ 15 GB free on Drive** |

* **Cost:** an L4 uses roughly 1.7–2 Colab compute units per hour, so ≈25–40 units in total. This is an estimate; check the current Colab price on your plan.
* **Laptop:** downloads go to D:, never C: (C: was nearly full).

## 12. Access requirements

| Item | Needed for | Blocks |
|---|---|---|
| Google Drive: `MyDrive/AAWF_indicator_v2/` (features, selection) still present | Day 1, Day 3 reuse | Day 1 |
| ≥ 15 GB free on Drive | Days 2–4 | Day 2 |
| Colab compute units for an L4 runtime | Days 2–7 | Day 2 |
| Hugging Face token (Colab secret `HF_TOKEN`) plus click-through acceptance by you of FLUX.1-schnell and SD3.5-Medium (optional: FLUX.1-Fill-dev) | Day 2 generation | Day 2 (FLUX.1-schnell is in the pilot's seen cell) |
| `config/v2_sealed_exclusions.json` exported by you (`laptop/export_v2_sealed_exclusions.py`) and uploaded to `MyDrive/AAWF_indicator_v3/config/` | Day 2 data and pilot builds | Day 2 |
| Your approval of §8 criteria and §9 pilot design | Day 2 pilot build, Day 3 candidates | Days 2–3 |
| AVIF in the Colab Pillow build (checked by Day 1 `codecs`) | Day 3 augmentation | Day 3 (fallback: `pillow-avif-plugin`) |

## 13. Schedule
1. **Day 1:** V3 folder, V2 copies, guard, conditions, criteria, pilot design and diagnosis (this document).
2. **Day 2:** data and pilot builds, G1/G2, seal.
3. **Day 3:** features and global candidates (G3, G4).
4. **Day 4:** local/partial branch (G5).
5. **Day 5:** calibration, thresholds, compression and fusion (G6).
6. **Day 6:** selection, runtime, app and freeze (G7, G8).
7. **Day 7:** single pilot evaluation, report and demonstration.
