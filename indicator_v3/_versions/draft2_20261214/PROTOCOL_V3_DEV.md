# AAWF AI Indicator V3: development protocol (7-day accelerated plan)

**Status: DRAFT 2, 2026-12-14** (draft 1, 2026-12-13, kept in `_versions/draft1_20261213/`). The 7-day plan, the CPU diagnosis, data generation, feature extraction, training, development experiments, and WebP/AVIF augmentation are approved by the owner (2026-12-13). Day 1 is complete; its results are in `results/day1/` and summarised in §4.

Two parts are fixed only by a separate explicit owner approval:
* the development go/no-go criteria (§8, nine gates G0–G8): before any V3 candidate experiment (Day 3);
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
* `frozen_test_split`, `tgif*`, `pilot_plan`;
* any folder whose name contains `seal`, `heldout`, `held_out` or `testing` (incl. F-series `testing_candidate` folders; extended 2026-12-14, AUD-V3-003).

**Refused files:**
* `v2_scores.jsonl`, `v1_scores.jsonl`, `heldout_scores.jsonl`, `v1_heldout_run.log`;
* `sealed_report*`, `seal_records_summary*`.

**Other rules:**
* EXT-001 is never a sample.
* Only the Day-7 pilot scorer may read the pilot, and only after `models/freeze_v3.json` exists.
* Repository searches use `tools/safe_find.py`, which prunes protected folders BEFORE opening them; access incidents are recorded in `AUDIT_HISTORY_V3.md` (append-only).

## 4. Day 1: diagnosis of the V2 photo failure (development data only; COMPLETE)
`diag/day1.py` ran on 2026-12-13 on a Colab CPU runtime over `features/traindev_v1` and `features/v1_250src` (56,250 rows, 3,749 images). It used the selection out-of-fold global score, whose hash equals the V2 model freeze. Every read passed `v3guard`; `sealed_v2`, `eval_v2` and `V2_SealedTest.ipynb` were refused.

**Development photo data in V2** (images):

| Source | Fake | Real |
|---|---|---|
| Community Forensics (CF) | 743 | 743 (LandscapesHQ 600, FFHQ 143) |
| OpenFake train (OF) | 34 | 34 (LAION 27, Pexels 7) |
| V1, Open Images | F 29, P 471 | A 250, N 250 |

* 92 photo generator families in all; most CF fine-tunes have 1–4 images.
* Modern full-AI photos: only 29 V1 SDXL, 34 OpenFake, plus small CF fine-tunes.

| ID | Hypothesis | Verdict | Evidence (`results/day1/`) |
|---|---|---|---|
| D1 | The threshold set held almost no fully AI photos | **Supported** | The fusion set's positives were 471 partial (P) and 29 full (F), so 94 % were partial. At the V2 rule, TPR was 0.31 for F rows and 0.15 for P rows. |
| D2 | Degraded conditions inflated the pooled threshold | **Weak; not the main cause** | Clean versus worst-condition 97.5th percentiles: Open Images A 0.986 vs 0.995; LAION/Pexels 0.995 vs 0.999. The rule's threshold (0.989) sits only slightly above the clean percentile. |
| D3 | Source shift: ranking transfers, threshold does not | **Strongly supported** | A head trained on CF scored ROC-AUC 0.998 within CF, but 0.549 on OF and 0.633 on V1 (A vs F). At its own threshold it flagged **82–84 %** of OF and V1 real photos. |
| D4 | Regularisation was under-explored | **Not supported** | ROC-AUC is flat (0.946–0.952 for C = 0.001–0.1); V2's C = 0.01 is at the peak. New finding: a threshold from the training negatives' own scores gave a test FPR of **0.159** at a nominal 0.05, so thresholds must be nested (criteria draft 2). |
| D5 | Modern generator families are weak | **Supported** | Leave-one-family-out oracle TPR at 5 % FPR: flux 0.33 (n 12), sdxl 0.36 (n 269), sd2 0.54 (n 232). GAN families score 0.72–1.00. |
| D6 | Content/source shortcut among real photos | **Strongly supported** | The real-source probe identifies the source of a real photo with accuracy 0.978 (majority baseline 0.472). The forensic16 real/fake AUC is 0.905 on CF but 0.63 on OF and 0.69 on V1: a CF-specific low-level signature. |
| D7 (new) | Score saturation | **Supported** | 97.5th percentiles of real photos (clean): CF 0.65, Open Images 0.986, LAION/Pexels 0.995. Non-CF authentic photos sit at the top of the probability scale, so one pooled threshold cannot serve all sources. |

**Conclusion.** The V2 photo head learned mainly "Community Forensics real versus everything else". It ranked fakes within its own training sources well, but called other real photos AI-like. Its threshold was then set on a partial-dominated, Open Images-only set.

Only the threshold explains part of the failure. The main causes are:
* training composition (D3, D6): CF was 96 % of the non-V1 photo pairs;
* missing modern full-AI photos (D1, D5).

These are development diagnostics on V2's own development data, not sealed results.

**G0 (reuse): MET.** All 8 feature folders are complete, consistent and finite, and `global_oof.npy` equals the V2 freeze (8.4 GiB on Drive).

**Limitation of reuse:** V2 traindev images were stored **normalised (centre crop, 512 px PNG)**. The V2 originals are not available for native-resolution work, so the Day-4 local/patch branch needs the **new V3 data, stored at native resolution**.

## 5. Data plan (Day 2), revised from the Day 1 findings

| Set | Source | n | Storage | Fixes |
|---|---|---|---|---|
| Full-AI photos | Open Images V7 **validation** split, sources not used by V1. Prompts: half label prompts (V1 style), half Localized Narratives captions. Generators: SDXL base, FLUX.1-schnell, PixArt-Σ, Playground v2.5, SD3.5-Medium; 300 each (if SD3.5 access is missing: 4 × 375) | 1,500 | original PNG (1024) + 512 normalised | D1, D5 |
| Matching authentic photos | The same Open Images validation images whose labels/captions drove the generation (one-to-one, same group) | 1,500 | original JPEG + 512 normalised | D3, D6, D7 |
| Partial-AI photos | Other Open Images validation sources with segmentation masks: SD2-inpaint 300 + SDXL-inpaint 300 (V1 `stage_P`); masks 1–35 % in strata | 600 | original canvas + mask + 512 | G5 |
| OpenFake modern photos | The 600 `of_fake` images already on Drive (only 34 were used by V2), paired with ≈600 new OpenFake-train LAION/Pexels reals chosen by photo caption. Each fake is re-encoded to its paired real's size and codec (the V2 G_ofm method), so the A2 processing-history gate holds. | ≈600 + 600 | 512 normalised (the V2 pipeline stores no originals) | D3, D5, D7 |
| Reused V2 development data | traindev_v1 + v1_250src features: CF, OpenFake, V1 A/N/P/F, graphics | 3,749 images | features only; WebP/AVIF rows extracted from the stored 512 PNGs | |
| Pilot (§9) | Open Images **test**, OpenFake core test, CGL test; disjoint from all of the above and from V2 sealed | 360 | sealed | |

**Why the validation split** (draft 1 said "train"):
* V1's tested pipeline (`select_sources`, `stage_P`, `stage_F`) works on it unchanged;
* it carries the segmentation masks the inpainting needs;
* its Localized Narratives file is small.

V1's own sources are excluded, and V2 sealed and the pilot use the test split.

**Community Forensics (D3, D6):** kept in the data, but used in the photo head only if the Day-3 ablation (with / without CF, and CF down-weighted to ≤ 25 % of photo negatives) shows that per-source FPR and modern-family TPR do not get worse. The ablation is decided by the fixed selection measure (§7), not by the pilot.

**Calibration split:** 20 % of the Open Images and OpenFake groups (grouped, fixed by hash before any training) are reserved for Day-5 thresholds and calibration and never used to fit models.

**Is 3,000 enough?** Yes for the global head, with the OpenFake pairs added:
* The new set gives 300 images per generator family. With 300 positives, a TPR of 0.6 is estimated within about ±0.055 (95 %); a 5 % FPR threshold rests on about 1,200 negatives in an outer training fold.
* Together with ≈600 OpenFake pairs and the reused V1 data, the photo pool becomes ≈2,100 modern full-AI and ≈2,850 non-CF real photos, against CF's 743/743.

Generating more than 1,500 would cost ≈1 GPU-h per extra 400 images. That is worth doing only if G3 fails with data, not modelling, as the cause.

**Groups:** a real photo, its caption-generated fake and any inpainted versions form ONE group (Open Images id); OpenFake groups are prompt hashes. Prompts are unique.

**Matching and leakage:** fakes take the resize and codec history of their paired real (V2 A2 rule), so the processing history carries no label information.

* **Gate G1 (leakage), checked before any extraction:** sha256, source id, prompt hash and pHash ≤ 8 must not overlap with V2 sealed, V1/V2 training or the pilot, and unseen pilot families must be absent.
* **Gate G2 (shortcut probe), checked before any extraction:** the V2 A2 processing-history rule, AUC ≤ 0.60; the real-source composition is reported.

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
* **Per-source evaluation (from Day 1):** every development measure is also reported per negative source (Open Images, LAION/Pexels, CF) and per positive source. Pooled numbers are never used alone.

## 8. Development go/no-go criteria
These are the **nine gates G0–G8** in `config/v3_dev_criteria.json` (draft 2). G0 is already met.

* **They must be fixed by the owner before Day 3.** A failed gate is reported and the plan revised; a criterion is never relaxed after the data are seen.
* **Gates that stop the pipeline:** G1 and G2 (data), and G8 (freeze).
* **Gates that do not stop the pilot:** G3–G7 (performance). Each failed gate is reported with the pilot.

**Draft 2 changes:**
* nested thresholds (Day 1 showed in-sample thresholds understate FPR);
* FPR per negative source;
* G3 mean over modern families only;
* an improvement requirement over the V2 head on the same folds.

## 9. Preliminary independent pilot
The design is in `config/v3_pilot_design.json` (draft 2): **360 images in 6 groups.**

| Group | n | Sub-groups |
|---|---|---|
| PA (authentic photos) | 120 | Open Images test (draft 1: 60) |
| PF_seen (full AI, seen families) | 60 | SDXL 30 + FLUX.1-schnell 30 |
| PF_unseen (full AI, unseen families) | 60 | z-image-turbo 30 + gpt-image-1.5 30 |
| PP (partial AI photos) | 60 | SDXL-inpaint 30 + Kandinsky inpaint 30 |
| GH (human graphics) | 30 | CGL test |
| GM (partial AI graphics) | 30 | SDXL-inpaint in human designs |

Each group is tested under 6 conditions: 2,160 scored rows. Draft 1 (300 images: four groups of 60 and two of 30) is kept and may be chosen instead.

* **Build and seal on Day 2**, before any candidate experiment. Sealing writes `PILOT_SEALED.json` (manifest sha256) on Drive and a hash-only record in `config/`.
* **Pilot images are never used** for training, calibration, thresholds or selection.
* **Evaluated once, on Day 7**, after `models/freeze_v3.json`.
* **Reporting:**
  * results are labelled **PRELIMINARY PILOT**, with k/n and 95 % Clopper–Pearson intervals;
  * every pre-specified indicator (P1–P7) is reported met or not met;
  * the frozen V2 bundle is run on the same images as the comparator.
* **Precision (95 % CP), so the pilot can show gross success or failure only:**

  | n | Result | 95 % interval |
  |---|---|---|
  | 120 | 0/120 false positives | upper 0.030 |
  | 120 | 6/120 false positives | upper 0.106 |
  | 60 | 30/60 | [0.37, 0.63] |
  | 60 | 36/60 | [0.47, 0.72] |
  | 30 | 15/30 | [0.31, 0.69] |
  | 30 | 0/30 false positives | upper 0.116 |

  Sub-group (per-generator, per-editor) results are descriptive only.
* **What a confirmatory claim needs:** a separate, power-analysed sealed test (about 1,700 images, as in V2) under a frozen V3 protocol. That is outside the 7-day plan.

## 10. Change record (V2 copies changed in V3)
None yet. `tools/vendor_v2.py --check` → `none` on 2026-12-13.

## 11. Resources (Colab L4; revised 2026-12-14 from the Day 1 inventory, measured on Day 2 by a timed smoke before any full run)

**Generation speed per image** (estimates: no V1/V2 timing record for these generators is stored locally):

| Generator | Seconds per 1024 px image on an L4 |
|---|---|
| SDXL base (30 steps) | ≈9 |
| Playground v2.5 | ≈9 |
| SD3.5-Medium | ≈8 |
| PixArt-Σ | ≈5 |
| FLUX.1-schnell (4 steps, CPU offload on 24 GB) | ≈15 |

Day 2 runs a **timed smoke of 8 images per generator first**. The full run starts only if the extrapolated total is within 1.5× of the table below; otherwise you are asked.

| Day | Work | L4 GPU-h | Drive added |
|---|---|---|---|
| 1 | Inventory and diagnosis | 0 (done) | < 1 MB |
| 2 | Pilot: 60 + 60 generated/inpainted images and OpenFake/CGL downloads | ≈0.5 | ≈0.6 GB |
| 2–3 | Development: 1,500 generations (≈4 h), 600 inpaintings (≈0.5 h), OpenFake reals (download, CPU) | ≈4.5 | ≈5.5 GB |
| 3 | Features: new ≈3,700 images × 18 conditions (clip_l14 single + multicrop, dino_b patchmean, forensic, context; ≈67k rows); V2 images × 6 new codec conditions (≈22k rows) | ≈4 | ≈2.5 GB |
| 4 | Native-resolution patch features (≈2,100 images) and local training | ≈2 | ≈1.5 GB |
| 5–6 | Calibration, fusion, freeze, precision check | ≈1 | small |
| 7 | Pilot scoring (360 × 6 conditions) and the V2 comparator | ≈1 | < 0.5 GB |
| **Total** | | **≈13 (plan for 18 with reruns)** | **≈11 GB new; with the existing 8.4 GiB V2 folder, keep ≥ 15 GB free** |

* **Cost:** an L4 uses roughly 1.7–2 Colab compute units per hour, so ≈30–40 units. This is an estimate; check the current price on your plan.
* **Laptop:** downloads go to D:, never C:.

## 12. Access requirements

| Item | Status | Blocks |
|---|---|---|
| `MyDrive/AAWF_indicator_v2/` features and selection | Verified on Day 1 | – |
| `config/v2_sealed_exclusions.json` (owner export) | Present locally (not opened by Claude). Upload to `MyDrive/AAWF_indicator_v3/config/` | Day 2 |
| Owner approval of criteria draft 2 (§8) and pilot design draft 2 (§9) | Pending | Day 2 pilot build; Day 3 candidates |
| ≥ 15 GB free on Drive | Owner to confirm | Day 2 |
| Colab compute units for an L4 runtime | Owner to confirm | Day 2 |
| Hugging Face token in Colab Secrets (`HF_TOKEN`) | Owner | Day 2 |
| Licence click-through (signed in to Hugging Face): `black-forest-labs/FLUX.1-schnell` (Apache-2.0; needed for the pilot's PF_seen); `stabilityai/stable-diffusion-3.5-medium` (Stability Community Licence; optional: without it 4 generators × 375) | Owner | Day 2 |
| Ungated (no action): SDXL base and SDXL-inpaint, SD2-inpaint, PixArt-Σ, Playground v2.5, Kandinsky 2.2, OpenFake, Open Images, Localized Narratives, CGL | – | – |
| AVIF in Colab Pillow | Verified on Day 1 (Pillow 13.0.0); HEIF not needed | – |
| V1 Open Images pipeline code (`indicator_v1/colab/datagen.py`), copied read-only into the V3 package | Claude, with the Day 2 package | – |

## 13. Schedule (revised 2026-12-14)
The Day 1 findings move work from modelling to data. The 7-day target holds, but Day 2 now carries more GPU time, so generation runs across Day 2 and the morning of Day 3.

| Day | Work | Gates |
|---|---|---|
| 2 | Pilot build and **seal** (first, small); development data builds: OpenFake pairs (CPU) and timed generation smoke, then the full generation started (resumable, ≈4.5 GPU-h) | – |
| 3 (morning) | Finish generation and inpainting; G1/G2 gates; feature extraction (≈4 GPU-h) | G1, G2 |
| 3 (afternoon) – 4 (morning) | Global photo candidates, CF ablation, nested thresholds | G3, G4 |
| 4 | Native-resolution local/partial branch | G5 |
| 5 | Calibration split, per-source thresholds, compression, fusion | G6 |
| 6 | Selection, runtime, app, **freeze** | G7, G8 |
| 7 | Single pilot evaluation, report, demonstration | – |

**Risks:**
* generation slower than estimated: decided after the Day-2 timed smoke;
* SD3.5 access: fall back to 4 generators;
* G1/G2 failure: stop and fix before extraction.

If Day 3 slips by more than half a day, Day 5 fusion work is reduced to fixed-weight fusion only, and the pilot day is kept.
