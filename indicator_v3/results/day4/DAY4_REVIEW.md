# V3 Day 4 review: local AI-edit detector (G5)

**Date:** 2026-12-23.

**Run:** laptop CPU (i7-1165G7), no GPU.

**Approved spec:** 1.1, sha256 `14395f433b522004643450c860f30cd971984cdf1b1323caf576a7dbd69f28a9`, approved 2026-12-22.

**Results archive:** `day4_results.zip`, sha256 `119bdf3c533b0d90c304fc31015fb61774320467215c00ee4fc0ed6aa1cbf9f6`. The archive is a copy of `local_day4/results/`.

**Data scope.** Train role only. All values are nested out-of-fold. No calibration, dev_eval or pilot data was used. No image was regenerated, and no Day-3 extraction was repeated.

## 1. Verdict

**G5 is MET** by the chosen candidate **b224**: DINOv2-B, 224 px native tiles, plus residual statistics.

| | Result | Target |
|---|---|---|
| Image AUC | **0.789** (group bootstrap 95 % CI 0.762–0.815) | ≥ 0.75 |
| Mean pixel F1 | **0.542** (CI 0.520–0.564) | ≥ 0.45 |

**Evaluation set:** 410 positives (V3 P 281 + V1 P spliced 129, region ≥ 0.05) and 839 negatives (A, A_reenc, V1 A), from 483 source groups.

## 2. All candidates and the comparator (same outer and inner folds)

| Feature set | Image AUC (pooled) | Mean AUC across folds | Pixel F1 | Selection score | Laptop s/image (median 763 px square) | G5 |
|---|---|---|---|---|---|---|
| s224 | 0.740 | 0.742 | 0.508 | 0.624 | 1.29 | not met |
| s448 | 0.728 | 0.731 | 0.510 | 0.619 | 1.58 | not met |
| **b224** | **0.789** | 0.800 | **0.542** | 0.666 | 3.62 | **met** |
| b448 | 0.794 | 0.805 | 0.547 | 0.670 | 4.28 | met |
| V2 feature method, classifier refitted (G5 comparator) | 0.786 | 0.791 | 0.506 | 0.646 | (7.8 on synthetic benchmark) | met |
| *V2 local model as deployed, unchanged (descriptive)* | *0.699* | – | *0.470 at its threshold 0.2* | – | – | – |

**Selection.** b448 scored 0.670 and b224 scored 0.666: a tie within 0.01. Under the spec, the cheaper candidate is chosen, which is b224.
* The paired bootstrap gives b448 − b224 = +0.005 AUC (CI −0.012 to 0.023) and +0.004 F1 (CI −0.007 to 0.015). The two candidates are indistinguishable.
* As on Day 3, selection and G5 use the same outer folds, so the reported G5 numbers are slightly optimistic.

## 3. Positive findings

* Both DINOv2-B candidates meet G5. Both DINOv2-S candidates fail on AUC (0.73–0.74).
  * Backbone size matters: b224 − s224 = +0.048 AUC (CI 0.023–0.073) and +0.035 F1 (CI 0.021–0.049).
  * Tile size (224 vs 448) does not matter.
* **Localisation improves over the V2 method:** b224 − refitted V2 method = **+0.036 pixel F1 (CI 0.020–0.052)**. This difference is clearly above zero.
* Compared with the deployed V2 local model, the gain is +0.090 AUC and +0.072 F1.
* Results are consistent across editors:
  * sd2-inpaint: AUC 0.845, F1 0.538 (n 132);
  * sdxl-inpaint: AUC 0.777, F1 0.536 (n 149).
* Flag rates on negatives are balanced at the pooled 5 % FPR point: A 0.051, A_reenc 0.048, V1 A 0.055. Re-encoding the authentic image does not raise false flags.
* **Centre square:** 0 of 48.4 M native-mask pixels in the 600 V3 P images lie outside the analysed square, so in this data the limitation removes nothing. By construction, no edited pixel can lie outside the square.

## 4. Negative findings and limitations (reported, not hidden)

1. **No image-level detection gain over the V2 method.** b224 − refitted V2 method = **+0.002 AUC (CI −0.021 to 0.024)**.
   * Almost all of the AUC gain over the *deployed* V2 model comes from refitting on V3 data, not from the new features.
   * The new features improve *where* (pixel F1), not *whether* (image AUC).
2. **The comparison differs by source:**
   * on V3 images, b224 has AUC 0.809 vs 0.772 for the V2 method;
   * on V1 images, b224 has AUC 0.750 vs 0.821 for the V2 method.
   * The V2 method is better on V1 spliced images (512 px, which suits its 896 px upscaling grid).
3. **The heatmap is not a standalone detector.** At the F1-optimal pixel threshold (0.25–0.30), authentic images have a median of **14.8 %** of cells marked (IQR 7.4–24.7 %), against 23.6 % for edited images.
   * See the negative panels in `heatmaps/` and `heatmap_negative_area_descriptive.json`.
   * In the application, the heatmap must be shown only when the image-level (fused, calibrated) decision flags an edit. This goes into the Day-5 design.
4. **Small edits are weak:**
   * region 0.01–0.05: F1 0.247 (n 75; descriptive);
   * medium stratum: F1 0.453;
   * large stratum: F1 0.620.
5. **The regularisation choice is unstable.** C alternates between 0.001 and 1.0 across folds. Inner AUC is flat over C (0.789–0.807), so the choice barely matters. The final model uses C = 0.001 and pixel threshold 0.30.
6. **Runtime.** The local branch takes 3.6 s per image on this laptop at the median size and more on large images. Added to the global path (about 4.8 s at 6 threads), the end-to-end projection is about 8.4 s, so **G7 (≤ 6 s) is expected NOT to be met**. G7 does not stop the pilot. Its `on_fail` choice will be put to the owner in the Day-6 spec.
7. **AUC varies by fold:** 0.778–0.852 across outer folds.

## 5. Incident D4-001 (recorded in AUDIT_HISTORY_V3.md)

Two problems were found:
* a V1 feature-file key collision (up to 4 P variants per source shared one file name);
* the census wrongly admitted 115 ai_regenerated V1 P images. The approved criteria and spec admit only ai_spliced images.

Both were fixed before any G5 fit or result existed:
* all 6,555 earlier feature files were preserved byte-identical;
* 55 images per set were recomputed;
* there are hard completeness gates before every fit.

The Day-4 set is 1,324 images.

One later run was stopped by the Claude Code host under low system memory. It was not a code failure. On rerun, the three completed G5 evaluations were kept, not recomputed.

## 6. Deployed local model (input to Day 5)

| Item | Value |
|---|---|
| Model file | `local_day4/models/local_model.pkl`, sha256 `76b4dd6a…a806c7` |
| Feature set | b224: dino_b, revision f9e44c81, T 224 |
| Classifier | C 0.001 |
| Pixel threshold | 0.30 |
| Image score | top-k mean, k = max(3, 1 % of cells) |
| Training data | refitted on all 1,324 train-role images |
| Code sha256 | in `local_model.json` |

## 7. Independent verification (`verification_day4.json`)

All checks passed:
* The spec sha256 matches the approval record.
* All 5 feature sets have 1,324/1,324 verified features. Every feature-file name is unique, and no ai_regenerated V1 P image is in the set.
* G5 recomputed from the per-image out-of-fold files matches every G5 file exactly for all 5 sets: AUC, F1, verdict and spec sha.
* The selection rule, re-applied, gives b224 again.
* The model file sha256 matches `local_model.json`. The model loads and scores, and the recorded code hashes match the current code.
* The zip passes its integrity test (55 files), and the copy in `results/day4/` is identical. No file name or text in it refers to sealed, held-out or pilot material.
* All 6,555 pre-D4-001 feature files are present with identical sha256.
* 30 heatmap panels are present.

## 8. Unchanged

Criteria (`c5ec4e42`), A1, E1, the Day-3 results and record D3-003, the one-image refit discrepancy, V1, V2, the thesis checkpoint and the sealed pilot (not opened).
