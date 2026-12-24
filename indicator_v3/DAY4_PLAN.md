# V3 Day 4 plan (revision 2, 2026-12-22) and the fastest path to the frozen detector

**For approval:** `config/v3_day4_spec.json` 1.1, sha256 `14395f433b522004643450c860f30cd971984cdf1b1323caf576a7dbd69f28a9`. It replaces 1.0 (`2605921b`, never approved).

**Unchanged:**
* criteria (c5ec4e42), including G5's targets: image AUC ≥ 0.75 and pixel F1 ≥ 0.45 at region ≥ 0.05;
* A1, E1, the Day-3 spec and results;
* the HGB record (D3-003) and the one-image refit note;
* V1, V2, the thesis checkpoint;
* the sealed pilot, which is not opened.

## 1. Your ten requirements: status

| # | Requirement | Status |
|---|---|---|
| 1 | Exact sizes, download, storage, CPU time | **Tooling ready.** The sizes are not in any laptop record, so they need one Colab CPU run of `colab_day4_census.py` (Drive read only, no GPU). `import` + `census` then print the exact figures, and `bench` measures real CPU time. |
| 2 | Centre-square limitation | **Answered from the code; the census quantifies it.** V3 edits exist only inside the centre square (`v3data.inpaint_native` composites the edit back into that square; outside it the stored pixels are the source's). So **0 edited pixels fall outside the analysed region.** The stored native masks can still label pixels outside the square (the Open Images segment is larger than the square); those pixels are authentic. The census counts them, and they are excluded from labels, which avoids false positives. Nothing is removed: region < 0.05 images stay in training and are reported. G5 itself is defined on the 512 centre square. |
| 3 | 4 candidates, original G5 targets | Kept: DINOv2-S/B × 224/448, plus residual statistics. Targets unchanged. |
| 4 | V2 comparator | Clarified in the spec. **G5 comparator = frozen V2 feature method with its classifier refitted on the same folds.** The deployed V2 local model (sha-verified bundle, unchanged) is reported separately and **descriptively only**. |
| 5 | Resumable Windows CPU scripts | **Built and tested.** `laptop/day4_local/`: sha256 verification at import and before each image; one atomic file per image; RAM watchdog (pause < 1 GB, safe stop < 0.6 GB); lock; sleep prevention; progress % + remaining time; approval gate. The synthetic end-to-end test passes (222 s), including refusal before approval and resume after a lost file. |
| 6 | Runtime optimisations, values unchanged | Measured (`local_day4/logs/opt_runtime.json`), see §3 |
| 7 | Real-data benchmark; > 16 h → options | `bench` on 8 real train-role images across the size range + 2 V1. It counts extraction **and** G5 fitting. Above 16 h I present CPU vs Colab GPU for your decision; the GPU is never used automatically. |
| 8 | Report everything | `report` writes `DAY4_RESULTS.md`. It covers all 4 candidates + comparator: image AUC (pooled and per fold), pixel F1, per editor, per stratum, V3 vs V1, small regions, negative flag rates, deployed-V2 descriptive results, heatmap panels (image \| mask \| heatmap \| binarised) and runtime. |
| 9 | Preserve Day 3 and records | Nothing in Day 3 is touched. `results/day3/` holds the zip, `DAY3_REVIEW.md` and incidents. |
| 10 | No pilot, no regeneration, no re-extraction | Day 4 reads only the partial set + V1 train/dev. It never re-extracts global features. |

## 2. Measured CPU speed (synthetic pixels; real-image times come from `bench`)

| Feature set | s per tile (4 threads) | s per megapixel of centre square |
|---|---|---|
| DINOv2-S, 224 px tiles | 0.092 | 1.8 |
| DINOv2-S, 448 px tiles | 0.41 | 2.0 |
| DINOv2-B, 224 px tiles | 0.256 | 5.1 |
| DINOv2-B, 448 px tiles | 1.26 | 6.3 |
| V2 comparator (DINOv2-B 896 px on the 512 image) | – | 7.8 s per image |

**Projected Day-4 total on this laptop, extraction + fitting:** about 9 h if the median square side is about 768 px, about 12 h at about 1,024 px, and about 20 h at about 1,600 px. `bench` replaces these projections with measured figures.

## 3. Runtime optimisations (no change to feature values)

| Option | Speed | Values | Used? |
|---|---|---|---|
| 6 threads for CLIP-L/14 multicrop (vs 4) | 5.51 → **4.77 s** | **bitwise identical** | yes (G7 path) |
| 8 threads for DINOv2 tiles (vs 4) | 0.66 → **0.47 s** per 8 tiles | **bitwise identical** | yes (extraction default) |
| Tile batching (8 × 224 / 2 × 448) | ≈ same | bitwise identical | yes, fixed in the spec |
| One view at a time / eager attention | ≈ same or slower | differ by about 2e-7 | no |
| `torch.compile` | – | – | unavailable (no C++ compiler) |
| Decode once, reuse for all feature sets | saves repeated decoding | identical | yes |

**G7 outlook.** The global path measures about 5.0 s at the best thread setting, plus the local branch (about 1–4 s, depending on the chosen backbone and image size). That gives an end-to-end median of roughly 6.5–9 s, so **G7 (≤ 6 s) is likely NOT MET.**
* G7 does not stop the pilot.
* The criteria `on_fail` (a cheaper view configuration) would change the chosen global head, so it needs your decision in the Day-6 spec.
* Timing varies by about ±10 % between runs; G7 itself uses the median of 50 real images.

## 4. Your steps for Day 4

See `laptop/day4_local/LOCAL_DAY4_GUIDE.md` for exact commands.
1. **Colab, CPU runtime:** run `colab_day4_census.py --zip`. Download `aawf_day4_images.zip` to `D:\AAWF_transfer\`.
2. **Laptop:** `import`, which also prints the census (sizes, GB, centre-square counts). Then `bench`, and send me its output.
3. I report the measured hours. Above 16 h, I give you the CPU and GPU options.
4. You approve spec 1.1 (sha above). I record it in `config/approvals_v3.json`.
5. **Laptop:** `all`. It is resumable and goes extract → G5 → deployed-V2 descriptive → select → final model → heatmaps → report → zip.
6. I write `results/day4/DAY4_REVIEW.md`.

## 5. Fastest valid path after Day 4 (each day's spec needs your approval before its fits)

| Day | Work | Where | Estimate | Open decisions for you |
|---|---|---|---|---|
| 5 | (a) Refit the chosen global head on the whole train role and score the calibration + dev_eval rows from the **existing Day-3 features** | laptop | < 30 min | – |
| 5 | (b) Chosen local candidate on calibration + dev_eval: clean rows of all sources + dev_eval degraded negatives. Needs a second image download (calibration / dev_eval V3 store and V2 images); conditions re-applied with the existing code. | laptop **or** one Colab GPU session | CPU about 8–25 h; GPU about 1–2 h | CPU vs GPU, after the measured Day-4 figures |
| 5 | (c) Fixed-weight fusion of the global and local evidence as the protocol defines it (fixed weights, fixed before fitting); isotonic calibration and threshold on the calibration role; G6 on dev_eval | laptop | < 1 h | the exact fixed-weight rule, in the Day-5 spec |
| 5 | (d) forensic16 / context: is there information beyond the fused score on calibration data (descriptive)? | laptop | minutes | adding them to the decision would be a new arm: approval needed |
| 5 | K_UNK_V3 (unseen-condition rows) | – | – | include or not |
| 6 | G7: 50 dev_eval images end to end on the laptop (runtime + float32 vs Colab float16 agreement); G8: hash every model, threshold, calibration and code file and re-run the 50; **freeze** | laptop | about 1–2 h | G7 `on_fail` choice if > 6 s |
| 7 | Pilot (360 images × 6 conditions), scored once with the frozen bundle; V2 comparator; final report with accuracy, precision, recall, F1, ROC-AUC, confusion matrices, localisation, robustness and G0–G8 | laptop CPU | about 4–6 h | – (pilot opened only after G8 PASS) |
| App | Frozen bundle in a local application: global verdict and confidence, partial-edit heatmap, evidence panel (per-branch scores, thresholds, uncertainty band) | laptop | about ½–1 day of work | – |

**Critical path:** Day-4 extraction (≈ 9–20 h CPU) and Day-5 local scoring (≈ 8–25 h CPU, or about 1–2 h GPU). Everything else is short.

**The fastest scientifically valid route** runs Day 4 on the laptop overnight and makes the Day-5 CPU/GPU choice from the measured Day-4 rates.
