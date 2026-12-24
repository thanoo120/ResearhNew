# V3 Day 3 review (2026-12-22)

**Scope.** Development data only: train role, nested out-of-fold. Not the pilot.

**Status.** Day 3 is complete. Criteria (c5ec4e42), spec (4b0bde83), A1, E1 and the trainer (676e324c) are unchanged.

## 1. What was verified

| Check | Result |
|---|---|
| Results archive | `results/day3/day3_results.zip`, sha256 `99e82f9091b545fa…`, 68 files. Extracted copy in `results/day3/day3_results/`. Written by the second run invocation (17:16), which computed 0 units; the first (17:13) wrote `e33930d9…` from the same saved state. |
| Completeness | 25 candidates: 16 Colab GPU, 7 Colab CPU, 2 laptop. 360 of 360 units, plus 10 final units. Units: 102 from Colab (a pristine copy is kept read-only in `local_day3/colab_original/`) and 35 from the laptop (`local_run/unit_provenance.json`). |
| Approvals checked at run time | criteria APPROVED c5ec4e42; A1 ff5ed3c1; spec 4b0bde83; E1 915fd9e7 (1,905 rows of 127 images excluded) |
| Preflight | PASS: 184,047 eligible rows, 0 incomplete images. The planned five families have ≥ 183 distinct images each. |
| Threshold audit (V2 failure mode) | PASS, 0 problems. One score scale (logit) from selection to test. Every fold threshold is reachable. Stored flags equal score ≥ t. |
| Parity | CPU vs GPU: identical. Laptop vs Colab: LR and MLP identical; HGB differs (D3-003, §6). |
| Protected data | The public results contain only aggregate counts. No file path or held-out identifier appears in them (checked by search). |

## 2. Selection path (all decisions by the frozen spec rules on saved results)

| Stage | Outcome |
|---|---|
| Stage 1 (16 LR) | Best CLIP: `clip_l14_multi`, C 1e-3, M 0.465 |
| Stage 1b (combined + DINOv2-B, 4 LR) | W1 = `combined:clip_l14_multi+dino_b_single`, C 1e-3, M 0.500 |
| Stage 2a (classifier) | **MLP 0.569**, LR 0.500, HGB 0.248. MLP wins; no tie. |
| Stage 2b (Community Forensics) | include = cap25: M 0.569; exclude: M 0.530. **cap25** chosen (tie order). |
| Stage 2c (head) | shared 0.542 < photo 0.569 → **photo head** |

**Chosen candidate:** `combined:clip_l14_multi+dino_b_single | mlp | cf-cap25 | photo`.

### Community Forensics comparison

| Mode | M | A1 mean | A1 min | V3-F TPR | All full-AI TPR | FPR OI | FPR OF | FPR CF |
|---|---|---|---|---|---|---|---|---|
| include | 0.569 | 0.617 | 0.344 | 0.762 | 0.709 | 0.009 | 0.059 | 0.007 |
| cap25 | 0.569 | 0.617 | 0.344 | 0.762 | 0.709 | 0.009 | 0.059 | 0.007 |
| exclude | 0.530 | 0.613 | 0.322 | **0.779** | 0.598 | 0.005 | 0.054 | **0.027** |

* **cap25 and include are identical.** CF already made up less than 25 % of the photo negatives (439 CF vs 1,863 other negatives), so the cap removed nothing.
* **Excluding CF lowers M.** It loses CF-style fakes (all full-AI TPR 0.598 vs 0.709) and quadruples the CF false-positive rate. Its paired V3-F TPR is higher, but that is not the selection measure.

## 3. Chosen candidate: development metrics (out-of-fold, clean)

| Measure | Selection run (Colab CPU candidate) | Final gate run (laptop refit, G3 / consolidated) | Stage-1 best CLIP (baseline) |
|---|---|---|---|
| Paired AI photo TPR (V3 F, G3 c) | 671/881 = **76.16 %** | 672/881 = **76.28 %** | 62.20 % |
| All full-AI TPR | 1209/1706 = 70.87 % | 1210/1706 = 70.93 % | 58.50 % |
| Mean unseen-family TPR (A1, 6 families) | 61.75 % | 61.75 % | 51.79 % |
| Worst unseen family (sd3) | 34.43 % | 34.43 % | 26.78 % |
| FPR Open Images / OpenFake real / CF | 0.009 / 0.059 / 0.007 | same counts (13/1491, 22/372, 3/439) | 0.003 / 0.056 / 0.002 |
| Confusion (clean) | – | TP 1210, FN 496, FP 38, TN 2264; precision 0.970; recall 0.709; F1 0.819; accuracy 0.867 (prevalence 0.426); ROC-AUC 0.968 (mean of folds) | – |

**One-image difference.** The final stage refits the chosen MLP on the laptop CPU. The selection-stage candidate was fitted on Colab CPU. One paired image flips between the two runs (consistent with the MLP parity record: threshold change about 0.01 on scores of about 6). Every FPR count is identical, and no verdict changes. **The gate files report 76.28 %; the candidate file reports 76.16 %.** Use the gate value for G3 and quote both.

## 4. Gates

| Gate | Verdict | Detail |
|---|---|---|
| G3 (a) FPR ≤ 0.07 per source | MET | Highest: OpenFake real 0.059 (22/372). **Its 95 % CI upper bound is 0.088.** |
| G3 (b) under A1 (primary) | MET | Mean 0.617 ≥ 0.60; min 0.344 ≥ 0.30 (flux 0.404, pixart 0.942, playground 0.820, sd1-finetunes 0.549, sd3 0.344, sdxl 0.645) |
| G3 (b) original rule | **NOT MET** | 7 of 13 families are not evaluable (n < 30). Min over all 13 is 0.091 (dit, 2/22). |
| G3 (c) paired TPR ≥ 0.70 | MET | 0.763 |
| G3 (d) improvement over V2 ≥ 0.20 | MET | V3 0.763 vs V2 0.180 on the same rows and procedure (+0.582). V2-reused negatives are in-sample for V2, which favours V2. |
| G3 (e) V2 as deployed | reported | TPR 0.000: its threshold needs p > 1.0029 (unreachable) |
| **G3** | **PASS** under A1 | **NOT MET under the original rule** |
| G4 | **PASS** | Median TPR drop 0.025 (limit 0.15). Worst source × family FPR 0.069 (limit 0.10). |

## 5. Negative and weak findings (kept)

1. **Original G3 (b) rule not met.** Pass depends on amendment A1, which was approved before results.
2. **Weak unseen families:**
   * dit 2/22 (0.09), chroma 5/14, qwen-image 4/10, grok-2 5/12 (all descriptive, n < 30);
   * sd3 0.344 and flux 0.404 among the primary families;
   * GAN LOGO (reported, n 26–34): styleganxl 3/32 (0.09), biggan 7/26 (0.27), stylesanxl 10/34 (0.29), stylegan3 11/27 (0.41).
3. **OpenFake real FPR is close to the limit.** 0.059 in-sample to the nested rule. It reaches 0.070 under crop0.6 and noise2, and its CI reaches 0.088. G6 (Day 5) uses a stricter rule: k ≤ allowed(n) with CP upper ≤ 0.10.
4. **Robustness is lowest under compression.** TPR drops to 0.64 under jpeg60 and avif_q40 (clean 0.709), and to 0.65 under webp_q50.
5. **HGB is not competitive** (M 0.248) and not bit-reproducible across machines (§6).
6. **Shared head worse than photo head** (0.542 vs 0.569). Not adopted.
7. **The real-source probe still separates the three authentic sources:** accuracy 0.927 vs majority 0.648 (Day 1: 0.978 vs 0.472). This is descriptive. The content/source shortcut is reduced but not removed; per-source FPR reporting stays mandatory.
8. **forensic16 and context separate real from fake on their own** (AUC 0.72–0.90; probes only). They are **not** detector inputs in the approved Day-3 design. Their use in Day 5 is limited to what the approved fusion design allows (see the Day-4 plan, §7).

## 6. Incidents and records

* **D3-001, D3-002, E1:** earlier records, unchanged.
* **D3-003 (2026-12-22): HGB laptop-vs-Colab difference.** On the chroma unit, k is 2 vs 3 of 14.
  * Diagnosed as HGB floating-point sensitivity: changing the thread count, or a 1-ulp input change on the same laptop, reproduces it, while LR and MLP stay stable.
  * Since then the local parity check gates only the classifiers the laptop still fits; the HGB record is kept as informational.
  * No HGB result was recomputed or mixed. Stage 2a is robust: a one-image shift in every family would move HGB's M by at most 0.047, against a 0.32 gap.
  * No methodology amendment was required. See `AUDIT_HISTORY_V3.md` and `day3_results/cpu_parity_local/hgb_diagnosis.json`.
* **The one-image MLP refit difference (§3)** is recorded here.

## 7. "Deployed candidate": what exists and what does not

* **Exists:** the chosen candidate's definition and its nested out-of-fold evaluation (5 outer-fold models, each refit inside the run). **No Day-3 model file was saved or exported:** the r2 trainer stores metrics, thresholds and outer scores (`chosen_outer_scores.npz`), not fitted weights.
* **Still to do, as the approved plan foresees (Day 5):**
  1. fit the chosen candidate once on the whole train role (MLP seed 0, CF cap25, photo head, combined CLIP-L/14 multicrop + DINOv2-B features);
  2. score the calibration and dev_eval roles;
  3. calibrate there.
* **The deployed V3 global head is that refit, not any Day-3 file.**

## 8. Measured laptop runtime of the chosen global path (relevant to G7, Day 6)

Measured on this laptop (i7-1165G7, CPU, synthetic 512 px input; `local_day4/logs/bench_cpu_t4.json`):

| Component | 4 threads | 8 threads |
|---|---|---|
| CLIP-L/14 multicrop (6 views) | 6.12 s | 5.62 s |
| DINOv2-B single view | 0.26 s | – |
| **Global path** | **6.38 s** | about 5.9 s |

* **G7 requires a median ≤ 6 s end-to-end,** including the Day-4 local branch. The global path alone is already at that limit.
* G7 does not stop the pilot. Its criteria `on_fail` is "cheaper backbone/view configuration; above 10 s the runtime target is reported as not met".
* This is an early warning, not a verdict. The owner decision belongs in the Day-6 spec.
