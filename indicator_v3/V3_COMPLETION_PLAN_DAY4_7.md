# V3 completion plan: Day 3 (CPU resume) to Day 7 (pilot)

**Prepared 2026-12-20.** This is a plan, not an approval. No GPU run is scheduled. Nothing here changes:
* the criteria (`config/v3_dev_criteria.json`, c5ec4e42);
* the Day-3 spec (4b0bde83);
* amendments A1 and E1;
* the pilot design;
* V1, V2 or the thesis checkpoint.

## 0. Where V3 stands (verified locally vs reported by the owner)

| Item | Status | Evidence |
|---|---|---|
| Day 2 data: 5,998 images; G1 and G2 PASS | verified | `results/day2/DAY2_REVIEW.md` |
| Feature extraction: 184,047 eligible rows (E1 applied) | verified from the records | `results/day3/INCIDENT_D3-002.md`; approvals |
| 16 saved candidates = the stage-1 grid (4 features × LR C 1e-4…1e-1) | **reported by the owner; not on the laptop** | `MyDrive/AAWF_indicator_v3/day3/train/candidates/` (cell 5 of the CPU notebook lists them) |
| Best saved: `clip_l14_multi\|lr\|C0.001`: V3-F 0.622, all full-AI 0.585, mean LOGO 0.518, min LOGO 0.268, three FPRs < 0.07 | reported by the owner | same folder |
| Remaining Day 3 | not run | see §1 |

**What the reported numbers mean for G3** (targets frozen):
* G3 (a): every authentic source FPR ≤ 0.07. Reported **met**.
* G3 (b), under A1: mean LOGO TPR ≥ 0.60 and minimum ≥ 0.30. Reported 0.518 and 0.268, so **not met** for this candidate.
* G3 (c): V3 paired TPR ≥ 0.70. Reported 0.622, so **not met** for this candidate.

The remaining approved candidates may change this:
* stage 1: the CLIP + DINOv2 combinations;
* stage 2a: MLP and HGB;
* stage 2b: the Community Forensics modes.

They must be run as specified. The targets stay as they are. G3 and G4 do not stop the pipeline (criteria `stopping`); a failed gate is reported.

## 1. Day 3 remaining (CPU, no GPU): `colab/V3_Day3_CPU_Resume_r2.ipynb` (revision 2, 2026-12-21: same results, faster; see DAY3_CPU_RESUME_RUNBOOK.md)

All of this is approved work. The spec fixes both the candidate order and every decision:

| Step | Candidates | Rule (spec) |
|---|---|---|
| Stage 1b | 4: best CLIP feature + `dino_b_single`, LR C ∈ {1e-4, 1e-3, 1e-2, 1e-1} | winner W1 = highest M (mean LOGO TPR); ties within 0.01 → cheaper |
| Stage 2a | W1 feature with LR (saved), MLP, HGB | best M; ties → lr < mlp < hgb |
| Stage 2b | CF include (= 2a winner, saved), exclude, cap25 | include / cap25 only if M is not lower by > 0.01 and no source FPR is higher by > 0.01 versus exclude |
| Stage 2c | shared photo + graphic head | adopted only if M is higher by > 0.01 |
| Final | chosen candidate: G3 (a)–(e), G4, GAN-family LOGO (reported) | criteria |
| Probes | forensic16 / context separability, real-source probe | descriptive only |

**Not in the approved candidate set:**
* **Forensic features** (forensic16) as a detector input. Day 3 uses them only in the probes. Adding them as a candidate would need a recorded amendment, approved before any result is seen.
* **DINOv2-small.** The approved backbone is `dino_b`.

## 2. Thresholds: what failed in V2 and how V3 is checked

**V2 failure:**
* The deployed photo threshold `t_detect = 1.959` was set on a standardised scale, s = (p − μ₀)/σ₀.
* A probability p ≤ 1 can reach at most s = 1.9506 there, so the photo head could never flag an image: the threshold was unreachable.
* The development pipeline had not applied the deployed scale end to end.

**Day 3 (now, `eval/v3_consolidate.threshold_audit`)** checks:
* **One scale.** The score is the classifier logit (`decision_function`), the same function at threshold selection and at test. No standardisation or probability mapping comes between them.
* **Rule integrity.** In every saved candidate, each outer-fold t equals the maximum of the three per-source inner 95th percentiles, and every source contributed scores.
* **Reachability.** For the chosen candidate, in each fold, t lies inside the attainable score range of the outer-test rows. The clean negatives and positives flagged at t are counted.
* **Stored decisions.** Every stored flag equals score ≥ t.
* **CPU/GPU parity** (`v3_cpu_resume.parity`):
  * the saved GPU stage-1 candidate is recomputed with sklearn on CPU;
  * fold thresholds and every rate are compared;
  * any |Δ rate| > 0.005 stops the run for an owner decision.

**Day 5–6 requirements.** Built into the Day-5/6 code, they are tests rather than intentions:
1. The threshold is stored with the name and parameters of the exact score transform the bundle applies (logit, Platt or isotonic), never as a bare number.
2. **Reachable by construction.** For a probability-scale threshold, t < max of the calibrated output over the calibration rows, and at least one calibration positive reaches it. With isotonic calibration, the top plateau must be ≥ t. This is how V2 failed, so it is a hard check.
3. **Single deployed rule.** The deployed decision cannot know the image's source. If thresholds are fitted per source, the deployed t is their maximum (as in the nested rule), and that one t is what G6 evaluates.
4. **Replay test.** The frozen bundle's own `decide()` re-scores every calibration-role and dev_eval-role row from the stored features. It must reproduce the Day-5 scores to within 1e-6 and the decisions 100 %.
5. G8 (criteria): 50/50 identical decisions and every score within 1e-4 on the G7 images before the pilot is opened.

## 3. Day 4 to Day 7: CPU or GPU

| Day | Work | Gate | CPU or GPU | Estimate |
|---|---|---|---|---|
| 4 | Native-resolution **patch embeddings** for the partial-detection images (V3 P 600 + their A / A_reenc sources + V1 P/A; about 2,100 images) | – | **GPU, genuinely needed:** hundreds of backbone crops per image; on CPU roughly 1–2 s per crop gives days, not hours | L4 2–4 h (≈ 10–20 units); **not scheduled** |
| 4 | Box labels from masks, local LR head, image score, pixel threshold on inner folds, V2 local comparator on the same folds | G5 | CPU | 1–3 h on 2 vCPU |
| 5 | Global-head scores for the calibration and dev_eval roles (features already extracted for every role on Day 3) | – | CPU | < 0.5 h |
| 5 | Isotonic calibration and thresholds on the calibration role; per-source FPR with Clopper-Pearson; ECE on dev_eval; fixed-weight fusion with the Day-4 local score | G6 | CPU | < 1 h |
| 5 | K_UNK_V3 (unseen-condition) rows for dev_eval, **only if the protocol requires them** | – | GPU if required (new extraction) | L4 ≈ 0.5–1 h; decided before Day 5 |
| 6 | Laptop end-to-end runtime (50 dev_eval images) | G7 (runtime) | laptop CPU (by definition) | < 1 h |
| 6 | Agreement: laptop float32 vs stored Colab float16 decisions on the same 50 images | G7 (parity) | CPU: the float16 features already exist from Day 3 | < 0.5 h |
| 6 | Freeze: hash every model, threshold, calibration and code file; rerun the 50 images | G8 | CPU | < 0.5 h |
| 7 | **Pilot, scored once** with the frozen bundle: 360 images × 6 conditions; V2 comparator on the same images | report | **CPU feasible.** This is the deployed path; about 2,160 scorings at ≤ 6 s (the G7 target) ≈ 3.6 h on the laptop. A GPU (≈ 1 h) is optional. | 3–4 h CPU |

**Only one GPU need remains: the Day-4 patch features (and K_UNK, if required).**
* Day 4 code still has to be written for V3. `local_det/` holds the V2 copies.
* A Day-4 spec has to be approved before any fit, as for Day 3.
* The PROTOCOL §13 slip rule stays in force: Day 5 fusion is fixed-weight only.

**What would let Day 4 avoid the GPU entirely:**
* G5 could be run on the V2 local method's existing development features, which are already on Drive. The V2 method is G5's comparator.
* That is an amendment, though, because G5's data and method are frozen as V3 native-resolution features.
* I don't propose it unless you want to avoid all GPU use.

## 4. Consolidated metrics (what the final report will contain)

`eval/v3_consolidate.py` writes `day3/train/consolidated/day3_metrics.json` and `DAY3_METRICS.md` from the saved outputs:

| Metric | Definition (development data, train role, nested out-of-fold) |
|---|---|
| Confusion matrix | TP / FN / FP / TN on clean outer-test photo rows; positive = full-AI, negative = authentic (three mandatory sources) |
| Accuracy, precision, F1, balanced accuracy | from the confusion matrix; reported with the prevalence, because accuracy, precision and F1 depend on the development class mix |
| Recall (TPR), FPR, FNR, specificity | class-mix independent |
| ROC-AUC | per outer fold (primary) and pooled (mixes five models' scales; secondary) |
| Per-source FPR | k / n with exact 95 % Clopper-Pearson interval; G3 (a) |
| Paired detection | V3 F TPR (G3 (c)) and V3 A FPR |
| Per generator | TPR per positive source and per generator family (in-distribution) |
| Unseen families | LOGO TPR per family, A1 primary mean / min (G3 (b)), original-rule verdict, GAN families (reported) |
| Robustness | per condition: TPR, FPR per source, accuracy; G4 median drop and source × family FPR |
| V2 vs V3 | G3 (d): the same rows and the same nested threshold for the frozen V2 head. G3 (e): V2 at its original threshold (0 by construction). The qualifiers are printed with the numbers: development data; V2-reused negatives in-sample for V2; V2 sealed-test numbers are not comparable. |
| G0–G8 | verdict table from the gate files: G0 met; G1 and G2 PASS; G3 and G4 from Day 3; G5–G8 "not evaluated yet" until their day |

Later days add:
* Day 4: localisation (image-level AUC and pixel F1 at the frozen pixel threshold; small regions descriptive).
* Day 5: calibrated operating point (dev_eval per-source FPR, ECE).
* Day 6: runtime and parity.
* Day 7: pilot metrics, reported once with the same definitions.

## 5. Safeguards kept

* **Criteria, thresholds, spec, A1 and E1 unchanged.** The CPU resume reuses the trainer byte-for-byte (sha256 `676e324c…`, the same as in package f50169bb).
* No difficult sample removed.
* No selection on calibration, dev_eval or pilot data.
* The pilot is opened only after G8.
* No write into V1, V2 or the thesis checkpoint.
* **Owner decisions needed later, none now:**
  1. if the CPU/GPU parity check stops;
  2. the Day-4 spec, and whether to use the GPU for patch features;
  3. K_UNK_V3 for Day 5, yes or no.
