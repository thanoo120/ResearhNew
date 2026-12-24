# V3 Day 3: consolidated development metrics (chosen candidate)

development data, train role, nested out-of-fold outer-test rows (5 outer folds, threshold per fold from inner folds); positives = full-AI photos, negatives = authentic photos of the three mandatory sources; partial images are Day 4 (G5)

Chosen: `combined:clip_l14_multi+dino_b_single|mlp|cf-cap25|photo`; Community Forensics mode: cap25

## Clean images: confusion matrix (positive = full-AI photo)

| TP | FN | FP | TN | n | prevalence | accuracy | precision | recall (TPR) | F1 | FPR | FNR | balanced acc. | ROC-AUC (mean of folds) | ROC-AUC (pooled) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1210 | 496 | 38 | 2264 | 4008 | 0.426 | 0.867 | 0.970 | 0.709 | 0.819 | 0.017 | 0.291 | 0.846 | 0.968 | 0.969 |

Accuracy, precision and F1 depend on the development class mix (prevalence above); TPR and FPR do not.

## Per negative source FPR (clean; G3 (a) limit 0.07)

| source | k/n | FPR | 95 % CI |
|---|---|---|---|
| open_images | 13/1491 | 0.009 | 0.005-0.015 |
| openfake_real | 22/372 | 0.059 | 0.037-0.088 |
| community_forensics | 3/439 | 0.007 | 0.001-0.020 |

Paired V3 Open Images set (G3 (c), target 0.70): TPR 672/881 = 0.763

## Unseen generator families (LOGO; G3 (b) A1: mean >= 0.60, min >= 0.30)

| family | k/n | TPR | evaluable |
|---|---|---|---|
| chroma | 5/14 | 0.357 | False |
| cyberrealistic-pony-v14-0 | 10/12 | 0.833 | False |
| cyberrealistic-xl-v9-0 | 10/10 | 1.000 | False |
| dit | 2/22 | 0.091 | False |
| flux | 99/245 | 0.404 | True |
| grok-2-image-1212 | 5/12 | 0.417 | False |
| pixart | 178/189 | 0.942 | True |
| playground | 155/189 | 0.820 | True |
| qwen-image | 4/10 | 0.400 | False |
| sd-turbo | 6/10 | 0.600 | False |
| sd1-finetunes | 117/213 | 0.549 | True |
| sd3 | 63/183 | 0.344 | True |
| sdxl | 160/248 | 0.645 | True |

A1 primary families ['flux', 'pixart', 'playground', 'sd1-finetunes', 'sd3', 'sdxl']: mean 0.617, min 0.344 -> MET

## Per positive source and generator family (in-distribution, clean)

| positive source | k/n | TPR |
|---|---|---|
| v1_F | 9/14 | 0.643 |
| v2_cf | 315/445 | 0.708 |
| v2_openfake | 14/19 | 0.737 |
| v3_F:flux_schnell | 111/170 | 0.653 |
| v3_F:pixart_sigma | 180/189 | 0.952 |
| v3_F:playground_v25 | 162/182 | 0.890 |
| v3_F:sd35_medium | 84/177 | 0.475 |
| v3_F:sdxl | 135/163 | 0.828 |
| v3_openfake | 200/347 | 0.576 |

| generator family | k/n | TPR |
|---|---|---|
| anima-preview | 6/6 | 1.000 |
| anima-preview2 | 7/7 | 1.000 |
| animagine-xl-3-0 | 2/2 | 1.000 |
| animagine-xl-3-1 | 4/5 | 0.800 |
| animagine-xl-4-0 | 1/1 | 1.000 |
| biggan | 21/26 | 0.808 |
| chroma | 5/14 | 0.357 |
| cyberrealistic-pony-v14-0 | 11/12 | 0.917 |
| cyberrealistic-pony-v14-1 | 7/9 | 0.778 |
| cyberrealistic-pony-v15-0 | 5/6 | 0.833 |
| cyberrealistic-pony-v16-0 | 7/9 | 0.778 |
| cyberrealistic-xl-v9-0 | 10/10 | 1.000 |
| dalle-3 | 5/7 | 0.714 |
| dit | 3/22 | 0.136 |
| flux | 139/245 | 0.567 |
| grok-2-image-1212 | 6/12 | 0.500 |
| hidream-i1-full | 1/5 | 0.200 |
| kolors-v1-0 | 4/5 | 0.800 |
| mystic | 3/8 | 0.375 |
| pixart | 180/189 | 0.952 |
| playground | 168/189 | 0.889 |
| progan | 32/32 | 1.000 |
| qwen-image | 5/10 | 0.500 |
| realistic-vision-v5-1-novae | 3/5 | 0.600 |
| sd-2-1 | 3/8 | 0.375 |
| sd-turbo | 7/10 | 0.700 |
| sd-xl-v1-0-vae-fix | 9/9 | 1.000 |
| sd1-finetunes | 142/213 | 0.667 |
| sd3 | 84/183 | 0.459 |
| sdxl | 188/248 | 0.758 |
| seedream-v4-0 | 3/5 | 0.600 |
| seedream-v4-5 | 3/5 | 0.600 |
| studio-ghibli-wan2-1-t2v-14b-v1-0 | 1/2 | 0.500 |
| stylegan2 | 23/27 | 0.852 |
| stylegan2-ada | 19/28 | 0.679 |
| stylegan3 | 24/27 | 0.889 |
| styleganxl | 8/32 | 0.250 |
| stylesanxl | 24/34 | 0.706 |
| styleswin | 27/27 | 1.000 |
| tiny-random-sana | 7/7 | 1.000 |
| wan-video-2-2 | 3/5 | 0.600 |

## Robustness (G4: median TPR drop 0.025, PASS)

| condition | TPR | FPR OI | FPR OF | FPR CF | accuracy |
|---|---|---|---|---|---|
| avif_q40 | 0.643 | 0.019 | 0.062 | 0.014 | 0.834 |
| avif_q60 | 0.708 | 0.019 | 0.065 | 0.009 | 0.862 |
| blur0.4 | 0.705 | 0.009 | 0.062 | 0.007 | 0.865 |
| blur0.8 | 0.660 | 0.008 | 0.065 | 0.009 | 0.845 |
| clean | 0.709 | 0.009 | 0.059 | 0.007 | 0.867 |
| crop0.6 | 0.679 | 0.014 | 0.070 | 0.011 | 0.851 |
| crop0.8 | 0.706 | 0.009 | 0.059 | 0.009 | 0.865 |
| jpeg60 | 0.642 | 0.006 | 0.043 | 0.011 | 0.840 |
| jpeg80 | 0.685 | 0.009 | 0.059 | 0.009 | 0.856 |
| noise2 | 0.692 | 0.010 | 0.070 | 0.009 | 0.858 |
| noise4 | 0.673 | 0.009 | 0.067 | 0.011 | 0.850 |
| resize0.5 | 0.690 | 0.013 | 0.056 | 0.014 | 0.857 |
| resize0.75 | 0.703 | 0.011 | 0.062 | 0.009 | 0.863 |
| resize0.75+webp_q70 | 0.662 | 0.020 | 0.062 | 0.011 | 0.842 |
| resize1.5 | 0.703 | 0.009 | 0.065 | 0.007 | 0.864 |
| webp_q50 | 0.651 | 0.019 | 0.065 | 0.018 | 0.837 |
| webp_q70 | 0.668 | 0.017 | 0.062 | 0.014 | 0.845 |
| webp_q90 | 0.701 | 0.013 | 0.059 | 0.009 | 0.861 |

## V2 vs V3 (qualified)

Same rows, same nested threshold procedure (G3 (d)): V3 TPR 0.763 vs V2 0.180; improvement 0.582 (target 0.20).
V2 as deployed (G3 (e), reported only): TPR 0.000; its threshold equals p > 1.0029.

* Development data (train role, out-of-fold), not the independent pilot; the pilot comparison is Day 7.
* G3 (d) gives the frozen V2 head the same nested threshold on its own scores; V2-reused negatives were in V2's training data (in-sample for V2), which can only favour V2.
* G3 (e) is V2 as deployed: its photo threshold needs p > 1.0029, so it flags nothing by construction.
* V2 sealed-test figures (photo 0/540) are on different data and are not directly comparable with these numbers.

## Gates G0-G8

| gate | what | verdict | stops pipeline | source |
|---|---|---|---|---|
| G0 | reuse | MET | False | config/v3_dev_criteria.json G0.status |
| G1 | data integrity | PASS | True | day2_dev/gates/G1.json pass |
| G2 | processing-history shortcut | PASS | True | day2_dev/gates/G2.json pass |
| G3 | global photo detection | PASS | False | day3/train/gates/G3.json pass |
| G4 | robustness (global) | PASS | False | day3/train/gates/G4.json pass |
| G5 | partial photo detection | not evaluated yet (Day 4) | False | - |
| G6 | operating point | not evaluated yet (Day 5) | False | - |
| G7 | runtime and parity | not evaluated yet (Day 6) | False | - |
| G8 | freeze | not evaluated yet (Day 6) | True | - |
