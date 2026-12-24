# V3 Day 3: global photo head, CF comparison, G3/G4 (development data, train role)

Modern families (>= 10 train-role images): chroma (14), cyberrealistic-pony-v14-0 (12), cyberrealistic-xl-v9-0 (10), dit (22), flux (245), grok-2-image-1212 (12), pixart (189), playground (189), qwen-image (10), sd-turbo (10), sd1-finetunes (213), sd3 (183), sdxl (248)
Not evaluable (n < 30, criteria minimum_n): ['chroma', 'cyberrealistic-pony-v14-0', 'cyberrealistic-xl-v9-0', 'dit', 'grok-2-image-1212', 'qwen-image', 'sd-turbo']

Chosen: `combined:clip_l14_multi+dino_b_single|mlp|cf-cap25|photo`; CF mode: cap25

| candidate | M (mean LOGO TPR) | min | FPR OI | FPR OF | FPR CF | V3-F TPR |
|---|---|---|---|---|---|---|
| clip_b32_single|lr|C0.0001|cf-include|photo | 0.306 | 0.045 | 0.004 | 0.059 | 0.009 | 0.343 |
| clip_b32_single|lr|C0.001|cf-include|photo | 0.340 | 0.000 | 0.004 | 0.065 | 0.014 | 0.419 |
| clip_b32_single|lr|C0.01|cf-include|photo | 0.271 | 0.000 | 0.005 | 0.051 | 0.014 | 0.352 |
| clip_b32_single|lr|C0.1|cf-include|photo | 0.233 | 0.045 | 0.006 | 0.043 | 0.011 | 0.318 |
| clip_l14_multi|lr|C0.0001|cf-include|photo | 0.437 | 0.182 | 0.004 | 0.056 | 0.002 | 0.562 |
| clip_l14_multi|lr|C0.001|cf-include|photo | 0.465 | 0.136 | 0.003 | 0.056 | 0.002 | 0.622 |
| clip_l14_multi|lr|C0.01|cf-include|photo | 0.464 | 0.136 | 0.007 | 0.056 | 0.002 | 0.589 |
| clip_l14_multi|lr|C0.1|cf-include|photo | 0.399 | 0.045 | 0.009 | 0.065 | 0.007 | 0.537 |
| clip_l14_single|lr|C0.0001|cf-include|photo | 0.327 | 0.045 | 0.002 | 0.056 | 0.000 | 0.387 |
| clip_l14_single|lr|C0.001|cf-include|photo | 0.437 | 0.045 | 0.003 | 0.059 | 0.009 | 0.547 |
| clip_l14_single|lr|C0.01|cf-include|photo | 0.421 | 0.045 | 0.008 | 0.040 | 0.009 | 0.528 |
| clip_l14_single|lr|C0.1|cf-include|photo | 0.334 | 0.000 | 0.007 | 0.032 | 0.005 | 0.405 |
| combined:clip_l14_multi+dino_b_single|hgb|cf-include|photo | 0.248 | 0.000 | 0.005 | 0.024 | 0.000 | 0.423 |
| combined:clip_l14_multi+dino_b_single|lr|C0.0001|cf-include|photo | 0.426 | 0.045 | 0.003 | 0.054 | 0.009 | 0.605 |
| combined:clip_l14_multi+dino_b_single|lr|C0.001|cf-include|photo | 0.500 | 0.091 | 0.007 | 0.048 | 0.011 | 0.683 |
| combined:clip_l14_multi+dino_b_single|lr|C0.01|cf-include|photo | 0.468 | 0.136 | 0.009 | 0.048 | 0.005 | 0.663 |
| combined:clip_l14_multi+dino_b_single|lr|C0.1|cf-include|photo | 0.466 | 0.167 | 0.010 | 0.043 | 0.005 | 0.645 |
| combined:clip_l14_multi+dino_b_single|mlp|cf-cap25|photo | 0.569 | 0.091 | 0.009 | 0.059 | 0.007 | 0.762 |
| combined:clip_l14_multi+dino_b_single|mlp|cf-cap25|shared | 0.542 | 0.091 | 0.009 | 0.054 | 0.007 | 0.753 |
| combined:clip_l14_multi+dino_b_single|mlp|cf-exclude|photo | 0.530 | 0.000 | 0.005 | 0.054 | 0.027 | 0.779 |
| combined:clip_l14_multi+dino_b_single|mlp|cf-include|photo | 0.569 | 0.091 | 0.009 | 0.059 | 0.007 | 0.762 |
| dino_b_single|lr|C0.0001|cf-include|photo | 0.275 | 0.000 | 0.009 | 0.051 | 0.034 | 0.316 |
| dino_b_single|lr|C0.001|cf-include|photo | 0.315 | 0.045 | 0.011 | 0.056 | 0.016 | 0.439 |
| dino_b_single|lr|C0.01|cf-include|photo | 0.280 | 0.045 | 0.017 | 0.059 | 0.011 | 0.438 |
| dino_b_single|lr|C0.1|cf-include|photo | 0.252 | 0.045 | 0.020 | 0.067 | 0.011 | 0.412 |

G3: PASS
G3 (b) amended A1 (primary; families ['flux', 'pixart', 'playground', 'sd1-finetunes', 'sd3', 'sdxl']): mean 0.6174509591017098, min 0.3442622950819672 -> MET
G3 (b) original rule (families ['chroma', 'cyberrealistic-pony-v14-0', 'cyberrealistic-xl-v9-0', 'dit', 'flux', 'grok-2-image-1212', 'pixart', 'playground', 'qwen-image', 'sd-turbo', 'sd1-finetunes', 'sd3', 'sdxl']): mean 0.569, min 0.091, not evaluable ['chroma', 'cyberrealistic-pony-v14-0', 'cyberrealistic-xl-v9-0', 'dit', 'grok-2-image-1212', 'qwen-image', 'sd-turbo'] -> NOT MET; G3 under the original rule: NOT MET
Smaller families (descriptive): chroma 5/14, cyberrealistic-pony-v14-0 10/12, cyberrealistic-xl-v9-0 10/10, dit 2/22, grok-2-image-1212 5/12, qwen-image 4/10, sd-turbo 6/10

G4: PASS
