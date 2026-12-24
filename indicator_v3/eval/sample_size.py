"""Write indicator_v2/config/v2_test_design.json (the canonical sealed-test cell list) and check EVERY cell against the statistical
requirement of the criterion it carries, per negative class, per domain and per generator. No pooling of negative classes.
Exact Clopper-Pearson (two-sided 95%) throughout. Output: indicator_v2/eval/sample_size_check.json + printed table."""
import json, math, os
import numpy as np
from scipy.stats import beta, binom

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CFG = os.path.join(ROOT, "indicator_v2", "config", "v2_test_design.json")
OUT = os.path.join(ROOT, "indicator_v2", "eval", "sample_size_check.json")
up = lambda k, n: 1.0 if k >= n else float(beta.ppf(0.975, k + 1, n - k))
lo = lambda k, n: 0.0 if k <= 0 else float(beta.ppf(0.025, k, n - k + 1))

# ---- canonical sealed-test design (one image per source per cell; sources disjoint between photo cells only where stated) ----
CELLS = [
 # domain, cell, n, role, source / generator, criterion ids
 ("photo", "A", 120, "negative", "Open Images V7 TEST split (CC BY 2.0; not COCO; not V1 ids/pHash)", ["S1", "S4", "S7", "S8"]),
 ("photo", "N", 120, "negative", "conventional edits (V1 methods) of the A sources, one per source", ["S1", "S4", "S7", "S8"]),
 ("photo", "A_ext", 120, "negative_secondary", "OpenFake test reals (DOCCI 60 + ImageNet 60): source-shift check", ["S1b"]),
 ("photo", "V", 120, "report_only", "VAE reconstructions (sd-vae-ft-mse 60 + sdxl-vae 60) of A sources", []),
 ("photo", "F_seen_sdxl", 120, "positive", "SDXL-base full generation (seen family)", ["S2", "S4", "S8"]),
 ("photo", "P_seen_sdxl_spliced", 120, "positive", "SDXL-inpaint spliced, mask strata 40 small (1-5%) / 40 medium (5-15%) / 40 large (15-35%)", ["S2", "S4", "S6", "S8"]),
 ("photo", "P_unseen_kandinsky_spliced", 120, "positive_unseen", "Kandinsky 2.2 inpaint spliced (family excluded from all V2 training)", ["S3", "S6"]),
 ("photo", "F_unseen_gpt-image-1.5", 60, "positive_unseen", "OpenFake core test split, strictly eligible photo prompts (PROTOCOL §6.5)", ["S3"]),
 ("photo", "F_unseen_midjourney-7", 60, "positive_unseen", "OpenFake core test split, strictly eligible photo prompts (PROTOCOL §6.5)", ["S3"]),
 ("photo", "F_unseen_nano-banana-pro", 60, "positive_unseen", "OpenFake core test split, strictly eligible photo prompts (Gemini family, as EXT-001; PROTOCOL §6.5)", ["S3"]),
 ("graphic", "H", 120, "negative", "CGL-Dataset TEST originals 60 + Magazine reserved categories 60 (pHash-deduplicated)", ["S1", "S4", "S7", "S8"]),
 ("graphic", "Ng", 120, "negative", "conventional edits of the H sources (text replace, copy-move, element splice, colour edit), one per source", ["S1", "S4", "S7", "S8"]),
 ("graphic", "G_seen", 120, "positive", "SDXL-base 60 + PixArt-Sigma 60 posters (seen families)", ["S2", "S4", "S8"]),
 ("graphic", "M", 120, "positive", "mixed: AI inpaint inside human design 80 (strata 40 small 1-5% / 40 >=5%) + human text/logo overlay on AI poster 40", ["S2", "S4", "S6", "S8"]),
 ("graphic", "G_unseen_kandinsky", 60, "positive_unseen", "Kandinsky 2.2 text-to-image posters", ["S3"]),
 ("graphic", "G_unseen_gpt-image-1.5", 60, "positive_unseen", "OpenFake core test split, strictly eligible design prompts (PROTOCOL §6.5); prompts disjoint from every other cell", ["S3"]),
 ("graphic", "G_unseen_z-image-turbo", 60, "positive_unseen", "OpenFake core test split, strictly eligible design prompts (PROTOCOL §6.5); replaces midjourney-7 (36 eligible prompts < 60; owner approval 2026-12-06); prompts disjoint from every other cell", ["S3"]),
]
RESERVED_CONDITIONS = ["webp_q80", "social_chain_1080_jpeg75", "design_tool_png_reexport", "screenshot_rescale_0.8"]


def kmax_fp(n, ub):
    return max([k for k in range(n + 1) if up(k, n) <= ub] or [-1])


def s5_power(n_clusters, n_singletons, n_pos_images, delta, wtpr=0.60, sims=300, B=500, seed=1):
    """Power of the S5 rule (a) under the ACTUAL procedure: worst-condition TPR over 8 conditions, positives pooled, paired
    source-cluster bootstrap, lower 95% bound > 0. Detection is simulated from a latent score with an image component shared by
    conditions and methods (so the two methods are highly concordant, as fused detectors of the same features are), a cluster
    component for images derived from one source, and method-specific noise. AAWF has +delta TPR in every condition."""
    from scipy.stats import norm
    rng = np.random.default_rng(seed); C = 8; base = np.linspace(wtpr, 0.90, C)            # condition TPRs of C*; worst = wtpr
    per = (n_pos_images - n_singletons) // n_clusters
    cl = np.r_[np.repeat(np.arange(n_clusters), per), n_clusters + np.arange(n_singletons)]; n = len(cl); K = cl.max() + 1
    hits = 0
    for _ in range(sims):
        z = 0.5 * rng.normal(size=K)[cl][:, None] + 0.75 * rng.normal(size=n)[:, None] + 0.35 * rng.normal(size=(n, C))
        sd = np.sqrt(0.25 + 0.5625 + 0.1225 + 0.09)
        dC = z + 0.3 * rng.normal(size=(n, C)) > norm.ppf(1 - base) * sd
        dA = z + 0.3 * rng.normal(size=(n, C)) > norm.ppf(1 - np.minimum(base + delta, 0.999)) * sd
        Wk = rng.multinomial(K, np.full(K, 1 / K), size=B).astype(float); w = Wk[:, cl]            # bootstrap weights per image
        tA = (w @ dA) / w.sum(1, keepdims=True); tC = (w @ dC) / w.sum(1, keepdims=True)
        d = tA.min(1) - tC.min(1)
        hits += np.percentile(d, 2.5) > 0
    return round(hits / sims, 3)


def power_checks(rows):
    """Remaining statistical checks before the freeze (written to eval/power_checks.json)."""
    out = {}
    pS1 = float(binom.cdf(kmax_fp(120, 0.10), 120, 0.025))
    sens = {"F_seen_sdxl": (120, 0.90), "P_seen_sdxl_spliced": (80, 0.65), "G_seen": (120, 0.90), "M": (80, 0.65)}
    pS2 = {c: round(float(1 - binom.cdf(math.ceil({120: 0.80, 80: 0.50}[n] * n) - 1, n, p)), 3) for c, (n, p) in sens.items()}
    out["H1_H2_joint_power"] = {
        "assumptions": "true per-class FPR 0.025 (dev target); seen full-AI TPR 0.90; partial (region >= 5%) TPR 0.65; cells independent",
        "S1_per_negative_cell": round(pS1, 3),
        "H1_photo": round(pS1 ** 2 * pS2["F_seen_sdxl"] * pS2["P_seen_sdxl_spliced"], 3),
        "H2_graphic": round(pS1 ** 2 * pS2["G_seen"] * pS2["M"], 3), "S2_per_cell": pS2,
        "note": "the binding constraint is S1 (<= 5 FP of 120 in each of two negative cells); the 2.5 % dev operating point is chosen for this"}
    def p3(n, t):
        k = min(k for k in range(n + 1) if lo(k, n) > 0.10); return float(1 - binom.cdf(k - 1, n, t))
    out["H3_joint_power"] = {t: {"photo (120 + 3 x 60)": round(p3(120, t) * p3(60, t) ** 3, 3), "graphic (3 x 60)": round(p3(60, t) ** 3, 3)}
                             for t in (0.20, 0.25, 0.30, 0.35, 0.50)}
    out["S5_power_simulated"] = {
        "procedure": "worst-condition TPR over 8 conditions, cluster bootstrap B=500 per simulation, 300 simulations, C* worst-condition TPR 0.60",
        "photo (120 source clusters x 3 images + 180 singletons = 540)": {d: s5_power(120, 180, 540, d) for d in (0.02, 0.04, 0.06, 0.08)},
        "graphic (120 clusters x 2 + 180 singletons = 420)": {d: s5_power(120, 180, 420, d) for d in (0.02, 0.04, 0.06, 0.08)}}
    k = kmax_fp(80, 0.10)
    out["design_effect_1.5_sensitivity"] = {"n_eff": 80, "max_FP_for_upper<=0.10": k, "equivalent_rate": round(k / 80, 3),
                                           "power_if_true_FPR_0.025": round(float(binom.cdf(k, 80, 0.025)), 3)}
    return out


def main():
    rows = []
    for dom, cell, n, role, src, crit in CELLS:
        r = {"domain": dom, "cell": cell, "n": n, "role": role, "source": src, "criteria": crit}
        if role.startswith("negative"):
            k = kmax_fp(n, 0.10); r["S1_max_false_positives_for_upper<=0.10"] = k; r["S1_point_at_kmax"] = round(k / n, 3)
            r["S1_ok"] = k >= 0 and k / n <= 0.05 and k >= 3          # >= 3 FP tolerance so the criterion is not a zero-FP lottery
            k4 = kmax_fp(n, 0.15); r["S4_per_condition_max_FP_for_upper<=0.15"] = k4
            r["power_S1_if_true_FPR_0.02/0.03/0.04"] = [round(float(binom.cdf(k, n, p)), 3) for p in (0.02, 0.03, 0.04)]
        if role == "positive":
            n_eff = 80 if cell in ("P_seen_sdxl_spliced", "M") else n          # S2 for P/M counts regions >= 5% only
            need = 0.5 if n_eff == 80 else 0.8; k = math.ceil(need * n_eff)
            r["S2_n_effective"] = n_eff; r["S2_required_point"] = need; r["S2_CP_lower_at_required_point"] = round(lo(k, n_eff), 3)
            r["S2_ok_vs_FPR_upper_0.10"] = lo(k, n_eff) > 0.10
            r["power_S2_if_true_sens_+0.10"] = round(float(1 - binom.cdf(k - 1, n_eff, need + 0.10)), 3)
        if role == "positive_unseen":
            kmin = min(k for k in range(n + 1) if lo(k, n) > 0.10)
            r["S3_min_detections_for_CP_lower>0.10"] = kmin; r["S3_min_rate"] = round(kmin / n, 3)
            r["power_S3_if_true_sens_0.25/0.35/0.50"] = [round(float(1 - binom.cdf(kmin - 1, n, p)), 3) for p in (0.25, 0.35, 0.50)]
        rows.append(r)
    neg = {d: [r for r in rows if r["domain"] == d and r["role"] == "negative"] for d in ("photo", "graphic")}
    pos = {d: sum(r["n"] for r in rows if r["domain"] == d and r["role"].startswith("positive")) for d in ("photo", "graphic")}
    # S5 AAWF paired comparison: minimum detectable difference in TPR (McNemar-type normal approx, alpha .05 two-sided, power .8),
    # assuming 10% discordant pairs between the two fused decisions
    mdd = {d: round((1.96 + 0.84) * math.sqrt(0.10 / pos[d]), 3) for d in pos}     # one-sided 0.025 = two-sided 0.05
    # S7 AUC precision (Hanley-McNeil) for AUC 0.90 with 120 vs 120
    a = 0.90; q1, q2 = a / (2 - a), 2 * a * a / (1 + a); se = math.sqrt((a * (1 - a) + 119 * (q1 - a * a) + 119 * (q2 - a * a)) / (120 * 120))
    design = {"version": "v2_test_design-DRAFT-2026-12-05", "cells": rows, "reserved_conditions_applied_to_every_test_image": RESERVED_CONDITIONS,
              "evaluation_conditions_sealed": ["clean", "K_UNK x3", "RESERVED x4"],
              "independence": "unit = root source cluster (source photo / human design / AI poster / prompt; union-find, eval/stats.clusters). One image per cluster per cell (seal.py); prompts unique per cell and OpenFake one image per prompt across cells; within-test and test-vs-traindev pHash<=8 de-duplication. Per-cell n = effective n for CP rates, except S2/S6 on P/M (regions >= 5%: n_eff 80). Conditions never add to n. Cross-cell statistics use the cluster bootstrap. S1 is also reported with design effect 1.5 (sensitivity, descriptive)",
              "multiplicity": "family 1: H1, H2 intersection-union tests of one-sided 0.025 bounds, Bonferroni across the 2 domains (FWER <= 0.05); family 2 per domain d, gated on H_d, fixed sequence H8_d -> H5_d -> H3_d at one-sided 0.025; family 3 descriptive (nominal 95%)",
              "S3_rule": "each unseen cell: exact binomial one-sided test of H0 TPR <= 0.10 at 0.025 (CP95 lower > 0.10); H3_d requires every unseen cell of domain d",
              "S5_rule": "worst-condition TPR over the 8 sealed conditions, positives of the domain pooled, each method at its own dev-frozen threshold; met if bootstrap 95% CI lower bound of AAWF - C* > 0 AND per negative cell the upper bound of the worst-condition FPR difference <= 0.03",
              "no_pooling_rule": "S1/S4/S7 are evaluated separately for every negative cell; a pooled count never satisfies a per-class criterion",
              "S5_min_detectable_TPR_difference_per_domain": mdd, "S5_positive_images_per_domain": pos,
              "S7_AUC_halfwidth_at_0.90_n120v120": round(1.96 * se, 3)}
    os.makedirs(os.path.dirname(CFG), exist_ok=True); json.dump(design, open(CFG, "w"), indent=1); json.dump(design, open(OUT, "w"), indent=1)
    print(f"{'domain':8s} {'cell':28s} {'n':>4s}  role               check")
    for r in rows:
        if r["role"].startswith("negative"):
            chk = f"S1 max FP {r['S1_max_false_positives_for_upper<=0.10']} ({r['S1_point_at_kmax']}); S4 max FP {r['S4_per_condition_max_FP_for_upper<=0.15']}; ok={r['S1_ok']}"
        elif r["role"] == "positive":
            chk = f"S2 n_eff {r['S2_n_effective']} need {r['S2_required_point']} -> CP lower {r['S2_CP_lower_at_required_point']}; ok={r['S2_ok_vs_FPR_upper_0.10']}"
        elif r["role"] == "positive_unseen":
            chk = f"S3 needs >= {r['S3_min_detections_for_CP_lower>0.10']}/{r['n']} ({r['S3_min_rate']}); power@.25/.35/.50 {r['power_S3_if_true_sens_0.25/0.35/0.50']}"
        else:
            chk = "report only"
        print(f"{r['domain']:8s} {r['cell']:28s} {r['n']:4d}  {r['role']:18s} {chk}")
    print("S5 MDD", mdd, "positives", pos, "| S7 AUC half-width", design["S7_AUC_halfwidth_at_0.90_n120v120"])
    pc = power_checks(rows); json.dump(pc, open(os.path.join(ROOT, "indicator_v2", "eval", "power_checks.json"), "w"), indent=1)
    print(json.dumps(pc, indent=1))


if __name__ == "__main__":
    main()
