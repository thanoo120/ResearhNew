"""V3 Day 3 preflight: data reconciliation that must pass BEFORE any family list is written or any model is fitted (incident D3-001,
2026-12-17: a session-side patch replaced Experiment._check_conditions and dynamically excluded images; the training universe became
empty, every family list was written empty and fit_base failed with a dtype error).

Checks (all on index rows and array headers; nothing is fitted):
  folders     every array row count == index rows; run_info n_rows (if staged) == index rows == args n_images x conditions
  totals      rows per origin against the approved Day-3 spec (v3_dev 107,964; V2 codec extension 22,500; V2 reused 56,250)
  identity    image identity: V3 store key; V2 (feature folder, file). Each (image, condition) exactly once over all folders
  labels      every row of one image agrees on sha256, group, cell, ai_involved, domain, generator (V2 rows vs their codec rows)
  complete    every image has all 18 K_TRAIN_V3 conditions (spec training.conditions; no exclusion without an owner decision)
  families    train-role clean photo full-AI DISTINCT images per family; the modern list is non-empty and each of the five planned V3
              generator families has >= 30 distinct images (amendment A1, planned_generators_check)
The report (incomplete images with the conditions they lack and the folders holding their rows) is the input of recover_missing().

Incident D3-002 (2026-12-18): recovery passed V2-reused rows whose SOURCE IMAGE lies under AAWF_indicator_v1/devgen/images/heldout/ (the V1
held-out split, reused as development data by the frozen V2 protocol) to the extractor, and v3guard refused the first one. Since then:
  * source_guard / protected_source_audit classify every reused image by its PATH ONLY (v3guard.reason; no file is opened or stat'ed);
  * recover_missing never passes a refused source to the extractor: it recovers eligible rows only, then stops with OwnerDecisionRequired;
  * an image is excluded only by an owner-APPROVED eligibility amendment (config/v3_eligibility_amendment_E1.json + an APPROVED entry with
    its sha256 in config/approvals_v3.json). Without it nothing is excluded and the preflight keeps failing."""
from __future__ import annotations

import json
import os

import numpy as np

import v3guard

EXPECTED_ROWS = {"v3_dev": 107964, "v2_ext": 22500, "v2": 56250}
LABEL_FIELDS = ("sha256", "group", "cell", "ai_involved", "domain", "generator")
ARRAY_KEYS = ("clip_l14__multicrop__emb", "clip_l14__single__emb", "clip_b32__single__emb", "dino_b__single__emb", "dino_b__single__patchmean",
              "forensic16", "context")


def identity(r, folder_name):
    o = r.get("origin")
    if o == "v3_dev":
        return f"v3|{r['key']}"
    if o == "v2_ext":
        return f"v2|{_v2name(r['v2_folder'])}|{r['file']}"
    return f"v2|{_v2name(folder_name)}|{r.get('file', r['sha256'] + '|' + str(r['group']))}"      # staged V2 folders: v2_<V2 feature folder>


def _v2name(n):
    return n[3:] if n.startswith("v2_") else n


def _origin(r):
    return r.get("origin") or "v2"


def _rows_of_array(path):
    return int(np.load(path, mmap_mode="r").shape[0])


def expected_ids(rows_v3, rows_v2):
    """Image identities that must be present: every V3 store row and every V2 development image row (store manifest / V2 indexes)."""
    return [f"v3|{r['key']}" for r in rows_v3] + [f"v2|{_v2name(r['v2_folder'])}|{r['file']}" for r in rows_v2]


class OwnerDecisionRequired(RuntimeError):
    """Raised when missing rows belong to images whose source the guard refuses and no approved amendment covers them."""


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E1_PATH = os.path.join(ROOT, "config", "v3_eligibility_amendment_E1.json")


def _file_sha(p):
    import hashlib
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def eligibility_amendment(path=None, approvals=None, approval_base=None):
    """The eligibility amendment E1 if, and only if, the owner approved it, either
      * in chat: config/approvals_v3.json holds an APPROVED entry 'eligibility_amendment_E1' naming the file's current sha256, or
      * in the notebook: APPROVAL_BASE/e1_approval.json (written by cell 10 only when the owner sets APPROVE_E1 = True) names that sha256.
    Otherwise None (nothing is excluded). A record naming another version of the file is refused."""
    path = path or E1_PATH
    approvals = approvals or os.path.join(ROOT, "config", "approvals_v3.json")
    if not os.path.exists(path):
        return None
    sha = _file_sha(path)
    e = json.load(open(approvals, encoding="utf-8"))["items"].get("eligibility_amendment_E1")
    how = None
    if e and e.get("status") == "APPROVED":
        if e.get("sha256") != sha:
            raise PermissionError(f"eligibility amendment E1 changed after approval (sha256 {sha[:12]} != {str(e.get('sha256'))[:12]})")
        how = f"approvals_v3.json {e.get('approved_on')}"
    elif approval_base and os.path.exists(os.path.join(approval_base, "e1_approval.json")):
        r = json.load(open(os.path.join(approval_base, "e1_approval.json")))
        if r.get("e1_sha256") != sha or r.get("approved") is not True:
            raise PermissionError(f"e1_approval.json names another E1 version ({str(r.get('e1_sha256'))[:12]} != {sha[:12]}): approve again")
        how = f"owner in notebook {r.get('at')}"
    if not how:
        return None
    A = json.load(open(path, encoding="utf-8")); A["_sha256"] = sha; A["_approved"] = how
    return A


def record_notebook_e1_approval(approval_base, path=None):
    """Cell 10, only when the owner sets APPROVE_E1 = True after reading the amendment and the cell-10b audit."""
    import time
    sha = _file_sha(path or E1_PATH); p = os.path.join(approval_base, "e1_approval.json")
    if not os.path.exists(p):
        json.dump({"approved": True, "e1_sha256": sha, "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                   "by": "project owner (APPROVE_E1 = True in V3_Day3.ipynb cell 10)"}, open(p, "w"), indent=1)
    return eligibility_amendment(path, approval_base=approval_base)


def e1_excluded(r, A):
    """Row-level rule of amendment E1 (metadata only): a V2-reused row whose V1 split is the V1 held-out split."""
    if not A:
        return False
    rule = A["rule"]
    return _origin(r) in rule["origins"] and str(r.get(rule["field"])) in rule["values"]


def source_guard(rows):
    """{identity: guard reason or None} for V2-reused image rows, from the source PATH alone (no file is opened, listed or stat'ed:
    v3guard.reason refuses a protected path component before any filesystem call)."""
    return {f"v2|{_v2name(r['v2_folder'])}|{r['file']}": v3guard.reason(r["_path"]) for r in rows}


def partition_by_guard(rows):
    """(eligible, refused) rows by the guard verdict on the source path (path only). Refused rows are never passed to the extractor."""
    ok, bad = [], []
    for r in rows:
        (bad if v3guard.reason(r["_path"]) else ok).append(r)
    return ok, bad


def run(folders, out=None, conditions=None, expected_rows=EXPECTED_ROWS, min_planned=30, modern_min=10, family_checks=True, expected=None, log=print,
        amendment=None):
    from eval.families import assert_no_unseen
    from eval.families_v3 import row_family
    from global_head.v3_train import kind_of, PLANNED_FIVE, outer_fold, inner_fold
    import v3data
    if conditions is None:
        from processing.conditions_v3 import K_TRAIN_V3 as conditions
    conds = list(conditions); R = v3data.rules()
    rep = {"folders": {}, "problems": []}; P = rep["problems"]
    per_img, labels, seen, origin_rows = {}, {}, {}, {}
    excl_ids, excl_rows, excl_info = set(), {}, {}                # amendment E1 (owner-approved only): excluded images and their rows, by origin
    img_info = {}
    for f in folders:
        v3guard.check(f); name = os.path.basename(os.path.normpath(f))
        rows = [json.loads(l) for l in open(v3guard.check(os.path.join(f, "index.jsonl")), encoding="utf-8")]
        assert_no_unseen(rows, f"preflight {name}")
        fr = {"index_rows": len(rows), "arrays": {}}
        for k in ARRAY_KEYS:
            p = os.path.join(f, k + ".npy")
            if os.path.exists(p):
                n = _rows_of_array(p); fr["arrays"][k] = n
                if n != len(rows):
                    P.append(f"{name}: {k}.npy has {n} rows, index has {len(rows)} (misaligned)")
            else:
                P.append(f"{name}: {k}.npy missing")
        ri = os.path.join(f, "run_info.json")
        if os.path.exists(ri):
            info = json.load(open(ri)); fr["run_info_rows"] = info.get("n_rows"); fr["run_info_images"] = info.get("n_images")
            nc = len(info.get("conditions") or [])
            if info.get("n_rows") is not None and info["n_rows"] != len(rows):
                P.append(f"{name}: run_info n_rows {info['n_rows']} != index rows {len(rows)} (staged copy differs from the extraction)")
            if nc and info.get("n_images") is not None and info["n_images"] * nc != len(rows):
                P.append(f"{name}: n_images {info['n_images']} x {nc} conditions != index rows {len(rows)}")
        else:
            fr["run_info_rows"] = None
        conds_here = {}
        for r in rows:
            o = _origin(r); i = identity(r, name)
            if e1_excluded(r, amendment):
                excl_ids.add(i); excl_rows[o] = excl_rows.get(o, 0) + 1; excl_info[i] = (r["sha256"], str(r["group"])); continue
            if str(r.get("v1_split")) == "heldout":
                rep.setdefault("_heldout_rows_remaining", 0); rep["_heldout_rows_remaining"] += 1
            origin_rows[o] = origin_rows.get(o, 0) + 1
            c = r["condition"]; conds_here[c] = conds_here.get(c, 0) + 1
            per_img.setdefault(i, {}).setdefault(c, []).append(name)
            lab = tuple(str(r.get(k)) for k in LABEL_FIELDS)
            labels.setdefault(i, set()).add(lab)
            if i not in img_info:
                img_info[i] = {"origin": o, "group": str(r["group"]), "cell": r.get("cell"), "role": v3data.role_of(str(r["group"]), R),
                               "kind": kind_of(r)[0], "domain": r.get("domain", "photo"), "sha256": r["sha256"], "ai": int(r.get("ai_involved", 0)),
                               "family": row_family(r)[0], "row": {k: r.get(k) for k in ("key", "file", "v2_folder", "generator")}}
        fr["conditions"] = conds_here; fr["origins"] = sorted({_origin(r) for r in rows}); rep["folders"][name] = fr
    rep["rows_by_origin"] = origin_rows; rep["images"] = len(per_img); rep["distinct_sha256"] = len({v["sha256"] for v in img_info.values()})
    rep["total_rows"] = sum(origin_rows.values())
    # V1 held-out material remaining (rows, or images / source groups sharing content or group with an excluded image)
    hr = rep.pop("_heldout_rows_remaining", 0); rep["heldout_split_rows_remaining"] = hr
    if hr:
        P.append(f"{hr} remaining rows carry v1_split 'heldout' (V1 held-out split material not excluded)")
    if excl_info:
        xs = {a for a, _ in excl_info.values()}; xg = {b for _, b in excl_info.values()}
        same_sha = sorted(i for i, v in img_info.items() if v["sha256"] in xs); same_grp = sorted(i for i, v in img_info.items() if v["group"] in xg)
        rep["excluded_related_remaining"] = {"excluded_source_groups": len(xg), "remaining_images_same_sha256": len(same_sha),
                                             "remaining_images_same_group": len(same_grp)}
        if same_sha or same_grp:
            P.append(f"remaining images related to excluded V1 held-out images: {len(same_sha)} share a sha256, {len(same_grp)} share a source group")
    # duplicated sha256 among remaining images (the trainer's image identity is the sha256; folds come from the group)
    by_sha = {}
    for i, v in img_info.items():
        by_sha.setdefault(v["sha256"], []).append(i)
    dups = []
    for h, ids in sorted(by_sha.items()):
        if len(ids) < 2:
            continue
        vs = [img_info[i] for i in ids]; grp = {v["group"] for v in vs}
        d = {"identities": len(ids), "origins": sorted(v["origin"] for v in vs), "cells": sorted(str(v["cell"]) for v in vs),
             "same_group": len(grp) == 1, "roles": sorted({v["role"] for v in vs}), "outer_folds": sorted({outer_fold(g) for g in grp}),
             "inner_folds": sorted({inner_fold(g) for g in grp}), "labels_agree": len({(v["ai"], v["kind"], v["domain"]) for v in vs}) == 1}
        d["conflict"] = [k for k, bad in (("labels", not d["labels_agree"]), ("role", len(d["roles"]) > 1),
                                          ("outer_fold", len(d["outer_folds"]) > 1), ("inner_fold", len(d["inner_folds"]) > 1)) if bad]
        d["training_weight"] = "counted once (trainer de-duplicates identical content; rows stay in the table)" if not d["conflict"] else "STOP"
        dups.append(d)
        if d["conflict"]:
            P.append(f"duplicated sha256 across {d['identities']} images ({d['origins']}, {d['cells']}) conflicts on {d['conflict']}: "
                     "label conflict or split leakage; owner decision needed")
    rep["duplicate_sha256"] = dups
    # totals (supplementary recovery folders count toward their origin)
    if amendment:                                  # E1 approved: the approved post-exclusion totals replace the spec totals
        rep["amendment_E1"] = {"sha256": amendment.get("_sha256"), "excluded_images": len(excl_ids), "excluded_rows_present": excl_rows}
        if expected_rows is not None and dict(expected_rows) != amendment["spec_rows"]:
            P.append(f"E1 was approved against spec rows {amendment['spec_rows']}, preflight was given {dict(expected_rows)}")
        if len(excl_ids) != amendment["expected_excluded_images"]:
            P.append(f"E1 rule matches {len(excl_ids)} images, the approved amendment names {amendment['expected_excluded_images']}: stop")
        if excl_rows != amendment["excluded_rows_present"]:
            P.append(f"E1 excluded rows present {excl_rows} != approved {amendment['excluded_rows_present']}")
        expected_rows = amendment["expected_rows_after"] if expected_rows is not None else None
    for o, n in (expected_rows or {}).items():
        if origin_rows.get(o, 0) != n:
            P.append(f"origin {o}: {origin_rows.get(o, 0)} rows, approved spec expects {n}")
    # duplicates, labels, completeness
    dup = {i: {c: v for c, v in cs.items() if len(v) > 1} for i, cs in per_img.items()}
    dup = {i: v for i, v in dup.items() if v}
    if dup:
        P.append(f"{len(dup)} images have duplicate (image, condition) rows, e.g. {list(dup.items())[:2]}")
    badlab = {i: sorted(v) for i, v in labels.items() if len(v) > 1}
    if badlab:
        P.append(f"{len(badlab)} images have rows that disagree on {LABEL_FIELDS}, e.g. {list(badlab.items())[:1]}")
    inc = []
    for i, cs in per_img.items():
        miss = [c for c in conds if c not in cs]
        if miss:
            inf = img_info[i]
            inc.append({"image": i, "missing": miss, "present": sorted(cs), "folders": sorted({x for v in cs.values() for x in v}),
                        **{k: inf[k] for k in ("origin", "group", "cell", "role", "kind", "domain", "family")}, "row": inf["row"]})
    if expected is not None:                    # images with no row in any folder (all conditions missing)
        exp = set(expected) - excl_ids; absent = sorted(exp - set(per_img)); extra = sorted(set(per_img) - exp)
        rep["absent_images"] = len(absent); rep["unexpected_images"] = extra[:20]
        for i in absent:
            inc.append({"image": i, "missing": conds, "present": [], "folders": [], "origin": "v3_dev" if i.startswith("v3|") else "v2",
                        "group": None, "cell": None, "role": None, "kind": None, "domain": None, "family": None, "row": None})
        if extra:
            P.append(f"{len(extra)} images in the feature folders are not in the store manifest / V2 indexes, e.g. {extra[:3]}")
    rep["incomplete_images"] = inc
    rep["incomplete_summary"] = {"images": len(inc), "missing_rows": sum(len(x["missing"]) for x in inc),
                                 "by_origin_role_kind": _count((x["origin"], x["role"], x["kind"]) for x in inc),
                                 "by_missing_set": _count(tuple(x["missing"]) for x in inc)}
    if inc:
        P.append(f"{len(inc)} images lack K_TRAIN_V3 conditions ({rep['incomplete_summary']['missing_rows']} rows); "
                 f"by origin/role/kind {rep['incomplete_summary']['by_origin_role_kind']}: recover them (recover_missing), never exclude silently")
    # family table from counts (same definition as v3_train.Experiment.families, before any fit)
    fam = {}
    for i, inf in img_info.items():
        if inf["role"] == "train" and inf["kind"] == "full" and inf["domain"] == "photo" and "clean" in per_img[i]:
            fam.setdefault(inf["family"], set()).add(inf["sha256"])
    tab = {f: len(v) for f, v in sorted(fam.items())}
    rep["family_distinct_images_train_role"] = tab
    rep["planned_five"] = {f: tab.get(f, 0) for f in PLANNED_FIVE}
    if family_checks and (not tab or max(tab.values()) < modern_min):
        P.append("no generator family with >= 10 train-role images: family metadata or role/kind mapping is broken")
    low = {f: n for f, n in rep["planned_five"].items() if n < min_planned}
    if family_checks and low:
        P.append(f"planned generator families below {min_planned} distinct train-role images: {low} (expected about sdxl 348, flux 170, "
                 f"pixart 189, playground 182, sd3 177 from the Day-2 counts)")
    rep["pass"] = not P
    if out:
        os.makedirs(out, exist_ok=True); json.dump(rep, open(os.path.join(out, "preflight.json"), "w"), indent=1, default=str)
    log(f"[preflight] {'PASS' if rep['pass'] else 'FAIL'}: rows by origin {origin_rows}; images {len(per_img)}; incomplete {len(inc)}; "
        f"planned five {rep['planned_five']}" + ("" if rep["pass"] else "\n  - " + "\n  - ".join(P)))
    return rep


def _count(it):
    d = {}
    for k in it:
        k = "|".join(map(str, k)) if isinstance(k, tuple) else str(k); d[k] = d.get(k, 0) + 1
    return dict(sorted(d.items()))


def _rows_sha(rows):
    import hashlib
    return hashlib.sha256("\n".join(f"{r['sha256']}|{r.get('key', r.get('file'))}" for r in rows).encode()).hexdigest()


def protected_source_audit(rows_v2, rep, folders, rows_v3=(), out=None, log=print):
    """Read-only, counts only (incident D3-002). Classifies every V2-reused image by the guard verdict on its SOURCE PATH (no image is
    opened), and reports: protected vs eligible images per V2 folder / V1 split / cell / role; how many reused feature rows of protected
    images the staged training table holds (and of them, train-role rows under K_TRAIN_V3); protected vs eligible among the incomplete
    images; whether each staged codec-extension folder was built from all rows or from the eligible rows only (args.json rows_sha256);
    and the 3,750 image rows vs 3,749 distinct sha256 reconciliation. No file name is written."""
    import collections
    import v3data
    from processing.conditions_v3 import K_TRAIN_V3
    R = v3data.rules(); G = source_guard(rows_v2)
    prot = {i for i, why in G.items() if why}
    by = collections.Counter(); why_c = collections.Counter()
    for r in rows_v2:
        i = f"v2|{_v2name(r['v2_folder'])}|{r['file']}"; p = i in prot
        by[(_v2name(r["v2_folder"]), "protected" if p else "eligible", str(r.get("v1_split")), str(r.get("cell")), v3data.role_of(str(r["group"]), R))] += 1
        if p:
            why_c[G[i]] += 1
    split_rule = {i for i in (f"v2|{_v2name(r['v2_folder'])}|{r['file']}" for r in rows_v2 if str(r.get("v1_split")) == "heldout")}
    a = {"note": "counts only; source paths classified by v3guard.reason without opening any file",
         "v2_images": len(rows_v2), "protected_images": len(prot), "eligible_images": len(rows_v2) - len(prot),
         "protected_reasons": dict(why_c), "protected_equals_v1_split_heldout": prot == split_rule,
         "by_folder_status_split_cell_role": {"|".join(k): n for k, n in sorted(by.items())}}
    # reused rows of protected images in the staged training table
    rows_in = collections.Counter(); train_rows = 0; kt = set(K_TRAIN_V3)
    for f in folders:
        name = os.path.basename(os.path.normpath(f))
        for l in open(v3guard.check(os.path.join(f, "index.jsonl")), encoding="utf-8"):
            r = json.loads(l); i = identity(r, name)
            if i in prot:
                rows_in[name] += 1
                train_rows += int(v3data.role_of(str(r["group"]), R) == "train" and r["condition"] in kt)
    a["protected_rows_in_staged_folders"] = dict(rows_in); a["protected_train_role_rows_under_K_TRAIN_V3"] = train_rows
    inc = rep.get("incomplete_images", [])
    a["incomplete"] = {"images": len(inc), "protected": sum(x["image"] in prot for x in inc),
                       "eligible": sum(x["image"] not in prot for x in inc),
                       "eligible_by_origin": dict(collections.Counter(x["origin"] for x in inc if x["image"] not in prot)),
                       "missing_sets": _count(("protected" if x["image"] in prot else "eligible", tuple(x["missing"])) for x in inc)}
    # how each staged codec-extension folder was built
    ext = {}
    for f in folders:
        name = os.path.basename(os.path.normpath(f)); ap = os.path.join(f, "args.json")
        if not name.startswith("v2ext_") or not os.path.exists(ap):
            continue
        args = json.load(open(ap)); src = [r for r in rows_v2 if _v2name(r["v2_folder"]) == name[len("v2ext_"):]]
        elig = [r for r in src if f"v2|{_v2name(r['v2_folder'])}|{r['file']}" not in prot]
        ext[name] = {"n_images_args": args.get("n_images"), "v2_images": len(src), "eligible_images": len(elig),
                     "rows_sha256_matches": "all_rows" if args.get("rows_sha256") == _rows_sha(src) else
                     ("eligible_rows_only" if args.get("rows_sha256") == _rows_sha(elig) else "neither"),
                     "recovery_for": args.get("recovery_for")}
    a["codec_extension_folders"] = ext
    # 3,750 image rows vs 3,749 distinct sha256 (and overlap with the V3 store)
    shas = collections.defaultdict(list)
    for r in rows_v2:
        shas[r["sha256"]].append(r)
    dups = {h: v for h, v in shas.items() if len(v) > 1}
    a["sha256_reconciliation"] = {
        "v2_image_rows": len(rows_v2), "distinct_sha256": len(shas), "duplicated_sha256": len(dups),
        "duplicate_pairs": [{"folders": sorted(_v2name(r["v2_folder"]) for r in v), "cells": sorted(str(r.get("cell")) for r in v),
                             "same_group": len({str(r["group"]) for r in v}) == 1,
                             "roles": sorted(v3data.role_of(str(r["group"]), R) for r in v),
                             "labels_agree": len({(r.get("ai_involved"), r.get("domain")) for r in v}) == 1,
                             "protected": sorted(f"v2|{_v2name(r['v2_folder'])}|{r['file']}" in prot for r in v)} for v in dups.values()],
        "overlap_with_v3_store_sha256": len(set(shas) & {r["sha256"] for r in rows_v3})}
    a["expected_rows_if_protected_excluded"] = {"v3_dev": len(rows_v3) * len(K_TRAIN_V3) if rows_v3 else None,
                                                "v2": (len(rows_v2) - len(prot)) * 15, "v2_ext": (len(rows_v2) - len(prot)) * 6}
    if out:
        os.makedirs(out, exist_ok=True); json.dump(a, open(os.path.join(out, "protected_source_audit.json"), "w"), indent=1)
    log(f"[audit] V2 images {a['v2_images']}: protected {a['protected_images']} {a['protected_reasons']}, eligible {a['eligible_images']}; "
        f"protected == V1 held-out split: {a['protected_equals_v1_split_heldout']}; incomplete {a['incomplete']}; "
        f"protected rows in staged folders {a['protected_rows_in_staged_folders']}; codec folders {ext}; sha256 {a['sha256_reconciliation']}")
    return a


def recovery_plan(rep, rows_v3, rows_v2):
    """Map each incomplete image to its extraction row (V3 store row: native path; V2 row: stored path) and group by the missing
    condition set. Returns [(mode, conditions, rows)], and the images that cannot be mapped (unrecoverable here)."""
    by_id = {f"v3|{r['key']}": ("native", r) for r in rows_v3}
    by_id.update({f"v2|{_v2name(r['v2_folder'])}|{r['file']}": ("stored", r) for r in rows_v2})
    groups, unmapped = {}, []
    for x in rep["incomplete_images"]:
        hit = by_id.get(x["image"])
        if hit is None:
            unmapped.append(x["image"]); continue
        mode, r = hit; groups.setdefault((mode, tuple(x["missing"])), []).append(r)
    plan = [(m, list(c), sorted(rs, key=lambda r: r.get("key") or r.get("file"))) for (m, c), rs in sorted(groups.items())]
    return plan, unmapped


def recover_missing(rep, rows_v3, rows_v2, features_dir, spec, log=print, amendment=None, **kw):
    """Extract ONLY the missing (image, condition) rows of ELIGIBLE images into supplementary folders features_dir/supp_<mode>_<hash>
    with the approved extraction code (features/run_extract_v3.run: same conditions, same path per origin, integrity checks). Folder
    names are a hash of the rows and conditions, so a rerun resumes. Returns the folder paths (to stage with the other feature folders).
    Rows whose source the guard refuses are NEVER passed to the extractor (incident D3-002). Images excluded by an owner-approved
    amendment are skipped. Any other refused image stops the run with OwnerDecisionRequired AFTER the eligible rows are recovered."""
    import hashlib
    from features import run_extract_v3 as RX
    plan, unmapped = recovery_plan(rep, rows_v3, rows_v2)
    if unmapped:
        raise RuntimeError(f"{len(unmapped)} incomplete images have no extraction row (source not in the store / V2 index), e.g. {unmapped[:3]}: "
                           "not recoverable by re-extraction; owner decision needed (no silent exclusion)")
    out, refused, excluded = [], [], 0
    for mode, conds, rows in plan:
        keep = []
        for r in rows:
            if e1_excluded(r, amendment):
                excluded += 1
            elif v3guard.reason(r["_path"]):
                refused.append((mode, tuple(conds), r))
            else:
                keep.append(r)
        if not keep:
            continue
        h = hashlib.sha256(json.dumps([mode, conds, [r.get("key") or r.get("file") for r in keep]]).encode()).hexdigest()[:12]
        d = os.path.join(features_dir, f"supp_{mode}_{h}")
        log(f"[recover] {len(keep)} eligible images x {conds} ({mode}) -> {d}")
        RX.run(keep, d, conds, mode, spec, log=log, args_extra={"recovery_for": "incident D3-001"}, **kw); out.append(d)
    if excluded:
        log(f"[recover] {excluded} incomplete images excluded by approved amendment E1 (not extracted)")
    if refused:
        import collections
        summ = collections.Counter((m, "|".join(c), str(r.get("v1_split")), str(r.get("cell")), v3guard.reason(r["_path"])) for m, c, r in refused)
        raise OwnerDecisionRequired(
            f"{len(refused)} incomplete images have a source the V3 guard refuses (never read; nothing extracted for them); "
            f"{len(out)} eligible recovery folder(s) written. By (path, missing conditions, V1 split, cell, guard reason): "
            f"{ {' / '.join(k): n for k, n in sorted(summ.items())} }. They are neither excluded nor recovered: owner decision required "
            "(see config/v3_eligibility_amendment_E1.json, PROPOSED).")
    return out
