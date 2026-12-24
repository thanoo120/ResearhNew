# V3 Day 2: execution instructions (pilot build and seal, then development data)

**Status (2026-12-14):**
* Pilot design draft 2: approved.
* Dataset strategy: approved; rules frozen in `config/v3_dataset_rules.json`.
* Development criteria draft 4: **approved and frozen 2026-12-14**.
* Approved to run now: notebook 1 (build and seal the pilot) and notebook 2 up to cell 10 (timed smoke). Cell 11 (full generation) waits for your review of the smoke projection.

The notebooks check `config/approvals_v3.json` (packaged, hash-pinned) and refuse to run if an approved file changed.

## A. Laptop and accounts (owner, about 20 minutes)

| # | Where | Action | Check |
|---|---|---|---|
| A1 | huggingface.co (signed in) | Open `black-forest-labs/FLUX.1-schnell`, accept the licence. Optional: also `stabilityai/stable-diffusion-3.5-medium` (without it, 4 generators × 375). | Page says you have access |
| A2 | Colab → Secrets (key icon) | `HF_TOKEN` = a **read** token of that account (huggingface.co → Settings → Access Tokens); enable notebook access | – |
| A3 | Google Drive | Folder `MyDrive/AAWF_indicator_v3/config/` holds `v2_sealed_exclusions.json` (upload it from `indicator_v3\config\` if missing; do not open or edit it) | File present |
| A4 | Google Drive | Upload **`indicator_v3\colab\dist\indicator_v3_package.zip`** to `MyDrive/AAWF_indicator_v3/` (replace the Day-1 zip; the Day-1 copy stays on the laptop in `colab\dist\frozen_day1_091e9334\`) | sha256 printed by notebook cell 4 = the value Claude gives you |
| A5 | Google Drive | Upload `indicator_v3\colab\V3_Day2_Pilot.ipynb` and `indicator_v3\colab\V3_Day2_DevData.ipynb` (open with Google Colaboratory) | – |
| A6 | Drive / Colab | ≥ 15 GB free on Drive; enough compute units for about 8 L4 hours over Day 2 and the morning of Day 3 | Drive storage page; Colab → Resources |

## B. Notebook 1: `V3_Day2_Pilot.ipynb` (run FIRST; about 1.5–2.5 h wall time, 0.5–1 GPU-h)
Runtime → Change runtime type → **L4 GPU** → fresh runtime → **Run all**.

After a disconnect: Run all again. Finished items are skipped.

| Cell | Does | Expected | Stop if |
|---|---|---|---|
| 1–3 | Drive, pinned libraries (diffusers 0.43.0, sentencepiece 0.2.1), HF token | versions; "HF token loaded" | any assert |
| 4 | Package verified and extracted | "package sha256 …" = the value from Claude; "extracted (verified) 43 files" | wrong sha |
| 5 | Synthetic self-test (about 4 min) | `6/6 passed` | anything else |
| 6 | Approvals and exclusion gate (V1 + V2 sealed identifier list + V2 training images, first run a few minutes) | "approvals: {'pilot_design': 'APPROVED …', 'dataset_rules': 'APPROVED …'}" and a `[gate]` line with counts only | missing file / approval |
| 7 | Licence, revision and access check | one `[access]` line per model, all "revision ok, access ok" | "no access to required models" → do A1/A2 again |
| 8 | OpenFake test metadata audit | z-image-turbo and gpt-image-1.5: unique prompts ≥ 30 each | **SHORTFALL** → send it; the replacement needs your approval |
| 9 | Open Images test sources (downloads) | `{'PP': 60, 'PA': 120, 'PF_prompt_sources': 66}` | SHORTFALL |
| 10 | Captions (3.5 GB stream, about 5 min) and PA originals | `{'PF_assigned': 60, 'PA': 120}` | – |
| 11 | CGL test designs | `{'GH': 30, 'GM_sources': 30}` | SHORTFALL |
| 12 | GPU: SDXL, FLUX.1-schnell, SDXL-inpaint, Kandinsky | `{'PF_seen': 60, 'PP': 60, 'GM': 30}` | an out-of-memory error (FLUX) → send it |
| 13 | PF_unseen download, verification, **seal** | "PILOT SEALED: 360 images, manifest sha256 …" and the counts | "pilot NOT sealed: …" → send it |
| 14 | Results zip (counts only) | `day2_pilot_results.zip` written | – |

**Send back** `MyDrive/AAWF_indicator_v3/day2_pilot_results.zip`, or extract it to `indicator_v3\results\day2\pilot\`.

It holds counts, timings, access and audit reports only: no image and no identifier.

From now on nobody opens `MyDrive/AAWF_indicator_v3/v3_pilot_sealed/`:
* the guard refuses it;
* the pilot notebook will not run again (it reports "already sealed");
* only the Day-7 scorer opens it, once, after the V3 freeze.

## C. Notebook 2: `V3_Day2_DevData.ipynb` (after the seal; same runtime type)

| Cell | Does | GPU | Expected | Stop if |
|---|---|---|---|---|
| 1–4 | As notebook 1 | – | same package sha | – |
| 5 | Approvals, gate incl. the **sealed pilot's identifier list** | – | `[gate]` line incl. `v3_pilot` counts | "pilot is not sealed" |
| 6 | Access check; **fixes the generator plan once** | – | `[generator plan] [...] x 300` (or 4 × 375) | missing required model |
| 7 | Open Images VALIDATION sources (about 2,200 downloads + mask archives, 30–60 min) | – | `{'partial': 600, 'pair_candidates': 1575}` | SHORTFALL |
| 8 | Captions (1.1 GB stream), assignment, authentic originals | – | `{'assignments': 1500, 'A': 2100, 'A_reenc': 600}` | SHORTFALL |
| 9 | OpenFake validation pairs | – | `reals 600, fakes 600`, models and sources listed | a shortfall is reported (not padded): send it |
| **10** | **Timed smoke**: 8 images per generator and editor; projection. First set `CU_PER_HOUR` to the rate Colab shows for this runtime | ≈0.3–0.5 h | per-model seconds/image, `generation_gpu_hours_remaining`, `storage_gb_projected_total`, `compute_units_projected` | **always stop here and send the printed block** |
| 11 | **Full generation:** does nothing until **you** change `CONFIRM_FULL_RUN = False` to `True` after the smoke review. Resumable per image; records the confirmation with the smoke-report hash | ≈4–7 h | `{'F': 1500, 'P': 600}` | errors |
| 12 | **G1 and G2** (frozen draft-4 rules; the G2 positive control is a diagnostic of the probe only) | – | "G1 PASS", "G2 PASS" with each max(AUC,1-AUC) ≤ 0.60 and control ≥ 0.95 | **FAIL stops the pipeline**: send `gates/G1.json` / `G2.json` |
| 13 | Summary and results zip (no images) | – | `DAY2_SUMMARY.md` printed; `day2_dev_results.zip` | – |

**Send back** `day2_dev_results.zip` (extract to `indicator_v3\results\day2\dev\`).

## D. Stop conditions (send the output and wait; nothing is relaxed to keep the schedule)
* An approval or package hash mismatch (cells 4–6).
* Missing model access (pilot cell 7, development cell 6).
* Any SHORTFALL: OpenFake audit, sources, CGL, pilot verification.
* "pilot NOT sealed".
* The smoke projection: always reviewed by you. Above 1.5 × the plan (6.75 GPU-h) I will propose cutting or reordering work, not silently continuing.
* G1 or G2 FAIL.

## E. What Day 2 does not do
* No feature extraction and no model training: those start on Day 3, after G1/G2 pass.
* Nothing in `MyDrive/AAWF_indicator_v2/` is written. V2 training images are read once to register their hashes.
* The V2 sealed data are never read; only your identifier-only export.
* The pilot is not opened after cell 13.

## F. Not yet verified on real data (first seen in cells 6–12)
The synthetic tests cover the whole logic with stand-ins. These run for the first time on Colab:
* model loading for the five generators and three editors, especially FLUX.1-schnell in float8 storage;
* Open Images, Localized Narratives, OpenFake and CGL downloads;
* the Hugging Face access check.

Each of them has a stop point before any large run.
