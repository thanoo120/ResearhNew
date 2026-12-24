# Day 4 on this laptop: step by step

Everything large stays on D: (`indicator_v3\local_day4`, never committed). Every step can be rerun; the work already done is kept.

## 0. Variables (PowerShell)
```powershell
$R="D:\Research\AAWF-AI-Detection"; $PY="$R\.venv\Scripts\python.exe"; $D="$R\indicator_v3\laptop\day4_local"
```

## 1. Colab: census + transfer zip (CPU runtime, no GPU, Drive is only read)
Use the standalone notebook `indicator_v3\colab\V3_Day4_Census.ipynb` (sha256 `f2702fff...`).
* It contains the census script, so no separate upload of `colab_day4_census.py` is needed.
* It needs `indicator_v3_package_d3cpu_r2.zip` (sha256 `9cb2963f...`) in `MyDrive/AAWF_indicator_v3/`. That file is already there from Day 3; if not, upload it from `indicator_v3\colab\dist\`.

Steps:
1. Open the notebook in Colab (File > Upload notebook).
2. Choose Runtime > Change runtime type > **CPU**.
3. Choose Runtime > **Run all**.

What the cells do:
1. Refuse a GPU runtime.
2. Mount Drive and check that the inputs exist.
3. Verify the package (archive and every file) and extract it to `/content/v3`.
4. Set the import path, import `v3guard` and `v3data` from the verified package, and check that the guard refuses pilot, held-out and sealed paths.
5. Write the embedded census script (sha-checked).
6. Run the census (sizes and centre-square counts).
7. Build the zip (sha256 of every file against the Day-3 indexes, then a check of the finished zip).

Download `MyDrive/AAWF_indicator_v3/local_transfer/aawf_day4_images.zip` to `D:\AAWF_transfer\`.

## 2. Laptop: import, census, benchmark (no model is fitted, no feature is stored)
```powershell
& $PY "$D\run_day4_local.py" import --zip D:\AAWF_transfer\aawf_day4_images.zip
& $PY "$D\run_day4_local.py" bench
```
* **`import`** verifies every file and prints:
  * the exact image sizes;
  * the transfer and storage GB;
  * the centre-square counts.
* **`bench`** times the 4 candidates and the comparator on 10 real images. It prints:
  * seconds per image;
  * the Day-4 hours (extraction + fitting);
  * the Day-5 hours.

Close Chrome before `bench`. **Send me both outputs.**

## 3. After the owner approves `config/v3_day4_spec.json` (sha recorded by Claude)
```powershell
Start-Process -FilePath $PY -ArgumentList "$D\run_day4_local.py","all" -WorkingDirectory $D
& $PY "$D\run_day4_local.py" status --watch 120
```
* `all` = extract → G5 for each feature set → deployed-V2 descriptive → select → final model → heatmaps → report → zip.
* After any stop (closing VS Code, a restart, the RAM guard), run the same `Start-Process` line again. It continues where it stopped.
* **Results:** `local_day4\results\DAY4_RESULTS.md`, `results\heatmaps\` and `results\day4_results.zip`.

## What the guards do
* **Approval:** extraction and fitting refuse to start until `config/approvals_v3.json` holds `day4_spec` APPROVED with the current file sha256.
* **Checksums:** sha256 is checked at import and again before each image is processed.
* **RAM:** the run pauses below 1 GB available and stops cleanly below 0.6 GB. Saved images are kept.
* **Protected data:** V1 held-out rows never enter (E1), and v3guard refuses protected paths. The pilot is never read.
