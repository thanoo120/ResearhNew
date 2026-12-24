# Day 5 on this laptop (CPU only): step by step

**Approved spec:** `config/v3_day5_spec.json` 1.1, sha256 `8327eaa5…`.

**Storage:** everything stays on D: in `indicator_v3\local_day5`, which is never committed.

## 0. Variables (PowerShell)
```powershell
$R="D:\Research\AAWF-AI-Detection"; $PY="$R\.venv\Scripts\python.exe"; $D="$R\indicator_v3\laptop\day5_local"; $L="$R\indicator_v3\local_day5"
```

## 1. Colab: transfer of the calibration and dev_eval photo images (CPU runtime)
1. Upload `indicator_v3\colab\V3_Day5_Transfer.ipynb` (sha256 `1d44e288…`) with File > Upload notebook.
2. Select Runtime > Change runtime type > **CPU**.
3. Select **Run all**.
4. Cell 6 prints the number of images and the GB.
5. Download `MyDrive/AAWF_indicator_v3/local_transfer/aawf_day5_images.zip` to `D:\AAWF_transfer\`.

D: has about 14 GB free. Import refuses to start unless the transfer size plus 2 GB is free. Once import reports success, you may delete the downloaded zip.

## 2. Laptop: import, then prepare (full parity check and benchmark; the global refit from earlier is reused)
```powershell
& $PY "$D\run_day5_local.py" import --zip D:\AAWF_transfer\aawf_day5_images.zip
& $PY "$D\run_day5_local.py" prepare
```
**Send me the `[parity]` and `[bench]` lines.** Stage B refuses to start unless the parity check passed.

## 3. Start the complete run (stage A, fusion, stage B, G6, report, zip)
```powershell
Start-Process -FilePath $PY -ArgumentList "-X","utf8","-u","$D\run_day5_local.py","run" -WorkingDirectory $D -WindowStyle Minimized `
  -RedirectStandardOutput "$L\logs\run_console.out" -RedirectStandardError "$L\logs\run_console.err"
```
* The run starts as its own Windows process, so closing VS Code or Claude does not stop it.
* Plug in the charger and keep the lid open. The script keeps the laptop awake.

## 4. Monitor
```powershell
& $PY "$D\run_day5_local.py" status --watch 300                                   # verified units per stage, every 5 min
Get-Content "$L\logs\run_$(Get-Date -Format yyyyMMdd).log" -Tail 15 -Wait            # live log, incl. remaining time and finish
Get-Content "$L\logs\run_console.err" -Tail 20                                       # errors, if any
```

## 5. Stop (safe at any moment)
```powershell
$pid5 = (Get-Content "$L\logs\score.lock" | ConvertFrom-Json).pid; Stop-Process -Id $pid5
```
* Every unit is written atomically and verified after writing.
* A unit interrupted mid-write is redone. Every finished unit is kept.

## 6. Resume
Run the step-3 `Start-Process` command again.
* Verified units are skipped, at the level of one image and one condition.
* Completed fusion and G6 steps are recomputed from the saved scores, which takes minutes.
* A second copy refuses to start while one is running.

## Results
* `local_day5\results\DAY5_RESULTS.md`
* `local_day5\eval\G6.json`, `fusion.json`
* `local_day5\results\day5_results.zip`

## Guards
* **Approval:** fits and dev_eval measurements require `day5_spec` APPROVED with the current sha256.
* **Separation:** fusion, thresholds, isotonic calibration and the partial/full rule are fitted on calibration rows only.
* **Model check:** dev_eval rows are scored once, by the saved fusion model, after its scale and reachability checks pass.
* **Inputs:** the Day-4 local model is sha-checked, and every image's sha256 is checked when it is read.
* **Low RAM:** below 1 GB available the run pauses; below 0.6 GB it stops safely.
* **Data access:** the sealed pilot is never read.
