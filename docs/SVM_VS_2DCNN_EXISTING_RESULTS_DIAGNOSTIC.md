# SignSpeak — Existing Result Files Diagnostic (`svm_vs_2dcnn`)

**Date:** 2026-12-28  
**Project Folder:** `F:\SignSpeakApp`  
**Mode:** Strictly read-only diagnostic (no files deleted, renamed, modified, or overwritten; no `--overwrite`; no preprocessing, training, or evaluation executed).

---

## 1. Error Investigated
```text
[ERROR] Pre-training validation failed: Existing result file(s) found (folds.json, experiment_config.json). Pass --overwrite explicitly to replace them.
```

---

## 2. Exact Locations & Timestamps of Existing Files
Found inside `F:\SignSpeakApp\evaluation_results\svm_vs_2dcnn\`:

| File | Size | Created (Local) | Last Modified (Local) | Timestamp Inside JSON (UTC) |
| :--- | ---: | :--- | :--- | :--- |
| `folds.json` | `174,668` bytes | `28-12-2026 20:02:40` | `28-12-2026 20:02:40` | `2026-12-28T14:32:40.459413+00:00` |
| `experiment_config.json` | `1,573` bytes | `28-12-2026 20:02:40` | `28-12-2026 20:02:40` | `2026-12-28T14:32:40.475155+00:00` |

---

## 3. Where These Files Came From
- They came from an **earlier interrupted `--run-training` invocation** at **`20:02:40` local time** (written 16 ms apart).
- They did **NOT** come from safe mode (safe mode without `--run-training` never writes any files).
- In `backend/run_svm_vs_2dcnn_evaluation.py`, `run_evaluation()` writes `folds.json` and `experiment_config.json` immediately after validation and **right before** loading images, extracting HOG features, and looping over folds.

---

## 4. Check for Model Weights, Partial Results, CSVs, and Metrics
Searched `F:\SignSpeakApp\evaluation_results\`, `F:\SignSpeakApp\models\`, `F:\SignSpeakApp\data\processed\`, and the project tree (excluding `node_modules`, `.venv`, `.git`):

- `comparison_results.json`: **Not present**
- `comparison_results.csv`: **Not present**
- `F:\SignSpeakApp\models\`: **`0` files** (no `.joblib`, no `.keras`, no model metadata)
- `F:\SignSpeakApp\data\processed\`: **`0` files**
- Partial fold result files: **None**

### Did Any SVM or 2D-CNN Training Actually Start?
- **No saved training artifacts, weights, partial fold results, or metrics exist on disk.**
- Because `save_fold_models` was `false` in `experiment_config.json` and `comparison_results.json`/`.csv` are written only **after** all folds finish, disk state alone cannot prove whether the interrupted process exited while reading images/HOG or early inside fold 0 in RAM — however, **zero training outputs were saved or completed**.

---

## 5. Validity & Reusability of Existing Files (Verified Read-Only)
Both files parse cleanly as valid JSON and match the current verified project configuration:

### `folds.json`
- `dataset_name`: `ISLAN_static`
- `strategy`: `leave_one_signer_out`
- `num_classes`: `60` (`class_to_idx` has `60` entries: `1`–`10`, `A_double`–`Z_double` excl. `J`, `A_single`–`Y_single`)
- `audit_stats`: `total_manifest_rows=904`, `included_static_images=350`, `excluded_other_datasets=190`, `excluded_videos=12`, `excluded_duplicates=350`, `excluded_uncertain=2`
- **All 6 folds verified zero-leakage:**
  - `fold 0 (LOSO_signer_1)`: `train=290`, `test=60`, `idx_overlap=0`, `path_overlap=0`, `missing_test=0`, `signer_independent=True`
  - `fold 1 (LOSO_signer_2)`: `train=290`, `test=60`, `idx_overlap=0`, `path_overlap=0`, `missing_test=0`, `signer_independent=True`
  - `fold 2 (LOSO_signer_3)`: `train=290`, `test=60`, `idx_overlap=0`, `path_overlap=0`, `missing_test=0`, `signer_independent=True`
  - `fold 3 (LOSO_signer_4)`: `train=290`, `test=60`, `idx_overlap=0`, `path_overlap=0`, `missing_test=0`, `signer_independent=True`
  - `fold 4 (LOSO_signer_5)`: `train=290`, `test=60`, `idx_overlap=0`, `path_overlap=0`, `missing_test=0`, `signer_independent=True`
  - `fold 5 (LOSO_signer_6)`: `train=300`, `test=50`, `idx_overlap=0`, `path_overlap=0`, `missing_test=10` (`1`–`10`), `signer_independent=True`

### `experiment_config.json`
- `experiment`: `svm_vs_2dcnn_islan_static`
- `excluded_models`: `["mlp", "cnn1d"]`
- `random_seed`: `42`
- `hog_config`: `64×64`, `block_size=16`, `block_stride=8`, `cell_size=8`, `nbins=9`
- `svm_config`: `rbf`, `C=10.0`, `gamma="scale"`, `class_weight="balanced"`, `inner_cv_tuning_requested=false`
- `cnn2d_config`: `96×96×3`, `lr=0.001`, `batch_size=16`, `epochs=30`, `patience=8`, `use_augmentation=true` (no horizontal flip)
- `save_fold_models`: `false`
- `requested_folds`: `"all"`

---

## 6. Recommendation
**Preserve the two existing files untouched and use a separate new `--output-dir` for your next real run.**

Why:
1. The current runner's overwrite guard refuses to run into `evaluation_results/svm_vs_2dcnn` without `--overwrite`, and it has no "resume from existing `folds.json`" mode.
2. Keeping `evaluation_results/svm_vs_2dcnn` untouched preserves the exact `20:02:40` files safely without destructive cleanup or `--overwrite`.
3. A fresh run in a new directory (for example `F:\SignSpeakApp\evaluation_results\svm_vs_2dcnn_run1`) regenerates the exact same deterministic 60-class mapping and 6 LOSO folds from `dataset_manifest.csv` cleanly.
4. *(Note for dashboard display later:)* The backend endpoint `GET /api/experiments/svm-vs-2dcnn` reads the default file `evaluation_results/svm_vs_2dcnn/comparison_results.json`. After inspecting your completed run inside the new folder, you can manually copy `comparison_results.json` and `comparison_results.csv` into `evaluation_results/svm_vs_2dcnn/` (which does not conflict with `folds.json`/`experiment_config.json`), or decide later whether to pass `--overwrite` intentionally.

Example command (do NOT run until you explicitly want training to start):
```powershell
Set-Location F:\SignSpeakApp
F:\SignSpeakApp\.venv\Scripts\python.exe -B -m backend.run_svm_vs_2dcnn_evaluation --output-dir F:\SignSpeakApp\evaluation_results\svm_vs_2dcnn_run1 --run-training
```

---

## 7. Safety Confirmation
- `folds.json` and `experiment_config.json`: **Untouched**
- `data\raw\ISLAN`: **`1088` files** (untouched)
- `data\raw\INCLUDE`: **`190` files** (untouched)
- `data\interim\dataset_manifest.csv`: **`270,907` bytes** (untouched)
- `data\processed\`: **`0` files**
- `models\`: **`0` files**
- Prior docs reports: **All untouched**
- No preprocessing, training, or evaluation executed.
