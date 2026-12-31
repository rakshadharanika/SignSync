# SignSpeak — SVM vs 2D-CNN Stage 2 Implementation Report

**Date:** 2026-12-28  
**Project Folder:** `F:\SignSpeakApp`  
**Python Environment:** `F:\SignSpeakApp\.venv\Scripts\python.exe` (Python 3.10.11, TensorFlow CPU available)  
**Baseline Preserved:** `F:\SignSpeakApp\evaluation_results\svm_vs_2dcnn_run1` (untouched)  
**Prepared Next Output Directory:** `F:\SignSpeakApp\evaluation_results\svm_vs_2dcnn_run2` (not created yet — safe mode wrote zero files)  
**Mode:** Stage 2 code fixes, synthetic unit tests, and safe-mode verification only. **No training or real evaluation was executed.**

---

## 1. Problems Found in Baseline (`svm_vs_2dcnn_run1`)
From `docs/SVM_VS_2DCNN_RESULT_DIAGNOSTIC_REPORT.md`:
1. **Unrepresentative early-stopping validation signer:** `train_signers[-1]` selected **`signer_6`** (landscape `4608×3456`, green-tinted background, missing all 10 number classes `1`–`10`, `0.00%` even on SVM) as the inner validation signer for **5 of 6 folds**.
2. **Missing per-fold training history:** Per-epoch `loss`, `val_loss`, `accuracy`, `val_accuracy`, `best_epoch`, and early-stopping status were not saved in JSON.
3. **2D-CNN collapse (`1.67%` ≈ random guessing):** `GlobalAveragePooling2D` discarded spatial finger geometry, `3× BatchNormalization(momentum=0.99)` lagged on ~15-batch/epoch runs, heavy dropout (`0.20, 0.35, 0.25`) + stronger augmentation over-regularized `~4` images/class, and `epochs=30` (`patience=8`) cut training short.
4. **Aspect-ratio distortion:** Direct square resizing squashed portrait `3456×4608` (`signer_1`–`5`) and landscape `4608×3456` (`signer_6`) asymmetrically.

---

## 2. Files Changed
- `backend/experiments/static_dataset.py` — Added `inspect_inner_val_split()` and updated `build_inner_train_val_split()` to call it.
- `backend/experiments/cnn2d_model.py` — Stabilized 2D-CNN (`Flatten` spatial grid, `bn_momentum=0.85`, gentler dropout/augmentation, `epochs=60`, `patience=12`) and added `summarize_training_history()`.
- `backend/experiments/evaluator.py` — Added optional `validation_info` and `training_history` fields to `build_model_result_record()`.
- `backend/run_svm_vs_2dcnn_evaluation.py` — Added `letterbox_pad_to_square()` (applied identically to HOG+SVM and 2D-CNN before resizing, no auto-rotation), wired `inspect_inner_val_split()`, saved `validation_info` & `training_history` into JSON, updated `--epochs` default to `60`, and recorded Stage 2 strategies in `experiment_config.json`.
- `backend/tests/test_svm_vs_2dcnn.py` — Added 3 Stage 2 unit tests (`32` total tests).
- `docs/SVM_VS_2DCNN_STAGE2_IMPLEMENTATION_REPORT.md` — This report.

*(Zero changes to frontend files, `backend/experiments/svm_hog.py`, `backend/ml/cnn1d_model.py`, `requirements.txt`, `dataset_manifest.csv`, raw datasets, `svm_vs_2dcnn_run1`, or prior reports.)*

---

## 3. Exact Validation-Selection Correction
Implemented in `inspect_inner_val_split()` (`backend/experiments/static_dataset.py`):
- Counts distinct classes covered by each candidate training signer **strictly inside `train_indices`**.
- **Never** selects the held-out test signer (raises `ValueError` if requested explicitly).
- Selects deterministically the **first sorted full-coverage signer** (all `60/60` classes).
- Raises `ValueError` if `require_full_coverage=True` and no candidate signer has full coverage; otherwise falls back deterministically to the highest-coverage signer and logs an explicit warning (`is_full_coverage=False`, `missing_classes`).
- Verified read-only against the real ISLAN manifest:
  - Fold 0 (`LOSO_signer_1`): **`val=signer_2 (60/60)`**
  - Fold 1 (`LOSO_signer_2`): **`val=signer_1 (60/60)`**
  - Fold 2 (`LOSO_signer_3`): **`val=signer_1 (60/60)`**
  - Fold 3 (`LOSO_signer_4`): **`val=signer_1 (60/60)`**
  - Fold 4 (`LOSO_signer_5`): **`val=signer_1 (60/60)`**
  - Fold 5 (`LOSO_signer_6`): **`val=signer_1 (60/60)`** *(outer test fold `signer_6` preserved intact!)*

---

## 4. 2D-CNN Architecture & Training Changes (vs `run1`)
| Setting | `run1` Baseline | Stage 2 (`run2`) | Reason |
| :--- | :--- | :--- | :--- |
| Input size | `96×96×3` RGB `[0, 1]` | `96×96×3` RGB `[0, 1]` | Unchanged |
| Spatial head | `GlobalAveragePooling2D()` | `MaxPooling2D(2)` → `Flatten()` (`6×6×64 = 2,304`) | Preserves where fingers sit spatially |
| `BatchNormalization` momentum | `0.99` (Keras default) | `0.85` | Tracks stats faster on ~15-batch/epoch runs |
| Dropout rates | `0.20`, `0.35`, `0.25` | `0.10`, `0.20` | Keeps regularization without starving 4 imgs/class |
| Train-only augmentation | rot `0.05`, zoom `0.08`, shift `0.05`, contrast `0.10` | rot `0.03`, zoom `0.05`, shift `0.03`, contrast `0.05` (no flip) | Gentler for small-data convergence |
| Max epochs / patience | `30` / `8` | `60` / `12` (`restore_best_weights=True`) | Gives scratch CNN room to converge against a valid 60-class val signer |
| Model size (`60` classes) | `32,092` params | **`~175,452` params (`< 200k`)** | Still lightweight for 8 GB RAM CPU |
| Training history saved | Not saved | Full per-epoch `loss`, `val_loss`, `accuracy`, `val_accuracy`, `best_epoch`, `early_stopped`, `restore_best_weights` | Enables exact diagnosis of learning vs collapse |

*(SVM HOG pipeline remains unchanged; both models share the exact same outer LOSO splits and sample assignments.)*

---

## 5. Image Preprocessing Changes
- Added `letterbox_pad_to_square(bgr, pad_value=(128, 128, 128))` inside `backend/run_svm_vs_2dcnn_evaluation.py`.
- Applied **identically** to both HOG+SVM (`64×64` grayscale) and 2D-CNN (`96×96×3` RGB) right after single-pass `IMREAD_REDUCED_COLOR_4` decode.
- Preserves portrait (`3456×4608`) and landscape (`4608×3456`) aspect ratios without stretching hand shapes.
- Does **NOT** rotate images automatically (no unverified assumptions about `signer_6` rotation).
- Keeps model input size at **`96×96×3`** (CNN) and **`64×64`** (HOG).

---

## 6. Tests Executed & Actual Results
### Python Test Suite
```powershell
F:\SignSpeakApp\.venv\Scripts\python.exe -B -m pytest backend/tests/test_svm_vs_2dcnn.py backend/tests/test_pipeline.py -v
```
**Result:** **`32 passed in 38.27s`** (exit code `0`, 0 failed)

New Stage 2 tests added:
- `test_stage2_inner_val_prefers_full_coverage_never_test_or_incomplete` — PASSED
- `test_stage2_training_history_serialization_and_cnn_updates` — PASSED
- `test_stage2_letterbox_padding_preserves_aspect_ratio_no_rotation` — PASSED

### Safe-Mode Validation for `svm_vs_2dcnn_run2`
```powershell
F:\SignSpeakApp\.venv\Scripts\python.exe -B -m backend.run_svm_vs_2dcnn_evaluation --output-dir F:\SignSpeakApp\evaluation_results\svm_vs_2dcnn_run2
```
**Result:** Exit code `0` (`350` images, `60` classes, `0` missing files, `Existing results: 0`, all `6` folds `ELIGIBLE` with `60/60` inner validation signers, `228,320.64 MB` free, zero files created).

*(No frontend files were changed, so `tsc.cmd --noEmit` was not re-run in this session.)*

---

## 7. Confirmation That `run1` and Original Datasets Remain Unchanged
Verified directly on disk:
- `F:\SignSpeakApp\evaluation_results\svm_vs_2dcnn_run1\`: **4 files untouched** (`comparison_results.csv`, `comparison_results.json`, `experiment_config.json`, `folds.json`)
- `F:\SignSpeakApp\evaluation_results\svm_vs_2dcnn\`: **2 files untouched** (`experiment_config.json`, `folds.json`)
- `F:\SignSpeakApp\evaluation_results\svm_vs_2dcnn_run2\`: **Not created yet** (safe mode wrote 0 files)
- `F:\SignSpeakApp\data\raw\ISLAN`: **`1088` files** (untouched)
- `F:\SignSpeakApp\data\raw\INCLUDE`: **`190` files** (untouched)
- `F:\SignSpeakApp\data\processed\`: **`0` files**
- `F:\SignSpeakApp\models\`: **`0` files**
- `requirements.txt`, `dataset_manifest.csv`, `cnn1d_model.py`, and all prior reports: **Untouched**

---

## 8. Exact Command to Run Stage 2 (`svm_vs_2dcnn_run2`) Later
```powershell
Set-Location F:\SignSpeakApp
F:\SignSpeakApp\.venv\Scripts\python.exe -B -m backend.run_svm_vs_2dcnn_evaluation --output-dir F:\SignSpeakApp\evaluation_results\svm_vs_2dcnn_run2 --run-training
```

---

## 9. Remaining Limitations / Concerns
1. **Extreme small-data regime:** Only `350` unique images across `60` classes (`4` train images per class in the CNN inner split). Even a cleaner scratch 2D-CNN may struggle compared to HOG+SVM or a pretrained/hand-cropped approach.
2. **`signer_6` domain shift:** Letterbox padding removes aspect-ratio stretching, but `signer_6`'s landscape framing, green-tinted background, and missing numbers (`1`–`10`) remain genuine dataset properties — we kept `signer_6` untouched for honest evaluation.
3. **Slightly longer CPU runtime:** Allowing up to `60` epochs with `Flatten` (~175k params) will take longer per fold than `run1` (which averaged ~`40s/fold`).
4. **Validation signer correlation:** Folds 1–5 all pick `signer_1` deterministically as the first sorted full-coverage signer; it is reproducible and full-coverage (`60/60`), though rotating across `signer_1`–`5` could be considered in a later experiment.
