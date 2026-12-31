# SignSpeak — SVM (HOG) vs 2D-CNN Pre-Training Readiness Report

**Date:** 2026-12-28  
**Project Folder:** `F:\SignSpeakApp`  
**Python Environment:** `F:\SignSpeakApp\.venv\Scripts\python.exe` (Python 3.10.11, TensorFlow CPU available)  
**Mode:** Audit, safe runner preparation, dry-run validation, and synthetic testing only. **No real preprocessing, no feature extraction on real images, and no model training were executed.**

---

## 1. Existing Architecture Reviewed
Inspected prior to adding the runner:
- Documentation: `DATASET_AUDIT_AND_PREPROCESSING_REPORT.md`, `DATASET_FIX_IMPLEMENTATION_REPORT.md`, `SVM_VS_2DCNN_COMPARISON_PLAN.md`, `SVM_VS_2DCNN_IMPLEMENTATION_REPORT.md`, `SVM_VS_2DCNN_AGGREGATION_FIX_REPORT.md` (all kept untouched)
- Experiment modules: `backend/experiments/static_dataset.py`, `backend/experiments/svm_hog.py`, `backend/experiments/cnn2d_model.py`, `backend/experiments/evaluator.py`
- Existing core modules: `backend/config.py`, `backend/dataset/manager.py`, `backend/dataset/preprocessing.py`, `backend/ml/trainer.py`, `backend/main.py`
- Existing tests & frontend: `backend/tests/test_svm_vs_2dcnn.py`, `backend/tests/test_pipeline.py`, `src/lib/api.ts`, `src/pages/ModelPerformanceComparisonPage.tsx`

---

## 2. Evaluation Methodology & Fairness
- **Scope:** Isolated static ISLAN sign-language image recognition only (`350` unique images across `60` classes: `25` Single-Handed alphabets `A_single`–`Y_single`, `25` Double-Handed alphabets `A_double`–`I_double` & `K_double`–`Z_double`, and `10` numbers `1`–`10`).
- **Excluded models:** `MLP` and the existing `INCLUDE` video `1D-CNN` are excluded and untouched.
- **Excluded data:** `190` INCLUDE videos, `12` ISLAN `J_double`/`Z_single` videos, `350` exact SHA-256 duplicates, and `2` uncertain unpaired Multi-Signers images (`61(1).jpg`, `Signer_6/d6.jpg`). Digit `0` is not present and not invented.
- **Different feature representations (intentional & documented):**
  - **SVM** uses hand-crafted **HOG** features extracted from `64×64` grayscale images (`1,764`-dim vector) + `StandardScaler` fitted **only** on each training fold.
  - **2D-CNN** uses raw `96×96×3` **RGB** pixels normalized to `[0, 1]`, with gentle training-only augmentation (**horizontal flip disabled** so handedness is preserved).
  - Both compare **complete model pipelines** evaluated on the exact same image files, class mapping, and LOSO fold assignments.

---

## 3. LOSO Fold Eligibility (Verified Read-Only)
| Fold ID | Fold Name | Held-Out Signer | Train | Test | Missing Test Classes | Status |
| :---: | :--- | :--- | ---: | ---: | :--- | :--- |
| 0 | `LOSO_signer_1` | `signer_1` | 290 | 60 | None | Eligible |
| 1 | `LOSO_signer_2` | `signer_2` | 290 | 60 | None | Eligible |
| 2 | `LOSO_signer_3` | `signer_3` | 290 | 60 | None | Eligible |
| 3 | `LOSO_signer_4` | `signer_4` | 290 | 60 | None | Eligible |
| 4 | `LOSO_signer_5` | `signer_5` | 290 | 60 | None | Eligible |
| 5 | `LOSO_signer_6` | `signer_6` | 300 | 50 | `1`–`10` (10 classes) | Eligible *(with caveat)* |

> **Important scientific note about `LOSO_signer_6`:** `signer_6` has **no number images (`1`–`10`)**. All 60 labels are passed into `compute_evaluation_metrics(..., labels=range(60), zero_division=0)`. While this keeps every confusion matrix aligned at `60×60` for exact summing, the 10 absent number classes contribute `0.0` to `LOSO_signer_6`'s single-fold macro precision/recall/F1. Meanwhile, the aggregated per-class metrics in `evaluator.py` average each class **only over folds where `support > 0`** (5 folds for `1`–`10`, 6 folds for alphabets). Always report `LOSO_signer_6`'s missing-class warning alongside macro and weighted metrics.

---

## 4. Dataset Limitations
- **Very small sample size:** Only `350` unique images across `60` classes (`5` images per number, `6` per alphabet hand-mode). This is **not** sufficient for robust real-world generalization across new users, cameras, or backgrounds.
- **Unequal signer coverage:** Numbers `1`–`10` appear in `5` signers (`signer_1`–`signer_5`); alphabets appear in `6` signers (`signer_1`–`signer_6`).
- **Missing digit `0` & dynamic letters:** `0` is absent; `J_double` and `Z_single` are videos kept outside this static comparison.
- **No synthetic inflation:** No fake samples were invented, and no difficult classes were removed.

---

## 5. Leakage Prevention
- Exact SHA-256 duplicates (`350`) are excluded before fold construction.
- Leave-One-Signer-Out ensures zero index overlap, zero signer overlap, and zero SHA-256 overlap between train and test on every fold.
- `StandardScaler` lives inside the SVM scikit-learn `Pipeline` (fitted only on `X_train`).
- Inner `GroupKFold` hyperparameter tuning (`--tune-svm`, off by default) runs **strictly inside training signers**.
- 2D-CNN early stopping uses `build_inner_train_val_split()` holding out one training signer — **never** the held-out test signer.
- Augmentation applies only during 2D-CNN training (`training=True`); validation and test images are never augmented.
- Existing result files cannot be overwritten unless `--overwrite` is explicitly passed.

---

## 6. Evaluation Runner Design & Usage
**File created:** `backend/run_svm_vs_2dcnn_evaluation.py`

Reuses all existing experiment modules (`static_dataset.py`, `svm_hog.py`, `cnn2d_model.py`, `evaluator.py`) with **no duplicate pipeline or evaluator**.

What it prepares to execute when `--run-training` is passed later:
1. Validate manifest, paths, class mapping, fold eligibility, disk space, and overwrite safety.
2. Save reproducible `folds.json` and `experiment_config.json` (random seeds, HOG config, SVM config, CNN config, tuning flag).
3. Load images **one at a time**, resizing immediately to compact arrays (`64×64` HOG / `96×96×3` RGB) so raw 16 MP photos are never held together in RAM.
4. For each eligible fold, train & test **SVM (HOG)** and **2D-CNN (RGB)** on identical `train_indices` and `test_indices`, recording `status="skipped"` (never `0.0`) for any ineligible fold.
5. Compute accuracy, macro/weighted precision, recall, F1, confusion matrices, per-class metrics, and train/predict timing.
6. Save all individual fold records plus aggregated `LOSO_all_folds` summaries to `evaluation_results/svm_vs_2dcnn/comparison_results.json` and `.csv` in the exact format read by the React dashboard.

---

## 7. Safe Mode vs Explicit Training Mode
- **Default Safe Mode (no `--run-training`):** Read-only validation only — checks manifest, file existence, 60-class mapping, LOSO fold eligibility, TensorFlow availability, free disk space (`229,300.18 MB` free on `F:`), and existing results. Writes **zero** files.
- **Explicit Training Mode (`--run-training`):** Required to begin preprocessing/feature extraction/training. Refuses to overwrite existing results unless `--overwrite` is also passed. Calling `run_evaluation()` programmatically without `--run-training` raises `RuntimeError`.

---

## 8. CPU / RAM Considerations (Windows 11, 8 GB RAM, CPU-Only)
- Raw ISLAN JPEGs are `4608×3456` (~16 MP each, ~48 MB uncompressed per image). The runner loads and resizes **one image at a time** immediately:
  - `350` HOG vectors (`float32 × 1,764`): **~2.4 MB** total in RAM.
  - `350` resized RGB thumbnails (`96×96×3 uint8`): **~9.2 MB** total in RAM (`~37 MB` float32 during fold normalization).
- Lightweight 2D-CNN (`32,092` parameters), `batch_size=16`, `epochs=30` with `EarlyStopping(patience=8)`.
- Calls `tf.keras.backend.clear_session()` and `gc.collect()` between folds to prevent RAM buildup.
- Per-fold model files are **not** saved by default (pass `--save-fold-models` only if desired).
- *Actual wall-clock training runtime and peak RAM are NOT measured yet because training has not been executed.*

---

## 9. Implemented vs Tested vs Planned
- **Implemented & Tested:** Dataset manifest filtering, 60-class mapping, LOSO fold builder with leakage checks, HOG+SVM module, 2D-CNN architecture/callbacks, multi-fold evaluator/aggregator, safe-mode runner validation, overwrite protection, API unavailable state, dashboard aggregated view, and TypeScript checks.
- **Planned (NOT executed yet):** Real HOG feature extraction, real 2D-CNN training across 6 LOSO folds, real held-out evaluation metrics, and dashboard display of real scores.

---

## 10. Tests & Actual Validation Results

### Safe-Mode Runner Validation (Read-Only)
```powershell
F:\SignSpeakApp\.venv\Scripts\python.exe -B -m backend.run_svm_vs_2dcnn_evaluation
```
- **Result:** Exit code `0` (`350` static images, `60` classes, `0` missing files, `TensorFlow available: True`, `229,300.18 MB` free, `Existing results: 0`, all `6` folds eligible with `LOSO_signer_6` missing-class warning, zero files written).

### Python Test Suite
```powershell
F:\SignSpeakApp\.venv\Scripts\python.exe -B -m pytest backend/tests/test_svm_vs_2dcnn.py backend/tests/test_pipeline.py -v
```
- **Result:** **`26 passed in 27.04s`** (exit code `0`, 0 failed — includes new `test_runner_safe_mode_and_arg_parsing`).

### Frontend TypeScript Check
```powershell
F:\SignSpeakApp\node_modules\.bin\tsc.cmd --noEmit
```
- **Result:** Exit code `0` (zero errors).

---

## 11. Remaining Risks & Minor Notes
1. **Macro metric caveat on `LOSO_signer_6`:** Documented in Section 3 above — read per-class `folds_evaluated` and `weighted_f1_score` alongside `macro_f1_score`.
2. **Small dataset variance:** With only `5–6` samples per class, test accuracy per fold can swing noticeably from even 1–2 misclassifications.
3. **Unused helper in `backend/experiments/svm_hog.py`:** `_create_hog_descriptor()` is unused dead code (active `extract_hog_features()` is clean).
4. **No GPU / CPU speed:** Training 6 folds of the 2D-CNN on CPU will take longer than SVM (exact duration will be recorded once `--run-training` is executed).

---

## 12. Exact Commands

### Validate Readiness (Safe Read-Only Mode)
```powershell
Set-Location F:\SignSpeakApp
F:\SignSpeakApp\.venv\Scripts\python.exe -B -m backend.run_svm_vs_2dcnn_evaluation
```

### Start Actual Training & Evaluation Later (Explicit Only)
```powershell
Set-Location F:\SignSpeakApp
F:\SignSpeakApp\.venv\Scripts\python.exe -B -m backend.run_svm_vs_2dcnn_evaluation --run-training
```
*(Optional flags: `--tune-svm` for inner GroupKFold tuning on training signers, `--epochs 30`, `--batch-size 16`, `--save-fold-models`, `--overwrite`.)*
