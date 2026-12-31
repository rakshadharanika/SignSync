# SignSpeak — SVM vs 2D-CNN Implementation Report

**Date:** 2026-12-26  
**Project Folder:** `F:\SignSpeakApp`  
**Python Environment:** `F:\SignSpeakApp\.venv\Scripts\python.exe` (Python 3.10.11, TensorFlow CPU 2.16.1, NumPy 1.26.4, OpenCV 4.11.0, scikit-learn 1.7.2)  
**Scope:** Infrastructure, evaluation code, dashboard UI, documentation, and synthetic tests for **ISLAN static images only** (`HOG + SVM` vs `Lightweight 2D-CNN`). **No MLP included. Existing INCLUDE 1D-CNN untouched. No preprocessing or training executed.**

---

## 1. Files Inspected
- `docs/DATASET_AUDIT_AND_PREPROCESSING_REPORT.md` (untouched)
- `docs/DATASET_FIX_IMPLEMENTATION_REPORT.md` (untouched)
- `data/interim/dataset_manifest.csv` (read-only verification)
- `backend/main.py`
- `backend/config.py`
- `backend/ml/cnn1d_model.py` (verified untouched: timestamp `24-12-2026 21:03:25`)
- `requirements.txt` (verified untouched: timestamp `24-12-2026 21:08:46`)
- `src/App.tsx`
- `src/components/AppLayout.tsx`
- `src/lib/api.ts`
- `src/pages/ModelComparisonPage.tsx` (preserved untouched)
- `package.json`

---

## 2. Files Created
### Backend Experiment Modules (`backend/experiments/`)
- `backend/experiments/__init__.py`
- `backend/experiments/static_dataset.py` — Shared ISLAN static image filter, deterministic `class_to_idx` mapping, Leave-One-Signer-Out (`LOSO`) fold builder with zero-leakage checks, inner train/val signer splitter, and reproducible JSON fold persistence.
- `backend/experiments/svm_hog.py` — OpenCV `HOGDescriptor` feature extractor (`64 × 64` grayscale → `1,764`-dim float32 vector), `StandardScaler` + `SVC` pipeline, inner `GroupKFold` hyperparameter tuner, and save/load helpers. *(Zero new dependencies needed!)*
- `backend/experiments/cnn2d_model.py` — Lightweight TensorFlow/Keras 2D-CNN for `(96, 96, 3)` static RGB images (`32,092` parameters for `60` classes), gentle training-only augmentation (no horizontal flip), `EarlyStopping` + `ModelCheckpoint`, and save/load helpers.
- `backend/experiments/evaluator.py` — Shared metrics computation (`accuracy`, `macro`/`weighted` precision, recall, F1, confusion matrix, per-class metrics, training/prediction time), JSON/CSV storage, and honest `"Evaluation not available yet"` loader.

### Tests, Frontend & Documentation
- `backend/tests/test_svm_vs_2dcnn.py` — 8 automated synthetic tests (no real image loading or training).
- `src/pages/ModelPerformanceComparisonPage.tsx` — Separate React page named **Model Performance Comparison** (`/static-comparison`).
- `docs/SVM_VS_2DCNN_COMPARISON_PLAN.md` — Beginner-friendly experiment design and metric guide.
- `docs/SVM_VS_2DCNN_IMPLEMENTATION_REPORT.md` — This report.

---

## 3. Files Modified (Minimal Surgical Additions Only)
- `backend/main.py` — Added 1 read-only endpoint: `GET /api/experiments/svm-vs-2dcnn` (returns `load_comparison_results()` — honestly reports `status: "not_available"` until real evaluation runs).
- `src/lib/api.ts` — Added TypeScript interfaces (`StaticPerClassMetric`, `StaticComparisonModelRecord`, `StaticComparisonResponse`) and `api.getStaticComparison()`.
- `src/App.tsx` — Added route `/static-comparison` → `<ModelPerformanceComparisonPage />` (existing `/detect`, `/comparison`, `/models`, `/dataset`, etc. untouched).
- `src/components/AppLayout.tsx` — Added sidebar navigation link **Model Performance Comparison**.

---

## 4. SVM Implementation Details (`backend/experiments/svm_hog.py`)
- **Feature extractor:** Built-in OpenCV `cv2.HOGDescriptor` (no `scikit-image` needed, `requirements.txt` unchanged).
- **Default config (`HOGConfig`):** `64 × 64` grayscale, `block_size=16`, `block_stride=8`, `cell_size=8`, `nbins=9` → **`1,764` float32 features**.
- **Scaling:** `StandardScaler` inside scikit-learn `Pipeline` (fitted ONLY on training fold).
- **Classifier:** `SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, class_weight="balanced", random_state=42)`.
- **Hyperparameter tuning:** Optional `build_inner_cv_tuner()` uses `GroupKFold` strictly inside the training fold (`n_jobs=1` for 8 GB RAM safety).
- **Error handling:** Validates image shape, non-empty batches, class count ≥ 2, and distinct training classes.
- **Reusable I/O:** `train_hog_svm`, `predict_hog_svm`, `save_hog_svm`, `load_hog_svm`.

---

## 5. 2D-CNN Implementation Details (`backend/experiments/cnn2d_model.py`)
- **Architecture (`signspeak_lightweight_2d_cnn`):**
  - `Input((96, 96, 3))` normalized float32 `[0, 1]`
  - Optional `training_only_augmentation`: `RandomRotation(0.05)`, `RandomZoom(0.08)`, `RandomTranslation(0.05)`, `RandomContrast(0.10)` — **no horizontal flip** so left/right hand meaning is preserved; active ONLY when `training=True`.
  - `Conv2D(16, 3, same, relu)` → `BatchNormalization` → `MaxPooling2D(2)`
  - `Conv2D(32, 3, same, relu)` → `BatchNormalization` → `MaxPooling2D(2)` → `Dropout(0.20)`
  - `Conv2D(64, 3, same, relu)` → `BatchNormalization` → `GlobalAveragePooling2D` → `Dropout(0.35)`
  - `Dense(64, relu)` → `Dropout(0.25)` → `Dense(num_classes, softmax)`
- **Verified size (synthetic `num_classes=60`):** **`32,092` parameters** (very light for 8 GB RAM CPU).
- **Training setup:** `Adam(lr=1e-3)`, `sparse_categorical_crossentropy`, `batch_size=16`, `EarlyStopping(patience=8, restore_best_weights=True)`, optional `ModelCheckpoint(save_best_only=True)`.
- **Reusable I/O:** `train_cnn2d`, `predict_cnn2d`, `save_cnn2d`, `load_cnn2d`.
- **1D-CNN check:** `backend/ml/cnn1d_model.py` was **not** modified or reused.

---

## 6. Shared Dataset & Evaluation Design
Verified read-only against `data/interim/dataset_manifest.csv` (`test_real_manifest_static_islan_read_only_summary`):
- **Included static samples:** **`350` unique clean ISLAN images**
- **Exact class count:** **`60` classes** (`A_single`–`Y_single`: 25 classes; `A_double`–`I_double` & `K_double`–`Z_double`: 25 classes; numbers `1`–`10`: 10 classes)
- **Strictly excluded:** `190` INCLUDE videos, `12` ISLAN `J_double`/`Z_single` videos, `350` exact SHA-256 duplicates, `2` uncertain unpaired Multi-Signers images (`61(1).jpg`, `Signer_6/d6.jpg`). No digit `0` invented.
- **Shared `class_to_idx`:** Sorted alphabetically; identical for both SVM and 2D-CNN.
- **Shared folds:** **6 Leave-One-Signer-Out folds** (`LOSO_signer_1` through `LOSO_signer_6`).
- **Common result files (not generated yet):** `evaluation_results/svm_vs_2dcnn/comparison_results.json` and `evaluation_results/svm_vs_2dcnn/comparison_results.csv`.

---

## 7. Data Leakage Prevention
- Excludes all exact SHA-256 duplicate copies before splitting.
- Enforces **Leave-One-Signer-Out** so the same signer never appears in both train and test.
- Hard assertions verify zero index overlap, zero signer overlap, and zero SHA-256 hash overlap on every fold.
- `build_inner_train_val_split()` splits validation signer strictly from training indices (never touches held-out test signer).
- Refuses to build LOSO folds if any sample has `signer_id == "unknown"` (never silently falls back to random split).
- Honestly reports per-fold missing test classes (`LOSO_signer_6` lacks numbers `1`–`10`).

---

## 8. Dashboard Implementation Status
- **Page:** `src/pages/ModelPerformanceComparisonPage.tsx` (route `/static-comparison`, sidebar label **Model Performance Comparison**).
- **Separate from:** Live Webcam Detection (`/detect`) and the existing SVM/MLP/1D-CNN page (`/comparison`).
- **When untrained (current state):** Displays **"Evaluation not available yet"** with zero fake scores, zero placeholder charts, and no artificial winner.
- **When real results exist:** Renders side-by-side metrics table, accuracy bar chart, precision/recall/F1 chart, training/prediction time chart, SVM & 2D-CNN confusion matrices, per-class F1 table, and evaluation summary/limitations.

---

## 9. Automated Test Results
### Python Unit & Safety Tests
Command: `python -B -m pytest backend/tests/test_svm_vs_2dcnn.py backend/tests/test_pipeline.py -v`  
**Result: `21 passed in 26.41s`** (0 failed)

New tests in `test_svm_vs_2dcnn.py` (8 / 8 passed):
- `test_filter_class_mapping_separation_and_exclusions` — PASSED
- `test_shared_loso_folds_leakage_prevention_and_persistence` — PASSED
- `test_loso_refuses_unknown_signers` — PASSED
- `test_real_manifest_static_islan_read_only_summary` — PASSED
- `test_hog_feature_extraction_and_svm_pipeline_synthetic` — PASSED
- `test_cnn2d_architecture_synthetic_input_and_output_dim` — PASSED
- `test_evaluator_metrics_json_csv_and_missing_unavailable` — PASSED
- `test_api_static_comparison_endpoint_unavailable` — PASSED

Existing tests in `test_pipeline.py`: **13 / 13 passed**.

### Frontend TypeScript Check
Command: `.\node_modules\.bin\tsc.cmd --noEmit`  
**Result: Exit code `0` (zero errors)**

---

## 10. Unresolved Issues / Limitations
1. **`signer_6` missing numbers `1`–`10`:** Fold `LOSO_signer_6` tests only the `50` alphabet classes; numbers `1`–`10` are evaluated across `5` folds (`signer_1`–`signer_5`). Explicitly detected and logged in fold warnings.
2. **Small sample count:** `350` total images across `60` classes (`5–6` per class). Expect modest accuracy on deep learning without strong augmentation or additional static ISL data.
3. **Evaluation runner not yet triggered (by request):** This task implemented the models, folds, evaluator, API, dashboard, and tests only. A lightweight execution script can be added/run in the next stage when you are ready to run real training and evaluation.

---

## 11. Confirmation: Original Datasets Unchanged
Verified directly after all edits and tests:
- `data/raw/ISLAN`: **`1,088` files** (exact match — all real media & metadata untouched)
- `data/raw/INCLUDE`: **`190` files** (exact match)
- `docs/DATASET_AUDIT_AND_PREPROCESSING_REPORT.md`: **Exists and untouched**
- `docs/DATASET_FIX_IMPLEMENTATION_REPORT.md`: **Exists and untouched**
- `requirements.txt` & `backend/ml/cnn1d_model.py`: **Untouched**

---

## 12. Confirmation: No Preprocessing Started
- `data/processed/`: **`0` files**
- No HOG features extracted from real images.
- No MediaPipe landmarks extracted.
- No original images resized or converted.

---

## 13. Confirmation: Neither SVM nor 2D-CNN Trained
- `models/`: **`0` files**
- `evaluation_results/`: **`0` files**
- Live endpoint `GET /api/experiments/svm-vs-2dcnn` returns `{"status": "not_available", "message": "Evaluation not available yet"}`.
