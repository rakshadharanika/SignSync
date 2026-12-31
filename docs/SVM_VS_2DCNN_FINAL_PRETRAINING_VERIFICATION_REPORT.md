# SignSpeak — SVM (HOG) vs 2D-CNN Final Pre-Training Verification Report

**Date:** 2026-12-28  
**Project Folder:** `F:\SignSpeakApp`  
**Python Environment:** `F:\SignSpeakApp\.venv\Scripts\python.exe` (Python 3.10.11, TensorFlow CPU available)  
**Scope:** LOSO macro metric correction, multi-fold aggregation verification, dashboard consistency update, runner safety audit, synthetic testing, and final safety checks. **No real preprocessing, feature extraction, or model training was executed.**

---

## 1. Original Macro Metric Problem
In `backend/experiments/evaluator.py`, `compute_evaluation_metrics()` previously calculated `macro_precision`, `macro_recall`, and `macro_f1_score` over **all `60` configured class indices** using `zero_division=0`.

When `LOSO_signer_6` is the held-out test signer, only **`50` alphabet classes** exist in the test set and all **`10` number classes (`1`–`10`)** have `support = 0`. Passing all 60 labels caused scikit-learn to treat those 10 absent classes as `0.0`, unfairly pulling down that fold's macro score (e.g., perfect `100%` predictions on all 50 present classes would have scored `50/60 = 0.8333` instead of `1.0000`).

---

## 2. Exact Correction Implemented (`backend/experiments/evaluator.py`)
1. **Supported vs absent split (by ground-truth test support):**
   - `supported_indices = [idx for idx in range(len(classes)) if np.sum(y_t == idx) > 0]`
   - `absent_indices = [idx for idx in range(len(classes)) if idx not in supported_indices]`
2. **Macro metrics (`labels=supported_indices`):**
   - Macro precision, recall, and F1 are now averaged **only over classes with `support > 0` in that fold**.
   - **Absent classes (`support == 0`)** are excluded from the macro denominator and recorded explicitly in `absent_test_classes` (never silently hidden!).
   - **Present classes with zero correct predictions (`support > 0`)** remain inside `supported_indices` and still receive their genuine `0.0` score.
3. **Weighted metrics (`labels=supported_indices`):**
   - Calculated using actual test support across present classes (`support > 0`).
4. **Full 60-class mapping & confusion matrix preserved:**
   - The overall project mapping (`60` classes) is **unchanged**.
   - Every fold's confusion matrix keeps the full `(60 × 60)` shape and identical alphabetical label ordering so compatible fold matrices can be summed accurately.
   - If a model wrongly predicts an absent class, that prediction still appears in the full confusion matrix and penalizes `accuracy` and the true class's `recall`!
5. **Per-class transparency:**
   - Each per-class record now includes `present_in_test: bool` (`support > 0`), clearly distinguishing absent classes from present classes with `0` correct predictions.
   - Added `total_classes`, `supported_test_classes`, `supported_classes`, `absent_test_classes`, and `macro_metric_scope = "supported_test_classes_only"`.
   - Added `total_classes` and `supported_test_classes` columns to `CSV_FIELDNAMES`.

---

## 3. Fold Aggregation & Confusion Matrix Handling
Verified in `aggregate_model_folds()`:
- Separate aggregated summary records (`LOSO_all_folds`) for `hog_svm` and `cnn2d`; all individual fold records preserved in `records` and `folds_by_model`.
- Reports `total_classes` (`60`), `supported_test_classes` (union across evaluated folds: `60`), `mean_supported_test_classes_per_fold` (`58.33` for `5×60 + 1×50`), `min_supported_test_classes_per_fold` (`50`), and `max_supported_test_classes_per_fold` (`60`).
- Skipped/unsupported folds are excluded and never averaged as `0.0`.
- Per-class aggregated metrics average **only folds where `support > 0`** (`5` folds for numbers `1`–`10`, `6` folds for alphabets).
- Confusion matrices are summed element-wise **only** when every evaluated fold has identical `labels` ordering and `(C × C)` dimensions; otherwise they are left uncombined (`[]`) with an explicit warning.

---

## 4. Dashboard Consistency Verification
Checked & updated:
- `src/lib/api.ts` — Added optional TypeScript fields for `total_classes`, `supported_test_classes`, `supported_classes`, `absent_test_classes`, `mean/min/max_supported_test_classes_per_fold`, `macro_metric_scope`, and `present_in_test`.
- `src/pages/ModelPerformanceComparisonPage.tsx` — Now displays:
  - Overall class count badge (e.g., `60 overall classes`).
  - **Macro metrics: supported test classes only** badge & footer note.
  - Supported/total classes (`60/60`, `50–60/fold`) in the aggregated summary table.
  - **Supported Classes** column per row in the **Individual Fold Results** table.
  - Aggregated SVM & 2D-CNN metrics, evaluated & skipped fold counts, and honest **"Evaluation not available yet"** state when untrained (zero fake scores, no artificial winner).

---

## 5. Runner Safety Audit (`backend/run_svm_vs_2dcnn_evaluation.py`)
Verified directly by inspecting code and running safe mode:
- Running without `--run-training` performs read-only validation only (zero files written, no preprocessing, no training, no model weights, no evaluation metrics).
- `run_evaluation()` refuses with `RuntimeError` if called without `--run-training`.
- Protects existing results unless `--overwrite` is explicitly passed.
- Refuses output/model paths inside `data/raw/`.
- Validates manifest, file paths, 60-class mapping, LOSO fold eligibility, TensorFlow availability, and free disk space (`229,300.16 MB` free).
- Reuses existing `static_dataset.py`, `svm_hog.py`, `cnn2d_model.py`, and `evaluator.py`.
- Leaves `backend/ml/cnn1d_model.py` (INCLUDE 1D-CNN) and live recognition untouched.

---

## 6. Tests Added & Actual Results
### New Synthetic Tests in `backend/tests/test_svm_vs_2dcnn.py`
1. `test_macro_metrics_exclude_absent_classes_but_penalize_wrong_present_classes` — Hand-calculated 3-class check (`A` sup=2, `B` sup=2 with 0 correct, `C` absent sup=0): verifies `macro_precision=0.25`, `macro_recall=0.5`, `macro_f1=0.3333` (NOT dragged down by absent `C`!), full `3×3` confusion matrix preserved, and `present_in_test` accurately separates `B` (`True`, F1=`0.0`) from `C` (`False`, sup=`0`).
2. `test_six_fold_loso_60_classes_with_signer6_missing_numbers` — Full 6-fold simulation (`60` classes: `5×60` + `1×50` mimicking `signer_6` missing `1`–`10`) for both `hog_svm` and `cnn2d` independently: verifies `macro_f1=1.0` on `signer_6`, `mean_supported_test_classes_per_fold=58.33`, `sum(confusion_matrix)=350`, numbers `1`–`10` `folds_evaluated=5`, alphabets `folds_evaluated=6`, `12` individual records + `2` aggregated summaries (`14` CSV rows).

### Command Results
- **Python tests:**
  ```powershell
  F:\SignSpeakApp\.venv\Scripts\python.exe -B -m pytest backend/tests/test_svm_vs_2dcnn.py backend/tests/test_pipeline.py -v
  ```
  **Result:** **`28 passed in 54.58s`** (exit code `0`, 0 failed)
- **Safe-mode runner validation:**
  ```powershell
  F:\SignSpeakApp\.venv\Scripts\python.exe -B -m backend.run_svm_vs_2dcnn_evaluation
  ```
  **Result:** Exit code `0` (`350` static images, `60` classes, `0` missing files, `6` eligible folds, `0` files written)
- **Frontend TypeScript check:**
  ```powershell
  F:\SignSpeakApp\node_modules\.bin\tsc.cmd --noEmit
  ```
  **Result:** Exit code `0` (zero errors)

---

## 7. Implemented & Tested vs Untested Future Execution
- **Implemented & Tested:** Dataset manifest filtering, 60-class mapping, LOSO folds with leakage checks, HOG+SVM module, lightweight 2D-CNN architecture/callbacks, absent-class-safe macro metrics, weighted metrics, full `60×60` confusion matrices, multi-fold aggregation, safe-mode runner validation, overwrite protection, API, dashboard UI, and TypeScript checks.
- **NOT Yet Executed (awaiting your explicit authorization):** Real HOG feature extraction on ISLAN images, real 2D-CNN training on ISLAN images, real held-out metrics, wall-clock runtime measurement, and peak RAM profiling.

---

## 8. Safety Counts (Verified Directly on Disk)
- `F:\SignSpeakApp\data\raw\ISLAN`: **`1088` files** (untouched)
- `F:\SignSpeakApp\data\raw\INCLUDE`: **`190` files** (untouched)
- `F:\SignSpeakApp\data\processed`: **`0` files**
- `F:\SignSpeakApp\models`: **`0` files**
- `F:\SignSpeakApp\evaluation_results`: **`0` files**
- Existing `dataset_manifest.csv`, `manifest_summary.json`, `requirements.txt`, `backend/ml/cnn1d_model.py`, and all 6 prior docs reports remain untouched.

---

## 9. Remaining Limitations
1. **Small dataset size:** `350` unique images across `60` classes (`5–6` per class) — expect high fold-to-fold variance and limited real-world generalization.
2. **Unequal signer coverage:** Numbers `1`–`10` exist in `5` signers (`signer_1`–`signer_5`); alphabets exist in `6` signers (`signer_1`–`signer_6`).
3. **Unused helper:** `_create_hog_descriptor()` in `backend/experiments/svm_hog.py` is unused dead code (active `extract_hog_features()` works cleanly).
4. **CPU-only training speed:** 6 folds of the 2D-CNN will take noticeably longer than SVM on CPU.

---

## 10. Exact Commands

### Safe Read-Only Validation
```powershell
Set-Location F:\SignSpeakApp
F:\SignSpeakApp\.venv\Scripts\python.exe -B -m backend.run_svm_vs_2dcnn_evaluation
```

### Future Real Training & Evaluation (Run Only When Explicitly Ready)
```powershell
Set-Location F:\SignSpeakApp
F:\SignSpeakApp\.venv\Scripts\python.exe -B -m backend.run_svm_vs_2dcnn_evaluation --run-training
```
