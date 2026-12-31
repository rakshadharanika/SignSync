# SignSpeak — SVM vs 2D-CNN Multi-Fold Result Aggregation Fix Report

**Date:** 2026-12-28  
**Project Folder:** `F:\SignSpeakApp`  
**Python Environment:** `F:\SignSpeakApp\.venv\Scripts\python.exe` (Python 3.10.11)  
**Scope:** Multi-fold Leave-One-Signer-Out (`LOSO`) result aggregation fix in the shared evaluator, dashboard updates, synthetic unit tests, and verification. **No preprocessing or model training was started.**

---

## 1. Files Inspected
- `backend/experiments/evaluator.py`
- `backend/experiments/static_dataset.py`
- `backend/experiments/svm_hog.py`
- `backend/experiments/cnn2d_model.py`
- `backend/main.py`
- `src/lib/api.ts`
- `src/pages/ModelPerformanceComparisonPage.tsx`
- `backend/tests/test_svm_vs_2dcnn.py`
- `docs/SVM_VS_2DCNN_COMPARISON_PLAN.md` (kept untouched)
- `docs/SVM_VS_2DCNN_IMPLEMENTATION_REPORT.md` (kept untouched)
- `docs/DATASET_AUDIT_AND_PREPROCESSING_REPORT.md` (kept untouched)
- `docs/DATASET_FIX_IMPLEMENTATION_REPORT.md` (kept untouched)

---

## 2. Files Modified
- `backend/experiments/evaluator.py` — Implemented multi-fold aggregation (`aggregate_model_folds`), strict fold validity checks, compatible confusion-matrix summing, missing-class-aware per-class averaging, JSON/CSV preservation of all individual folds and aggregated summaries.
- `src/lib/api.ts` — Extended TypeScript interfaces (`StaticPerClassMetric`, `StaticComparisonModelRecord`, `StaticComparisonResponse`) with optional aggregation fields.
- `src/pages/ModelPerformanceComparisonPage.tsx` — Updated dashboard to display aggregated summaries (`summary_records` / `models`), evaluated & skipped fold counts, confusion-matrix aggregation notes, and a separate **Individual Fold Results** table.
- `backend/tests/test_svm_vs_2dcnn.py` — Added 4 synthetic tests covering multi-fold aggregation, skipped/unsupported folds, incompatible confusion matrices, honest unavailable state, and aggregated API responses.

### Files Created
- `docs/SVM_VS_2DCNN_AGGREGATION_FIX_REPORT.md` — This report.

*(No changes made to `backend/experiments/static_dataset.py`, `backend/experiments/svm_hog.py`, `backend/experiments/cnn2d_model.py`, `backend/main.py`, `backend/ml/cnn1d_model.py`, `requirements.txt`, `data/interim/dataset_manifest.csv`, or any raw dataset or prior report.)*

---

## 3. Exact Aggregation Issue Found
In `backend/experiments/evaluator.py`, `save_comparison_results()` previously built `models_map` as:

```python
models_map: Dict[str, Dict[str, Any]] = {}
for rec in records:
    key = str(rec.get("model_id") or rec["model_name"]).lower()
    models_map[key] = rec
```

When multiple LOSO folds were passed for `hog_svm` or `cnn2d` (for example, `LOSO_signer_1` through `LOSO_signer_6`), this loop **silently overwrote earlier folds** and kept **only the last fold** under `models[model_id]`. For ISLAN, that meant the comparison summary would have reflected only `LOSO_signer_6` (which is missing numbers `1`–`10`) instead of the mean across all evaluated folds.

---

## 4. What Was Fixed
1. **Separate per-model aggregation (`aggregate_model_folds`):**
   - Groups incoming records by `model_id` (`hog_svm` and `cnn2d` independently).
   - Preserves **all** original individual fold records in `records` and `folds_by_model`.
   - Builds one aggregated summary per model under `models[model_id]` and `summary_records` with `evaluation_fold = "LOSO_all_folds"` when `≥ 2` evaluated folds exist (keeps original fold label for single-fold inputs for backward compatibility).
2. **Consistent metric and timing aggregation:**
   - Computes mean (and standard deviation in `metric_std`) across evaluated folds for `accuracy`, `macro_precision`, `macro_recall`, `macro_f1_score`, `weighted_f1_score`, `training_duration_sec`, and `prediction_duration_sec`.
   - Also reports `total_training_duration_sec`, `total_prediction_duration_sec`, `train_samples`, `test_samples`, `mean_train_samples`, `mean_test_samples`, `evaluated_folds`, `skipped_folds`, `skipped_fold_names`, and `fold_names`.
3. **CSV export updated:**
   - Added `record_type`, `evaluated_folds`, `skipped_folds`, and `confusion_matrix_aggregated` columns to `CSV_FIELDNAMES`.
   - Keeps every individual fold row (`record_type = "fold"`) and appends aggregated summary rows (`record_type = "aggregated_summary"`) for multi-fold models.
4. **Dashboard updated (`ModelPerformanceComparisonPage.tsx`):**
   - Reads aggregated summaries (`summary_records` / `models.hog_svm` / `models.cnn2d`) for the main metrics table, accuracy chart, precision/recall/F1 chart, timing chart, confusion matrices, and per-class F1 table.
   - Displays evaluated fold counts (and skipped counts when present).
   - Adds an **Individual Fold Results** table so each fold remains inspectable (showing `—` instead of `0%` for unavailable/skipped folds).
   - Preserves the honest **"Evaluation not available yet"** state when no real evaluation exists.

---

## 5. How Missing Classes and Unsupported Folds Are Handled
- **Unsupported / unavailable / skipped folds:** Any fold with `status` in `{"skipped", "unsupported", "unavailable", "failed", "not_available"}`, `test_samples <= 0`, or missing/non-finite core metrics is excluded from metric averaging and logged in `skipped_fold_names` and `warnings` — **never** treated as `0.0`.
- **Models with zero valid folds:** No fake `0.0` summary is created. The model is listed in `unavailable_models` with `evaluated_folds_by_model[model_id] = 0`. If no model has any valid fold, `status` remains `"not_available"` with `"Evaluation not available yet"`.
- **Missing classes within a fold:** Per-class precision, recall, and F1 are averaged **only over folds where that class had `support > 0`**, recording `folds_evaluated` and summed `support`, plus a warning listing classes absent from one or more folds.
- **Confusion matrices:** Element-wise summing across folds occurs **only when** every evaluated fold has the **exact same `labels` ordering** and matching `(C × C)` matrix shape (`confusion_matrix_aggregated = true`). If class ordering or dimensions differ, matrices are **not combined** (`confusion_matrix = []`, `confusion_matrix_aggregated = false`, explicit warning added), and individual fold matrices remain intact inside `records`.

---

## 6. Automated Tests Executed and Actual Results

### Python Test Suite
Command:
```powershell
F:\SignSpeakApp\.venv\Scripts\python.exe -B -m pytest backend/tests/test_svm_vs_2dcnn.py backend/tests/test_pipeline.py -v
```
**Result:** `25 passed in 56.58s` (0 failed, exit code `0`)

New tests added in `backend/tests/test_svm_vs_2dcnn.py`:
- `test_multifold_aggregation_preserves_folds_and_averages_separately` — PASSED
- `test_incompatible_confusion_matrices_not_combined` — PASSED
- `test_empty_and_all_unavailable_folds_return_honest_unavailable` — PASSED
- `test_api_returns_aggregated_results_when_saved` — PASSED

All 8 previously existing `test_svm_vs_2dcnn.py` tests and all 13 `test_pipeline.py` tests also passed.

### Frontend TypeScript Check
Command:
```powershell
F:\SignSpeakApp\node_modules\.bin\tsc.cmd --noEmit
```
**Result:** Exit code `0` (zero errors)

---

## 7. Safety Confirmations
- **No preprocessing started:** `F:\SignSpeakApp\data\processed` has `0` files.
- **No model training started:** `F:\SignSpeakApp\models` has `0` files.
- **No real evaluation metrics generated:** `F:\SignSpeakApp\evaluation_results` has `0` files.
- **Original raw datasets untouched:**
  - `F:\SignSpeakApp\data\raw\ISLAN`: `1088` files
  - `F:\SignSpeakApp\data\raw\INCLUDE`: `190` files
- **Existing manifest & prior reports untouched:** `dataset_manifest.csv`, `DATASET_AUDIT_AND_PREPROCESSING_REPORT.md`, `DATASET_FIX_IMPLEMENTATION_REPORT.md`, `SVM_VS_2DCNN_COMPARISON_PLAN.md`, and `SVM_VS_2DCNN_IMPLEMENTATION_REPORT.md` remain unchanged.
- **No MLP added, INCLUDE 1D-CNN untouched, `requirements.txt` unchanged.**
