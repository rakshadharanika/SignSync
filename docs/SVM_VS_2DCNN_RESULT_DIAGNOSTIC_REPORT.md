# SignSpeak — SVM vs 2D-CNN Actual Result Diagnostic Report (`svm_vs_2dcnn_run1`)

**Date:** 2026-12-28  
**Project Folder:** `F:\SignSpeakApp`  
**Results Inspected:** `F:\SignSpeakApp\evaluation_results\svm_vs_2dcnn_run1\`  
**Mode:** Strictly **READ-ONLY** forensic investigation. Zero source files, datasets, manifests, models, or saved result files were modified, deleted, or overwritten. No training or evaluation was executed.

---

## 1. Summary of Actual Saved Results (`comparison_results.json` & `.csv`)
Both models evaluated **all 6 LOSO folds** on the exact same `350` unique ISLAN static images (`60` classes):

| Model | Mean Fold Accuracy | Micro Accuracy (`correct/350`) | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Mean Train Time | Mean Predict Time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SVM (HOG Features)** | `23.61%` | `24.29%` (`85/350`) | `17.61%` | `23.61%` | `18.98%` | `18.98%` | `1.16 s` | `0.115 s` |
| **2D-CNN (Static RGB)** | `1.67%` | `1.71%` (`6/350`) | `0.04%` | `1.67%` | `0.08%` | `0.08%` | `40.22 s` | `0.808 s` |

> Random guessing across `60` balanced classes is **`1 / 60 = 1.67%`**. The 2D-CNN is performing at **exact random-chance level**.

### Per-Fold Breakdown & Prediction Collapse (Verified from Saved Confusion Matrices)
| Fold | Held-Out Signer | Test N | SVM Acc (`correct`) | SVM Unique Pred Classes | CNN Acc (`correct`) | CNN Unique Pred Classes | CNN Top Predictions | CNN Train Time | Inner Val Signer |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | :--- |
| 0 | `signer_1` | 60 | `21.67%` (13) | 30 | `1.67%` (1) | **2** | `'10'` (59), `'M_double'` (1) | `58.4 s` | **`signer_6`** |
| 1 | `signer_2` | 60 | `28.33%` (17) | 25 | `1.67%` (1) | **2** | `'C_single'` (36), `'G_single'` (24) | `31.2 s` | **`signer_6`** |
| 2 | `signer_3` | 60 | `33.33%` (20) | 32 | `1.67%` (1) | **1** | `'G_single'` (60) | `25.1 s` | **`signer_6`** |
| 3 | `signer_4` | 60 | `31.67%` (19) | 32 | `3.33%` (2) | **4** | `'B_single'` (33), `'Z_double'` (21), `'9'` (4), `'Y_single'` (2) | `82.8 s` | **`signer_6`** |
| 4 | `signer_5` | 60 | `26.67%` (16) | 28 | `1.67%` (1) | **1** | `'10'` (60) | `21.0 s` | **`signer_6`** |
| 5 | `signer_6` | 50 | **`0.00%` (0)** | **7** | **`0.00%` (0)** | **2** | `'10'` (44), `'G_single'` (6) | `22.8 s` | `signer_5` |

- Across **all `350` test images**, the 2D-CNN predicted only **`8` out of `60` classes**:
  - `'10'` (`163×`), `'G_single'` (`90×`), `'C_single'` (`36×`), `'B_single'` (`33×`), `'Z_double'` (`21×`), `'9'` (`4×`), `'Y_single'` (`2×`), `'M_double'` (`1×`).
  - Just two classes (`'10'` and `'G_single'`) accounted for **`253 / 350 = 72.3%`** of all CNN predictions.
- By comparison, **SVM clearly learned real visual signal** on portrait signers `signer_1`–`5` (`28.33%` mean, `85/300` correct, `25–32` unique predicted classes per fold), breaking down by sign group as:
  - Double-Handed Alphabets: **`53 / 150` (`35.3%`)** *(or `42.4%` excluding `signer_6`)*
  - Single-Handed Alphabets: **`29 / 150` (`19.3%`)** *(or `23.2%` excluding `signer_6`)*
  - Numbers (`1`–`10`): **`3 / 50` (`6.0%`)**

---

## 2. Step-by-Step Checklist Findings

| # | Check | Finding | Category |
| :-: | :--- | :--- | :--- |
| 1 | **Image loading, RGB channel order, resizing, normalization** | `cv2.imread` (BGR) → `cv2.resize(96, 96, INTER_AREA)` → `cv2.cvtColor(BGR2RGB)` → `uint8` → `normalize_rgb_images` (`/255.0` → `[0.0, 1.0]`). Train and test use identical code. **No channel/scaling bug.** | Checked — Clean |
| 2 | **Label encoding & `class_to_idx` mapping** | Alphabetical `0..59`, `classes` matches `class_to_idx` exactly. **No encoding bug.** | Checked — Clean |
| 3 | **Training / validation assignment in every fold** | **`build_inner_train_val_split()` always picks `train_signers[-1]`, which selects `signer_6` as the early-stopping validation signer for ALL 5 folds `LOSO_signer_1`–`5`.** `signer_6` is missing all 10 number classes (`1`–`10`), has landscape resolution (`4608×3456` vs `3456×4608`), a green-tinted background, and scores **`0.00%` even on SVM**. | **CONFIRMED DESIGN FLAW** |
| 4 | **Architecture, loss, optimizer, learning rate** | Compiles cleanly (`sparse_categorical_crossentropy`, `Adam(lr=0.001)`). However, `GlobalAveragePooling2D` discards spatial finger geometry, `3× BatchNormalization` (`momentum=0.99`) lags severely with only `~15` batches/epoch (`batch_size=16`, `240` train images), and `4` random augmentations + `3` Dropout layers (`0.20, 0.35, 0.25`) over-regularize a tiny 60-class dataset trained from scratch in `≤ 30` epochs. | **LIKELY PRIMARY CAUSE OF COLLAPSE** |
| 5 | **Training history, early stopping, checkpointing** | `save_fold_models=false` and runner does **not** record per-epoch `history`, `best_epoch`, `epochs_completed`, or `val_loss` curves in `comparison_results.json`. Exact stopped epoch per fold is unavailable from disk. | **CONFIRMED OBSERVABILITY GAP** |
| 6 | **Prediction output & class-index decoding** | `predict_cnn2d` returns `np.argmax(probs, axis=1).astype(np.int32)` matching `0..59`. **No decoding bug.** | Checked — Clean |
| 7 | **Single-class collapse?** | **YES — CONFIRMED.** Folds 2 and 4 predicted literally **1 class** on all 60 images; folds 0, 1, 5 predicted **2 classes**; fold 3 predicted **4 classes**. | **CONFIRMED FAILURE MODE** |
| 8 | **Identical samples & fold alignment (SVM vs CNN)** | Verified `True` on **all 6 folds** (`same_fold`, `same_tr`, `same_te`, `same_map`, `same_row_support`). | Checked — Clean |
| 9 | **Image orientation / domain shift (`signer_6`)** | Verified directly via image headers: `signer_1`–`5` (`300/300` images) are **portrait `3456×4608` (`ratio=0.75`)** with neutral/warm backgrounds (`exif_orient=0`); **`signer_6` (`50/50` images) is landscape `4608×3456` (`ratio=1.33`, `exif_orient=none`)** with a green-tinted background (e.g., `A6.jpg` mean RGB `(107, 124, 103)` vs `A1`–`A5` `(109–134, 94–130, 84–122)`). | **CONFIRMED DATASET ANOMALY** |

---

## 3. Confirmed Bugs vs Probable Causes vs Dataset Limitations

### Confirmed Code / Design Issues
1. **Unrepresentative early-stopping validation signer (`static_dataset.py`):** `train_signers[-1]` picks `signer_6` for 5 of 6 folds — missing all 10 number classes and completely out-of-distribution (landscape `4608×3456` + green-tinted background). Monitoring `val_loss` on `signer_6` makes `EarlyStopping` stop prematurely or restore collapsed weights.
2. **Missing training diagnostics (`run_svm_vs_2dcnn_evaluation.py` & `cnn2d_model.py`):** Per-epoch `loss`, `val_loss`, `accuracy`, `val_accuracy`, `epochs_completed`, and `best_epoch` are not saved, preventing direct inspection of whether CNN training loss ever dropped below `ln(60) ≈ 4.09`.
3. **Aspect-ratio distortion on `signer_6`:** Resizing landscape `4608×3456` directly to square `96×96` / `64×64` without aspect-ratio padding or orientation checking warps hand geometry differently from portrait `3456×4608` signers (explaining why **even SVM dropped to `0.00%`** on `signer_6`).

### Likely Modeling Causes of CNN Collapse (Not Syntax Bugs)
1. **Severe underfitting / collapse from scratch:** `240` inner-training images across `60` classes (`4` images per class) = only `15` batches/epoch (`≤ 450` weight updates in `30` epochs).
2. **`BatchNormalization` moving-statistics lag:** With default `momentum=0.99` and very few updates/early stopping, inference (`training=False`) evaluates with stale moving mean/variance close to `(0, 1)` instead of real batch statistics.
3. **`GlobalAveragePooling2D` removes spatial finger position:** Averages the entire hand feature map into 64 scalars, hurting fine-grained sign discrimination.
4. **Heavy stacked regularization:** `4` random augmentations + `3` Dropout layers (`0.20, 0.35, 0.25`) prevent the tiny scratch CNN from fitting even 4 images per class.
5. **No class-weight / background normalization:** Raw RGB photos have large background differences across signers (`mean_rgb` varies from `84` to `184`, and numbers `1`–`10` are systematically brighter at `156–184` than alphabets at `84–134`).

### Confirmed Dataset Limitations (Not Fixable by Code Alone)
1. **Extreme small-data regime:** Only `350` unique images across `60` classes (`4` train images per class in CNN inner split!). Training a 60-class CNN from scratch without transfer learning or hand cropping is fundamentally very difficult on `4` images/class.
2. **`signer_6` missing numbers `1`–`10` and shot in landscape (`4608×3456`)** with a different background.
3. **Background dominance:** Both models see full uncropped rooms/walls rather than cropped hand ROIs (which also limits SVM to `23.61%`).

---

## 4. Recommended Minimum Next Corrections (NOT Applied)
*(Listed only as recommendations — zero code changes were made.)*

1. **Fix inner validation signer selection (`backend/experiments/static_dataset.py`):**
   - Prefer an inner validation signer that has **all 60 classes present** (i.e., pick from `signer_1`–`signer_5`, **never** `signer_6`) when `LOSO_signer_6` is not the test signer.
2. **Record training history (`backend/experiments/cnn2d_model.py` + `run_svm_vs_2dcnn_evaluation.py`):**
   - Save `epochs_completed`, `best_epoch`, final `train_loss`, `train_accuracy`, `val_loss`, and `val_accuracy` per fold inside JSON results so learning vs collapse is immediately visible.
3. **Stabilize the lightweight 2D-CNN for small-data CPU training (`backend/experiments/cnn2d_model.py`):**
   - Replace `BatchNormalization(momentum=0.99)` (or lower momentum to `0.85` / remove BN on tiny batches) so moving stats do not stay stale at inference.
   - Reduce heavy dropout (`0.10–0.20` max) and gentle augmentation during early convergence; consider `Flatten` + compact `Dense` (or `MaxPool` to `6×6` before `Dense`) instead of `GlobalAveragePooling2D`, OR evaluate a lightweight **frozen pretrained feature extractor / hand-ROI crop** if you later want a higher-accuracy final-year-project comparison (documenting the change transparently).
   - Allow more epochs (e.g., `60–80`) with `EarlyStopping` monitoring a valid **60-class** inner validation signer.
4. **Add aspect-ratio-preserving letterbox resize (optional, applied identically to both models):**
   - Pad images to square before resizing so portrait (`signer_1`–`5`) and landscape (`signer_6`) images are not squashed asymmetrically. Also verify visually whether `signer_6` photos are actually rotated 90°!
5. **Keep honest reporting:**
   - Do **not** hide `LOSO_signer_6` or alter `run1` results. Treat `svm_vs_2dcnn_run1` as your authentic baseline run documenting why scratch 2D-CNN collapsed on raw 60-class ISLAN photos and why `signer_6` caused a domain shift.

---

## 5. Safety Confirmation
- `F:\SignSpeakApp\evaluation_results\svm_vs_2dcnn_run1\`: **Untouched**
- `F:\SignSpeakApp\evaluation_results\svm_vs_2dcnn\`: **Untouched** (`folds.json`, `experiment_config.json`)
- `F:\SignSpeakApp\data\raw\ISLAN` & `INCLUDE`: **Untouched**
- `F:\SignSpeakApp\data\interim\dataset_manifest.csv`: **Untouched**
- Zero source code files modified; zero training or evaluation executed.
