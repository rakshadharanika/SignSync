# SignSpeak — SVM vs 2D-CNN Image Loading Performance Fix Report

**Date:** 2026-12-28  
**Project Folder:** `F:\SignSpeakApp`  
**Python Environment:** `F:\SignSpeakApp\.venv\Scripts\python.exe` (Python 3.10.11)  
**Hardware Context:** Windows 11, 8 GB RAM, CPU only  
**Mode:** Code optimization, synthetic unit testing, and read-only verification only. **No real preprocessing, feature extraction, or model training was executed.**

---

## 1. Original Bottleneck (Why the Previous Run Looked Frozen)
The interrupted command `python -B -m backend.run_svm_vs_2dcnn_evaluation --run-training` stopped at `cv2.imread(str(path))` after printing `"Loading compact representations for 350 unique static ISLAN images..."` because of **three compounding bottlenecks**:

1. **Double full-resolution JPEG decoding:** `run_evaluation()` called `_load_single_hog()` for all 350 images **and then** called `_load_single_resized_rgb()` for all 350 images a second time = **`700` full 16 MP (`4608×3456`) JPEG decodes** (~33.6 GB of raw uncompressed BGR pixel traffic through the CPU!).
2. **No fast libjpeg DCT downscaling:** `cv2.imread(str(path))` decoded the entire `4608×3456` bitmap (~48 MB uncompressed per photo) even though HOG only needs `64×64` grayscale and the 2D-CNN only needs `96×96×3` RGB.
3. **No progress output & temporary list copies:** Building Python lists followed by `np.stack()` gave zero progress output during loading and created temporary memory copies.

---

## 2. Exact Fix Implemented (`backend/run_svm_vs_2dcnn_evaluation.py`)
1. **Single-pass shared decode (`_load_single_hog_and_rgb`):**
   - Each image is opened and decoded **exactly ONCE** instead of twice (cuts disk reads & decode count from `700` → **`350`**).
   - Extracts **both** the `1,764`-float HOG vector (`64×64` grayscale via existing `extract_hog_features`) **and** the `96×96×3` RGB `uint8` thumbnail from the same in-memory `bgr` frame, then immediately deletes `bgr` (`del bgr`).
   - Validates `np.isfinite(hog_vec).all()` on every image.
2. **Memory-safe reduced JPEG decoding (`_choose_cv2_imread_flag`):**
   - Checks only the image header dimensions with Pillow (`Image.open`, zero pixel decode).
   - Uses `cv2.IMREAD_REDUCED_COLOR_4` **only** for `.jpg`/`.jpeg` files whose shorter side is `≥ 1024 px`.
   - For ISLAN `4608×3456` JPEGs, this decodes straight to ~`1152×864` (~3 MB uncompressed instead of ~48 MB — **~16× less decode RAM per photo**), while staying **12× larger** than `96×96` (2D-CNN) and **18× larger** than `64×64` (HOG).
   - Small images and non-JPEGs continue using standard `cv2.IMREAD_COLOR`.
   - **Model input dimensions are completely unchanged** (`64×64` grayscale HOG, `96×96×3` RGB 2D-CNN).
3. **Pre-allocated compact arrays & live progress (`load_compact_representations`):**
   - Pre-allocates `hog_features` (`350 × 1764 × float32` ≈ **`2.47 MB`**) and `rgb_compact` (`350 × 96 × 96 × 3 × uint8` ≈ **`9.68 MB`**) directly with `np.empty` — **~12.15 MB total steady-state RAM** (zero duplicate Python lists or `np.stack` copies).
   - Prints flushed progress lines at image 1, every 25 images, and the final image with elapsed seconds.
   - Records `image_loading_strategy` inside `experiment_config.json`.

---

## 3. Fairness & Preservation
- **Exact same sample IDs, labels, 60-class mapping, duplicate/uncertain exclusions, and LOSO fold assignments.**
- Both models reuse the single decoded image safely — no test/train leakage occurs because decoding is per-image and independent (`StandardScaler` still fits only on training fold, 2D-CNN augmentation still runs only during training, no horizontal flip).
- Note on numerical precision: `IMREAD_REDUCED_COLOR_4` performs libjpeg DCT downscaling before `cv2.resize(..., INTER_AREA)`. Minor sub-pixel rounding differences vs full 16 MP decode are expected, while keeping identical `64×64` HOG and `96×96×3` RGB input shapes.

---

## 4. Output-Directory Isolation & Overwrite Safety
- Verified `run_evaluation()` writes all 4 files (`folds.json`, `experiment_config.json`, `comparison_results.json`, `comparison_results.csv`) strictly inside `--output-dir`.
- Verified `check_existing_results()` refuses to overwrite any existing partial directory (including one with only `folds.json` and `experiment_config.json`) unless `--overwrite` is explicitly passed.
- Existing `F:\SignSpeakApp\evaluation_results\svm_vs_2dcnn\folds.json` and `experiment_config.json` remain completely untouched.

---

## 5. Automated Tests & Verification Results
### New Synthetic Test (`backend/tests/test_svm_vs_2dcnn.py`)
- `test_single_pass_shared_image_loader_and_output_dir_isolation`:
  - Uses synthetic JPEGs only inside `tmp_path` (no real dataset images).
  - Confirms tiny JPEGs use `IMREAD_COLOR` and large JPEGs (`1200×1100`) use `IMREAD_REDUCED_COLOR_4`.
  - Spies on `cv2.imread` to prove **3 images = exactly 3 decodes** (never 6).
  - Verifies exact compact shapes/dtypes (`(3, 1764) float32` and `(3, 96, 96, 3) uint8`) and finite HOG features.
  - Verifies an existing partial directory blocks without `--overwrite`, while a separate `--output-dir` passes cleanly without touching the old files.

### Command Results
- **Python tests:**
  ```powershell
  F:\SignSpeakApp\.venv\Scripts\python.exe -B -m pytest backend/tests/test_svm_vs_2dcnn.py backend/tests/test_pipeline.py -v
  ```
  **Result:** **`29 passed in 82.54s`** (exit code `0`, 0 failed)
- **Safe-mode validation on new output directory:**
  ```powershell
  F:\SignSpeakApp\.venv\Scripts\python.exe -B -m backend.run_svm_vs_2dcnn_evaluation --output-dir F:\SignSpeakApp\evaluation_results\svm_vs_2dcnn_run1
  ```
  **Result:** Exit code `0` (`Existing results: 0`, `Missing files: 0`, `228,322.8 MB` free, zero files created)
- **Frontend TypeScript check:**
  ```powershell
  F:\SignSpeakApp\node_modules\.bin\tsc.cmd --noEmit
  ```
  **Result:** Exit code `0` (zero errors)

---

## 6. Safety Confirmation (Verified Directly on Disk)
- `F:\SignSpeakApp\evaluation_results\svm_vs_2dcnn\folds.json`: **Untouched** (`174,668` bytes)
- `F:\SignSpeakApp\evaluation_results\svm_vs_2dcnn\experiment_config.json`: **Untouched** (`1,573` bytes)
- `F:\SignSpeakApp\evaluation_results\svm_vs_2dcnn_run1`: **Not created yet** (safe mode wrote zero files)
- `F:\SignSpeakApp\data\raw\ISLAN`: **`1088` files** (untouched)
- `F:\SignSpeakApp\data\raw\INCLUDE`: **`190` files** (untouched)
- `F:\SignSpeakApp\data\interim\dataset_manifest.csv`: **`270,907` bytes** (untouched)
- `F:\SignSpeakApp\data\processed\`: **`0` files**
- `F:\SignSpeakApp\models\`: **`0` files**
- `requirements.txt`, `backend/ml/cnn1d_model.py`, and all prior docs reports: **Untouched**

---

## 7. Remaining Limitations
- Actual real-image loading time and 6-fold 2D-CNN CPU runtime have **not** been measured yet because `--run-training` was intentionally not executed.
- Real-image DCT 4× reduced decode handles `4608×3456` smoothly; on an 8 GB CPU-only laptop, expect image loading to show clear step-by-step progress (`[1/350]`, `[25/350]`, ..., `[350/350]`).

---

## 8. Exact Command for the Next Real Run (Separate Output Directory)
```powershell
Set-Location F:\SignSpeakApp
F:\SignSpeakApp\.venv\Scripts\python.exe -B -m backend.run_svm_vs_2dcnn_evaluation --output-dir F:\SignSpeakApp\evaluation_results\svm_vs_2dcnn_run1 --run-training
```
