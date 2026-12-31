# SignSpeak — Dataset Audit and Preprocessing Readiness Report

**Audit Date:** 2026-12-26  
**Project Location:** `F:\SignSpeakApp`  
**Python Environment:** `F:\SignSpeakApp\.venv\Scripts\python.exe` (Python 3.10.11, TensorFlow CPU 2.16.1, NumPy 1.26.4, MediaPipe 0.10.21, OpenCV 4.11.0)  
**Mode:** Strictly read-only inspection (no datasets modified, moved, deleted, or re-downloaded; no backend/frontend changes; no training started).

---

## A. Dataset Folder Status

| Folder | Exists | Total Files on Disk | Valid Media Files | Junk / Metadata Files | Size |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `data/raw/ISLAN` | Yes | 1,088 | 714 (702 `.jpg` + 12 `.mp4`) | 374 (`._*` + `.picasa.ini`) | 2,641.21 MB |
| `data/raw/INCLUDE` | Yes | 190 | 190 (`.mov`) | 0 | 2,714.62 MB |
| `data/raw/INCLUDE/Greetings` | Yes | 190 | 190 (`.mov`) | 0 | 2,714.62 MB |
| `data/processed` | Yes | 0 | — | — | 0 MB |
| `models` | Yes | 0 | — | — | 0 MB |
| `evaluation_results` | Yes | 0 | — | — | 0 MB |

> **Why earlier audit said 714 files in ISLAN:** The earlier check skipped 374 hidden macOS AppleDouble (`._*`) and Picasa (`.picasa.ini`) metadata files. There are **714 real media files** and **1,088 total files on disk**.

---

## B. ISLAN Dataset Report

### 1. Actual Folder Structure (Double-Nested!)
Every top-level category inside `data/raw/ISLAN/` has an extra repeated subfolder from ZIP extraction:
- `data/raw/ISLAN/Alphabets/Alphabets/Double Handed/<A..Z>`
- `data/raw/ISLAN/Alphabets/Alphabets/Single Handed/<A..Z>`
- `data/raw/ISLAN/Numbers/Numbers/<1..10>`
- `data/raw/ISLAN/Multi-Signers/Multi-Signers/Signer_1` through `Signer_6`

### 2. Alphabet Classes & Sample Counts (Valid Media Files)
- **Single Handed (`Alphabets/Alphabets/Single Handed/`):** **151 images** across 26 folders:
  - `A`–`Y` (25 letters): **6 `.jpg` images each** (`150` total; filenames like `a1.jpg`–`a6.jpg`)
  - `Z`: **1 `.jpg` image** (`Z1.jpg`, which is an **exact SHA-256 duplicate** of `Double Handed/Z/Z1.jpg` and `Signer_1/Double_Handed_Alphabets/Z1.jpg`)
- **Double Handed (`Alphabets/Alphabets/Double Handed/`):** **150 images** across 26 folders:
  - `A`–`I` and `K`–`Z` (25 letters): **6 `.jpg` images each** (`150` total; filenames like `A1.jpg`–`A6.jpg`)
  - `J`: **EMPTY (0 files)**

### 3. Number Classes & Sample Counts (Valid Media Files)
- **Numbers (`Numbers/Numbers/`):** **50 images** across 10 folders:
  - `1`, `2`, `3`, `4`, `5`, `6`, `7`, `8`, `9`, `10`: **5 `.jpg` images each** (filenames like `11.jpg`–`15.jpg`, ..., `101.jpg`–`105.jpg`)
- **Missing expected class:** Digit **`0` is NOT present** (the dataset contains `1`–`10` instead of `0`–`9`, contradicting `DATASET_GUIDE.md` and `backend/dataset/registry.py`).

### 4. Multi-Signers Folder Details
`Multi-Signers/Multi-Signers/` contains **351 valid images** + **12 valid `.mp4` videos** (plus 366 hidden `._*` junk files):

| Signer Folder | Subfolders | Valid Images | Valid Videos | Hidden `._*` Files | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `Signer_1` | `Double_Handed_Alphabets` (25 img, 1 vid), `Number` (11 img), `Single_Handed_Alphabets` (25 img, 1 vid) | 61 | 2 (`J1.mp4`, `z1.mp4`) | 66 | Has extra unpaired `Number/61(1).jpg` |
| `Signer_2` | *(none — flat)* | 60 | 2 (`J2.mp4`, `z2.mp4`) | 62 | Organized by signer, not by sign label |
| `Signer_3` | *(none — flat)* | 60 | 2 (`J3.mp4`, `z3.mp4`) | 62 | Organized by signer, not by sign label |
| `Signer_4` | *(none — flat)* | 60 | 2 (`J4.mp4`, `z4.mp4`) | 62 | Organized by signer, not by sign label |
| `Signer_5` | *(none — flat)* | 60 | 2 (`J5.mp4`, `z5.mp4`) | 62 | Organized by signer, not by sign label |
| `Signer_6` | *(none — flat)* | 50 | 2 (`J6.mp4`, `z6.mp4`) | 52 | **Missing all 10 number images** |

### 5. Image & Video Quality Check (100% of Files Audited)
- **Images (all 1,053 `.jpg` files checked with Pillow `verify()` + `load()`):**
  - **702 valid RGB JPEG images** (`0` corrupted real images!)
  - **351 unreadable `._*.jpg` macOS metadata files** (4,096 bytes each — NOT real images)
  - **Unique dimensions (2 only):** `3456 × 4608` (602 images) and `4608 × 3456` (100 images) — **~16 megapixels each!**
- **Videos (all 24 `.mp4` files checked with OpenCV):**
  - **12 valid H.264 `.mp4` videos** (`J1`–`J6.mp4`, `z1`–`z6.mp4`) — **all 12 first & middle frames readable**
  - **12 unreadable `._*.mp4` macOS metadata files** (`moov atom not found`)
  - **Dimensions:** `1920 × 1080` (10 videos), `720 × 1280` (2 videos)
  - **Frame rate:** `24.08`–`30.69 fps`
  - **Duration:** `1.04 s`–`5.90 s` (avg `3.30 s`)
  - **Frame count:** `25`–`181` frames (avg `87.2`)
- **Other metadata files (11):** `Alphabets/Alphabets/Double Handed/A/.picasa.ini`, `Alphabets/Alphabets/Single Handed/P/.picasa.ini`, and 9 `._<folder>` AppleDouble files.

### 6. Duplicate File Audit (Exact SHA-256)
- **349 real-media duplicate groups** (**350 extra duplicate copies!**):
  - **Every copy** in `Alphabets/` and `Numbers/` is almost completely duplicated inside `Multi-Signers/Signer_1..6/` (`348` exact pairs + `1` triple for `Z1.jpg`).
  - **0 duplicates** within the same branch (`Alphabets` alone or `Numbers` alone, except `Single Handed/Z/Z1.jpg` == `Double Handed/Z/Z1.jpg`).
  - **Only 15 unpaired real media files:** the 12 videos (`J1..J6.mp4`, `z1..z6.mp4`), `Single Handed/D/d6.jpg` vs `Multi-Signers/Signer_6/d6.jpg` (different hashes), and `Multi-Signers/Signer_1/Number/61(1).jpg`.
- **Important:** Only **~352 unique real images** and **12 unique real videos** exist in ISLAN — NOT 702 unique images!

### 7. Sample MediaPipe Hand-Detection Check (8 ISLAN Images)
- On 8 tested `4608×3456` images (full size vs resized to max 960 px):
  - **7 / 8 detected hands accurately** (`Single Handed/A/a2, a3` = 1 hand; `Double Handed/A/A1, A2` = 2 hands; `Numbers/1/11, 12` & `Numbers/5/51` = 1 hand).
  - **1 / 8 failed detection (`Single Handed/A/a1.jpg`)** with both `model_complexity=0` and `1` (full and 960 px).
  - Resizing to 960 px gave **identical** detection counts while cutting uncompressed RAM usage from ~48 MB to ~2 MB per image (~23× smaller).

---

## C. INCLUDE Dataset Report (Greetings Subset Only)

### 1. Actual Folder Structure
`data/raw/INCLUDE/Greetings/<NN. Label>/*.MOV`  
No double nesting, no empty folders, no unexpected junk files.

### 2. Labels & Video Counts (All 9 Greetings Classes)
| Folder Name | Cleaned Label (via `normalize_sign_label`) | Valid `.MOV` Videos | Corrupted |
| :--- | :--- | ---: | ---: |
| `48. Hello` | `Hello` | 21 | 0 |
| `49. How are you` | `How are you` | 21 | 0 |
| `50. Alright` | `Alright` | 21 | 0 |
| `51. Good Morning` | `Good Morning` | 21 | 0 |
| `52. Good afternoon` | `Good afternoon` | 22 | 0 |
| `53. Good evening` | `Good evening` | 21 | 0 |
| `54. Good night` | `Good night` | 21 | 0 |
| `55. Thank you` | `Thank you` | 21 | 0 |
| `56. Pleased` | `Pleased` | 21 | 0 |
| **TOTAL** | **9 classes** | **190** | **0** |

> Note: Minor capitalization inconsistency (`Good Morning` vs `Good afternoon`/`Good evening`/`Good night`) comes from the original Zenodo folders and can stay as-is or be normalized consistently.

### 3. Archive Extraction Check
- Both downloaded ZIP parts (`Greetings_1of2.zip` and `Greetings_2of2.zip`) appear **properly extracted** — all 9 Greetings classes (`48` through `56`) are populated evenly with 21–22 videos each (190 total, zero gaps). *(If you want 100% certainty against the Zenodo manifest, compare the 190 total with Zenodo record 4010759.)*

### 4. Video Quality Check (100% of 190 Videos Audited)
- **Format / Codec:** `.MOV` (H.264) — all 190 opened cleanly with OpenCV; **all 190 first and middle frames decoded**.
- **Resolution:** `1920 × 1080` (all 190 videos — uniform!)
- **Frame rate:** `25.0 fps` (all 190 videos — uniform!)
- **Duration:** `1.64 s`–`4.00 s` (average `2.712 s`)
- **Frames per video:** `41`–`100` (average `67.8`)
- **Duplicates:** **0** exact duplicate files.
- **Corrupted / unreadable:** **0**.
- **Sample MediaPipe detection:** Tested `48. Hello/MVI_0029.MOV` mid-frame → **2 hands detected**.
- **Signer IDs:** Filenames are generic camera names (`MVI_0001.MOV`–`MVI_9999.MOV`), so no signer ID metadata is present in the filenames.

---

## D. Existing Code Compatibility Audit

Checked all backend modules (`config.py`, `main.py`, `dataset/registry.py`, `dataset/manager.py`, `dataset/preprocessing.py`, `ml/preprocessing_utils.py`, `ml/svm_model.py`, `ml/mlp_model.py`, `ml/cnn1d_model.py`, `ml/trainer.py`, `scripts/prepare_dataset.py`, `scripts/train_models.py`, `tests/test_pipeline.py`) plus `src/lib/landmarks.ts`.

**Verified directly by running:** `python -B -m backend.scripts.prepare_dataset --scan-only` (read-only).

### What ALREADY Works Well
- `backend/ml/preprocessing_utils.py` and `src/lib/landmarks.ts` use **matching 126-dim wrist-relative normalized landmark math** (Left `[0:63]`, Right `[63:126]`).
- `backend/dataset/manager.py` **already skips hidden dot-files** (`._*`, `.picasa.ini`), so the 374 macOS junk files did NOT crash the scanner.
- `INCLUDE` nested folders (`Greetings/48. Hello/*.MOV`) are parsed **perfectly** into 9 clean classes (`Hello`, `How are you`, `Alright`, `Good Morning`, `Good afternoon`, `Good evening`, `Good night`, `Thank you`, `Pleased`).
- `backend/ml/cnn1d_model.py` builds cleanly with **TensorFlow CPU 2.16.1** (`58,569` parameters — very lightweight for 8 GB RAM).
- `backend/ml/svm_model.py` and `backend/ml/mlp_model.py` are compatible with the installed `scikit-learn 1.7.2` and `joblib 1.6.0`.

### Critical Code-vs-Dataset Mismatches Found (Must Fix Before Training!)

| # | Severity | Issue | Exact Cause in Code | Real Impact |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **CRITICAL** | **8 bogus classes invented from `ISLAN/Multi-Signers`** | `manager.py` (`discover_media_entries`) always uses the **immediate parent folder name** as the label. | Current scanner reports **53 classes instead of 36–45**, including fake labels: `Signer 2` (62), `Signer 3` (62), `Signer 4` (62), `Signer 5` (62), `Signer 6` (52), `Double Handed Alphabets` (26), `Single Handed Alphabets` (26), `Number` (11). |
| **2** | **CRITICAL** | **Massive duplicate leakage (349 exact pairs!)** | `manager.py` scans both `Alphabets/`+`Numbers/` **and** `Multi-Signers/` together without deduplication. | Almost every ISLAN image would be counted **twice** — splitting identical images into both train and test, producing **fake inflated accuracy**! |
| **3** | **CRITICAL** | **All 12 real `J` & `Z` videos are mislabeled** | All 12 `.mp4` videos (`J1..J6.mp4`, `z1..z6.mp4`) live only inside `Multi-Signers/`, NOT inside `Alphabets/` or `Videos/J/`. | Scanner currently reports **0 videos** for labels `J` and `Z` — mislabeling them as `Double Handed Alphabets`, `Single Handed Alphabets`, and `Signer 2..6`. |
| **4** | **HIGH** | **Single-Handed & Double-Handed letters collide** | Both `Single Handed/A` and `Double Handed/A` share immediate parent name `A`. | Merges completely different 1-handed and 2-handed handshapes into one label (`A` = 12 images instead of e.g. `A_single` vs `A_double` or choosing one standard). |
| **5** | **HIGH** | **Signer-independent splitting is broken** | `_infer_group_id()` in `preprocessing.py` only checks if `"signer"` is in the filename stem, ignoring folder names (`Signer_2`) and numeric suffixes (`A1.jpg`..`A6.jpg`). Neither dataset has `metadata.csv`. | `trainer.py` silently falls back to `stratified_sample_level`, leaking signer identity between train and test. |
| **6** | **MEDIUM** | **No resizing before MediaPipe & full arrays in RAM** | `preprocessing.py` passes raw `4608×3456` (16 MP) images and `1920×1080` frames directly to MediaPipe and accumulates all lists in memory. | Slower CPU preprocessing and higher RAM spikes on 8 GB RAM. Resizing max side to 640–960 px is ~23× smaller in RAM. |
| **7** | **MEDIUM** | **Docs / registry claim `0–9` instead of `1–10`** | `DATASET_GUIDE.md` & `registry.py` list `0–9`. | Actual ISLAN folder has **`1`–`10` (no `0`)**. |
| **8** | **LOW** | **1 minor duplicate `Z1.jpg` & `Double Handed/J` empty** | `Single Handed/Z/Z1.jpg` == `Double Handed/Z/Z1.jpg`; `Double Handed/J` has 0 files. | Leave original untouched; handle in loader/manifest script. |

### Do Images and Videos Need Separate Pipelines?
**Yes — practically, keep them separate (or strictly filtered by `--mode`):**
- Static images (`ISLAN` alphabets/numbers) → single-frame 126-dim landmark vector → **SVM / MLP** (`static_only`).
- Dynamic videos (`INCLUDE` Greetings + `ISLAN` `J`/`Z` videos) → ordered `(T=20, 126)` landmark sequence → **1D-CNN** (`dynamic_only`).
- While `trainer.py` supports a `combined` mode (replicated static frames + real sequences), mixing replicated still images with real moving videos blurs the evaluation — **training separate Static and Dynamic models gives much cleaner, more honest results.**

---

## E. Preprocessing Readiness Assessment

| Dataset / Subset | Status | Reason |
| :--- | :--- | :--- |
| **INCLUDE — Greetings (9 classes, 190 `.MOV` videos)** | **Ready** | Clean folder structure, 190/190 valid H.264 1080p 25fps videos, 0 duplicates, 0 junk files, backend scanner maps all 9 labels accurately. Only minor optimization recommended: resize frames to max 640–960 px before MediaPipe for speed/RAM. |
| **ISLAN — Alphabets & Numbers (350 unique images + 12 videos)** | **Ready with corrections** | Real media files are 100% intact (0 corrupted real files!), but the backend scanner **must NOT run on raw `ISLAN/` as-is** due to: (1) `Multi-Signers/` fake classes & duplicate pairs, (2) `J`/`Z` videos trapped in `Multi-Signers/`, (3) Single-Handed vs Double-Handed label collision, (4) `._*` junk files on disk, and (5) missing `metadata.csv` for signer-based splitting. |
| **Combined `ISLAN + INCLUDE` pipeline** | **Ready with corrections** | Works technically once ISLAN labels/deduplication/resizing are fixed via a clean loader/CSV manifest (without modifying original raw files). |

---

## F. Model Training Readiness Assessment

### 1. Achievable Functionality (Honest Scope)
- **Achievable:** Isolated sign classification:
  - **9 dynamic greeting words/phrases** from INCLUDE (`Hello`, `How are you`, `Alright`, `Good Morning`, `Good afternoon`, `Good evening`, `Good night`, `Thank you`, `Pleased`) — **190 clean videos (~21 per class)**.
  - **Static alphabet & number signs** from ISLAN (`1`–`10` + `A`–`Y` single-handed + `A`–`I, K`–`Z` double-handed) — **very small: only 5–6 unique samples per class!**
  - **Dynamic `J` and `Z` videos** from ISLAN (`6` videos each).
- **NOT achievable with current data:** Complete continuous sentence translation / grammar decoding. The datasets contain **isolated words/characters only**, not continuous sentences.

### 2. Model Suitability & 8 GB RAM Feasibility
| Model | Best Dataset | Usable Samples | RAM / CPU Feasibility (8 GB, CPU-only) | Readiness |
| :--- | :--- | :--- | :--- | :--- |
| **1D-CNN (`cnn1d`, TensorFlow CPU 2.16.1)** | **INCLUDE Greetings** (`dynamic_only`) | 190 videos × 9 classes (~21/class) | **Excellent** — only **58,569 params**; trains in seconds to ~1–2 min on CPU | **Ready first!** |
| **SVM (RBF, scikit-learn)** | **ISLAN static** (`static_only`) | 5–6 unique imgs/class (very small!) | **Excellent** — trains in < 1 second | Needs dataset manifest/dedup + small-data caution (or augmentation / extra ISL dataset) |
| **MLP (128-64, scikit-learn)** | **ISLAN static** (`static_only`) | 5–6 unique imgs/class (very small!) | **Excellent** — trains in < 2 seconds | Needs dataset manifest/dedup + **small-data warning** (5–6 samples/class is too tiny for reliable MLP generalization) |

> **Important warning about ISLAN sample size:** With only **5 unique images per number class (`1`–`10`)** and **6 per alphabet hand-mode**, an 80/20 split leaves only **4–5 training samples and 1 test sample per class**. Even a single failed MediaPipe detection drops a class to 4 samples or fewer. For strong final-year-project accuracy on static A–Z/0–9, consider either: (a) using landmark-level augmentation **on training split only**, (b) cross-validation (e.g., Leave-One-Signer-Out across the 6 signers!), or (c) adding a larger verified static ISL dataset (such as Prathum Arikeri Kaggle ISL or Mendeley Multimodal ISL listed in `registry.py`).

### 3. TensorFlow CPU 2.16.1 Compatibility
- **Verified working** with the project code: `is_tensorflow_available()` returns `True`, and `build_cnn1d_model(20, 126, 9)` built cleanly with **58,569 parameters**.

---

## G. Recommended Step-by-Step Preprocessing Plan (Next Stage)

Do **not** copy or modify the raw datasets. Use lightweight **CSV manifests + compact `.npz` landmark files** instead (total processed output will be only a few MB, not GB!).

1. **Preprocess INCLUDE Greetings FIRST (already clean & ready):**
   - Create output folder: `data/processed/include_greetings/`
   - Run preprocessing with `--sources INCLUDE` (after adding frame resizing to max 960 px width/height in `preprocessing.py` so CPU extraction stays fast and under ~500 MB RAM).
   - Process videos **one at a time** (do not hold decoded video frames in memory).
   - Output files: `isl_sequence_landmarks.npz` (`(N, 20, 126)` float32, `< 2 MB`), `isl_static_landmarks.npz`, and `metadata.json`.
   - Labels: 9 cleaned labels (`Hello`, `How are you`, ..., `Pleased`), stored in `classes` + `y_labels`.
   - Verify: check `metadata.json` (`processed_videos` should be close to `190`, note `skipped_no_hand`, confirm all 9 classes have enough samples).

2. **Fix ISLAN labeling WITHOUT moving/deleting raw files (recommended via manifest or loader update):**
   - Build a clean `data/raw/ISLAN/metadata.csv` mapping **only the unique real files**:
     - Deduplicate: **exclude** `Multi-Signers/` images (keep only `Alphabets/` and `Numbers/` images), **include** the 12 unique videos `J1..J6.mp4` and `z1..z6.mp4` with explicit labels `J` and `Z`, and **skip** the duplicate `Single Handed/Z/Z1.jpg` and all `._*` / `.picasa.ini` files.
     - Assign **real `signer_id`** (`signer_1`–`signer_6`) derived from the filename digits (`1`–`6`) so `GroupShuffleSplit` / Leave-One-Signer-Out works cleanly with zero leakage!
     - Decide whether to keep Single-Handed and Double-Handed letters **separate** (e.g., `A_single` vs `A_double`) OR use **Double-Handed** (standard ISL two-handed alphabet, matching 25 letters + dynamic `J` video) / **Single-Handed** separately.
   - Output to `data/processed/islan/` (`static` + `dynamic` separated, `< 1 MB`).

3. **Add small-RAM safeguards to `backend/dataset/preprocessing.py` (when you approve code edits):**
   - Resize images/frames so the longest side is ≤ `960` px (or `640` px for video frames) before MediaPipe.
   - Update `manager.py` / `preprocessing.py` to support skipping unmapped files when a `metadata.csv` manifest is present, and extract `signer_id` from folder/manifest.
   - Keep writing compressed `.npz` (`np.savez_compressed`).

4. **Train & evaluate cleanly (separate benchmarks):**
   - **Dynamic benchmark:** Train `cnn1d` on `INCLUDE Greetings` (`--mode dynamic_only --sources INCLUDE`).
   - **Static benchmark:** Train `svm` and `mlp` on `ISLAN` static images (recommend Leave-One-Signer-Out CV or adding a larger static ISL dataset).
   - Verify no class has `< 2` samples in test, inspect confusion matrix and `skipped_no_hand` count, and report honest accuracy.

5. **Disk & RAM safety checklist:**
   - Do **not** extract video frames as PNG/JPEG folders on disk (wastes gigabytes!). Extract landmarks straight to `.npz` in memory, one video at a time.
   - Keep `max_video_frames=60` (uniformly sampled to `SEQUENCE_LENGTH=20`).
   - Expected processed size: **< 5 MB total** on disk, **< 1 GB peak RAM** during preprocessing.

---

## H. Problems Requiring Your Decision / Action

1. **ISLAN Single-Handed vs Double-Handed alphabets:** Do you want to train them as **separate classes** (e.g., `A_single`, `A_double`), use **only Double-Handed** (standard two-handed ISL, note `J` is video), or keep only **Single-Handed**? *(Do NOT leave both labeled simply `A`, because the handshapes are completely different.)*
2. **ISLAN missing digit `0` & small sample size (5–6 images/class):** Confirm whether `1`–`10` (without `0`) is acceptable for your demo, or whether you plan to add a larger static ISL dataset (like Kaggle Prathum Arikeri or Mendeley Multimodal ISL) so SVM/MLP have enough training samples per class.
3. **Approval to make small code fixes later:** Before running ISLAN preprocessing, we should update `backend/dataset/manager.py` and `backend/dataset/preprocessing.py` to (a) ignore `Multi-Signers/` duplicates while reading `J`/`Z` videos with proper labels, (b) resize huge `4608×3456` / `1920×1080` media before MediaPipe, and (c) preserve `signer_id` for leak-free evaluation.
4. **Optional cleanup of 374 macOS junk files (`._*`, `.picasa.ini`):** They are ignored by the Python scanner and harmless to leave untouched, or you can approve deleting only `._*` and `.picasa.ini` later to tidy the folder. *(Original images and videos should never be deleted.)*
5. **Confirm INCLUDE completeness (optional):** Your `Greetings` folder has 190 clean videos across all 9 classes (`48`–`56`, 21–22 per class). Everything looks complete and extracted, and it is **Ready** for preprocessing right now.
