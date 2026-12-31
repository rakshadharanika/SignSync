# SignSpeak — Dataset Code Corrections & Implementation Report

**Date:** 2026-12-26  
**Project Location:** `F:\SignSpeakApp`  
**Python Environment:** `F:\SignSpeakApp\.venv\Scripts\python.exe` (Python 3.10.11, TensorFlow CPU 2.16.1, NumPy 1.26.4, MediaPipe 0.10.21, OpenCV 4.11.0)  
**Scope:** Isolated sign recognition only (no continuous sentence translation).  
**Status:** Code fixes implemented, read-only CSV manifest generated under `data/interim/`, and all 13 unit/safety tests passed. **No preprocessing or model training was executed.**

---

## 1. Files Inspected
- `docs/DATASET_AUDIT_AND_PREPROCESSING_REPORT.md` (kept untouched)
- `backend/config.py`
- `backend/dataset/manager.py`
- `backend/dataset/preprocessing.py`
- `backend/dataset/registry.py`
- `backend/ml/trainer.py`
- `backend/ml/preprocessing_utils.py`
- `backend/ml/svm_model.py`, `backend/ml/mlp_model.py`, `backend/ml/cnn1d_model.py`
- `backend/scripts/prepare_dataset.py`
- `backend/scripts/train_models.py`
- `backend/tests/test_pipeline.py`
- Raw dataset structures (read-only) under `data/raw/ISLAN/` and `data/raw/INCLUDE/`

*(No changes made to `requirements.txt`, React frontend, `backend/main.py`, original datasets, or `docs/DATASET_AUDIT_AND_PREPROCESSING_REPORT.md`.)*

---

## 2. Files Created or Modified
### Created
- `backend/dataset/manifest.py` — Read-only dataset parsing, label normalization, SHA-256 duplicate detection, signer ID verification, leak-free `split_group_id` assignment, and CSV/JSON manifest writer (with hard guard refusing to write inside `data/raw/`).
- `data/interim/dataset_manifest.csv` — Full portable manifest (`904` media rows, `264.56 KB`) referencing original files read-only.
- `data/interim/manifest_summary.json` — Clean counts, signer breakdown, duplicate totals, uncertain examples, and missing-class notes.
- `docs/DATASET_FIX_IMPLEMENTATION_REPORT.md` — This report.

### Modified
- `backend/config.py` — Added `INTERIM_DATA_DIR`, `DATASET_MANIFEST_FILE`, `MANIFEST_SUMMARY_FILE`, separate processed directories (`islan_static`, `islan_dynamic`, `include_greetings`), and `MAX_IMAGE_DIM = 960` / `MAX_VIDEO_DIM = 960`.
- `backend/dataset/manager.py` — Replaced immediate-parent-only scanning with `manifest.build_manifest_records()`; added separate `static_classes` and `dynamic_classes`, duplicate exclusion, uncertain-file reporting, signer summary, and missing-class reporting.
- `backend/dataset/preprocessing.py` — Added `resize_keep_aspect()` (max `960 px`, preserving aspect ratio, never upscaling, `cv2.INTER_AREA`), duplicate/uncertain exclusion, frame-by-frame streaming video loop, `media_type_filter`, metadata fields (`signer_id`, `duplicate_groups`, `sha256_hashes`, `alphabet_type`, etc.), and separate helpers: `preprocess_islan_static()`, `preprocess_islan_dynamic()`, and `preprocess_include_greetings()`. *(Code only — not executed.)*
- `backend/ml/trainer.py` — Upgraded `_create_split_indices()` with union-find duplicate merging (`_merge_groups_with_duplicates()`), hard post-split leakage check (`_verify_no_leakage()`), honest `is_signer_independent` flag, no silent random fallback when signer identity is missing, and clear `ValueError` on insufficient data. Updated `_load_aligned_arrays()` to load optional `signer_ids`, `duplicate_groups`, and `sha256_hashes`.
- `backend/scripts/prepare_dataset.py` — Added `--write-manifest` and `--pipeline` (`islan_static`, `islan_dynamic`, `include_greetings`, `custom`) + `--max-dim`.
- `backend/scripts/train_models.py` — Made `--mode` required (prevents accidentally mixing static and dynamic data by default) and prints `is_signer_independent` + `split_note`.
- `backend/tests/test_pipeline.py` — Fixed old test that reused identical stub bytes across distinct classes; added 4 new tests covering all required rules (13 tests total).

---

## 3. Dataset Label Rules Implemented
- **Structural folders NEVER become classes:** `Signer_1`–`Signer_6`, `Single Handed Alphabets`, `Double Handed Alphabets`, `Single Handed`, `Double Handed`, `Alphabets`, `Numbers`, `Number`, `Multi-Signers`, `Images`, `Videos`, etc. are treated strictly as metadata/structure.
- **Hidden/metadata files skipped cleanly (NOT deleted):** `._*` AppleDouble files (`372` files/entries), `.picasa.ini` (`2`), and `data/raw/README.txt` (`1`) — `375` total skipped during manifest generation.
- **ISLAN and INCLUDE stay separate** in summaries, manifest `dataset_name`, and dedicated preprocessing helpers (`preprocess_islan_static`, `preprocess_islan_dynamic`, `preprocess_include_greetings`).
- **INCLUDE Greetings:** Leading numeric prefixes stripped (`48. Hello` → `Hello`, 9 classes, `190` clean `.MOV` videos).

---

## 4. Static Alphabet Class Naming Examples
Single-Handed and Double-Handed alphabets remain **strictly separate**:
- `Alphabets/Alphabets/Single Handed/A/a1.jpg` → `sign_label=A`, `class_label=A_single`, `alphabet_type=single`
- `Alphabets/Alphabets/Double Handed/A/A1.jpg` → `sign_label=A`, `class_label=A_double`, `alphabet_type=double`
- `A_single`–`Y_single`: **25 static classes × 6 images = 150 images** (`Z_single` is 6 dynamic videos, not static images)
- `A_double`–`I_double`, `K_double`–`Z_double`: **25 static classes × 6 images = 150 images** (`J_double` is 6 dynamic videos, not static images)

---

## 5. Number Class Handling
- Actual ISLAN number classes found: **`1`, `2`, `3`, `4`, `5`, `6`, `7`, `8`, `9`, `10`** (`5` unique images each = `50` static images).
- **Digit `0` is NOT present and NOT invented.** It is reported honestly in `missing_expected_classes`.

---

## 6. Duplicate Detection Results (SHA-256)
- **Total raw media files scanned:** `904` (`714` ISLAN + `190` INCLUDE)
- **Duplicate groups found:** `349` (all in ISLAN; `0` in INCLUDE)
- **Duplicate files flagged (kept untouched on disk, excluded from independent counts):** `350`
- **Canonical selection priority:** `Alphabets/Double Handed` (1) → `Alphabets/Single Handed` (2) → `Numbers` (1) → `Multi-Signers` videos (3) → `Multi-Signers` images (4).
- **Cross-folder `Z1.jpg` triple handled cleanly:**
  - `Alphabets/Alphabets/Double Handed/Z/Z1.jpg` → `canonical` (`Z_double`, `dup_0258`, `verified`)
  - `Alphabets/Alphabets/Single Handed/Z/Z1.jpg` → `duplicate` (`Z_single`, `dup_0258`, `ambiguous_cross_folder_copy`)
  - `Multi-Signers/Multi-Signers/Signer_1/Double_Handed_Alphabets/Z1.jpg` → `duplicate` (`Z_double`, `dup_0258`, `verified_from_subfolder`)
- All exact copies share the **exact same `duplicate_group_id` and `split_group_id`**.

---

## 7. J and Z Video-Label Status
All **12 valid `.mp4` videos** exist inside `ISLAN/Multi-Signers/Multi-Signers/Signer_1..6/` and were NOT moved or renamed:
- **`J1.mp4`–`J6.mp4` (6 videos)** → `class_label=J_double`, `media_type=video`, `alphabet_type=double`:
  - `Signer_1/Double_Handed_Alphabets/J1.mp4` → `label_confidence=verified_from_signer1_subfolder`
  - `Signer_2..6/J2..J6.mp4` → `label_confidence=inferred_from_naming_convention` (supported by `Signer_1` subfolder placement, uppercase `J` naming matching Double-Handed convention, and the empty `Alphabets/Double Handed/J` folder).
- **`z1.mp4`–`z6.mp4` (6 videos)** → `class_label=Z_single`, `media_type=video`, `alphabet_type=single`:
  - `Signer_1/Single_Handed_Alphabets/z1.mp4` → `label_confidence=verified_from_signer1_subfolder`
  - `Signer_2..6/z2..z6.mp4` → `label_confidence=inferred_from_naming_convention` (supported by `Signer_1` subfolder placement and lowercase `z` naming matching Single-Handed convention).

---

## 8. Signer Identification Results
- Cross-verified **100%** of the `349` matched `Multi-Signers/` ↔ `Alphabets/`/`Numbers/` SHA-256 pairs: **0 signer mismatches** between `Signer_<N>` folders and filename digits (`1`–`6` for alphabets, `1`–`5` for numbers).
- **ISLAN clean primary samples (`362`):**
  - `signer_1`: `62` | `signer_2`: `62` | `signer_3`: `62` | `signer_4`: `62` | `signer_5`: `62` | `signer_6`: `52` (missing 10 number images)
  - `unknown`: **`0`**
- **INCLUDE clean primary samples (`190`):**
  - `unknown`: **`190`** (generic camera filenames `MVI_0001.MOV`–`MVI_9999.MOV`; no signer ID was invented).

---

## 9. Manifest Location and Sample Rows
- **CSV manifest:** `data/interim/dataset_manifest.csv` (`905` lines including header; `264.56 KB`; portable relative paths)
- **JSON summary:** `data/interim/manifest_summary.json`

| `relative_path` | `class_label` | `media_type` | `alphabet_type` | `signer_id` | `duplicate_status` (`group`) | `split_group_id` | `label_confidence` | `sha256` (12) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `data/raw/INCLUDE/Greetings/48. Hello/MVI_0029.MOV` | `Hello` | `video` | `NA` | `unknown` | `unique` | `rec:INCLUDE/Greetings/48. Hello/MVI_0029.MOV` | `verified` | `ee17e5ad43c8` |
| `data/raw/ISLAN/Alphabets/Alphabets/Double Handed/A/A1.jpg` | `A_double` | `image` | `double` | `signer_1` | `canonical` (`dup_0107`) | `signer:ISLAN:signer_1` | `verified` | `56722ae0ddce` |
| `data/raw/ISLAN/Alphabets/Alphabets/Single Handed/A/a1.jpg` | `A_single` | `image` | `single` | `signer_1` | `canonical` (`dup_0337`) | `signer:ISLAN:signer_1` | `verified` | `f5bfcb522740` |
| `data/raw/ISLAN/Multi-Signers/Multi-Signers/Signer_1/Double_Handed_Alphabets/A1.jpg` | `A_double` | `image` | `double` | `signer_1` | `duplicate` (`dup_0107`) | `signer:ISLAN:signer_1` | `verified_from_subfolder` | `56722ae0ddce` |
| `data/raw/ISLAN/Alphabets/Alphabets/Double Handed/Z/Z1.jpg` | `Z_double` | `image` | `double` | `signer_1` | `canonical` (`dup_0258`) | `signer:ISLAN:signer_1` | `verified` | `bd89c137a692` |
| `data/raw/ISLAN/Alphabets/Alphabets/Single Handed/Z/Z1.jpg` | `Z_single` | `image` | `single` | `signer_1` | `duplicate` (`dup_0258`) | `signer:ISLAN:signer_1` | `ambiguous_cross_folder_copy` | `bd89c137a692` |
| `data/raw/ISLAN/Numbers/Numbers/1/11.jpg` | `1` | `image` | `NA` | `signer_1` | `canonical` (`dup_0255`) | `signer:ISLAN:signer_1` | `verified` | `bc7fecba7e6d` |
| `data/raw/ISLAN/Numbers/Numbers/10/105.jpg` | `10` | `image` | `NA` | `signer_5` | `canonical` (`dup_0163`) | `signer:ISLAN:signer_5` | `verified` | `7d1228b530f5` |
| `data/raw/ISLAN/Multi-Signers/Multi-Signers/Signer_1/Double_Handed_Alphabets/J1.mp4` | `J_double` | `video` | `double` | `signer_1` | `unique` | `signer:ISLAN:signer_1` | `verified_from_signer1_subfolder` | `b5b552e887f5` |
| `data/raw/ISLAN/Multi-Signers/Multi-Signers/Signer_1/Single_Handed_Alphabets/z1.mp4` | `Z_single` | `video` | `single` | `signer_1` | `unique` | `signer:ISLAN:signer_1` | `verified_from_signer1_subfolder` | `3b49fb536fa8` |
| `data/raw/ISLAN/Multi-Signers/Multi-Signers/Signer_2/J2.mp4` | `J_double` | `video` | `double` | `signer_2` | `unique` | `signer:ISLAN:signer_2` | `inferred_from_naming_convention` | `ced7c3778054` |
| `data/raw/ISLAN/Multi-Signers/Multi-Signers/Signer_1/Number/61(1).jpg` | `6` | `image` | `NA` | `signer_1` | `unique` | `signer:ISLAN:signer_1` | `uncertain_unpaired_multisigner_image` | `4c5b482ee3fc` |
| `data/raw/ISLAN/Multi-Signers/Multi-Signers/Signer_6/d6.jpg` | `D_single` | `image` | `single` | `signer_6` | `unique` | `signer:ISLAN:signer_6` | `uncertain_unpaired_multisigner_image` | `c082b116cfa0` |

---

## 10. Data Leakage Prevention Logic
Implemented in `backend/ml/trainer.py`:
- **Union-Find Atomic Grouping (`_merge_groups_with_duplicates`):** Any samples sharing a `sha256_hash`, `duplicate_group_id`, or `signer:`/`session:` group are merged into one indivisible group before splitting.
- **Hard Leakage Assertion (`_verify_no_leakage`):** Raises `RuntimeError` if any index, group ID, or exact SHA-256 hash ever appears in both train and test.
- **Honest Signer-Independence Reporting:**
  - `group_signer_independent` (`is_signer_independent = True`) is returned **only** when every sample has a known signer ID and `≥ 3` unique signers exist.
  - When signer IDs are `unknown` (e.g., INCLUDE Greetings), returns `recording_grouped_unknown_signer` with `is_signer_independent = False` and an explicit explanation.
  - When `< 4` samples, `< 2` classes, or `< 2` independent groups exist, raises `ValueError` instead of silently falling back to random splitting.

---

## 11. Test Results
Command: `python -B -m pytest backend/tests/test_pipeline.py -v`  
**Result: `13 passed in 17.61s`** (0 failed)

- `test_normalize_single_hand_invariance` — PASSED
- `test_pack_two_hands_slot_order` — PASSED
- `test_pad_and_resample_sequence` — PASSED
- `test_dataset_registry_includes_islan_and_include` — PASSED
- `test_normalize_sign_label` — PASSED
- `test_multi_dataset_nested_islan_and_include` — PASSED *(updated fixture to give each synthetic file distinct bytes so SHA-256 deduplication works properly)*
- `test_scan_raw_dataset_empty_and_corrupted` — PASSED
- `test_mixed_modes_preserve_real_video_sequences_temp` — PASSED
- `test_fastapi_endpoints` — PASSED
- `test_islan_separate_single_double_numbers_and_no_bogus_classes` — PASSED
- `test_cross_folder_z1_duplicate_prefers_double_handed_canonical` — PASSED
- `test_split_leakage_prevention_and_unknown_signer_honesty` — PASSED
- `test_resize_keep_aspect_and_separate_modality_selection` — PASSED

Live read-only verification (`python -B -m backend.scripts.prepare_dataset --scan-only`):
- `INCLUDE`: `190` clean videos, `9` dynamic classes, `0` duplicates, `0` uncertain, `0` corrupted, signer=`unknown`.
- `ISLAN`: `350` clean static images (`60` static classes) + `12` clean dynamic videos (`2` dynamic classes: `J_double`, `Z_single`), `350` duplicates excluded, `2` uncertain excluded, `0` corrupted, signers `signer_1`–`signer_6`.

---

## 12. Confirmation: Original Datasets Untouched
Verified file counts right after all changes and tests:
- `data/raw/ISLAN`: **`1,088` files** (exact match — all `714` real media + `374` hidden/metadata files untouched)
- `data/raw/INCLUDE`: **`190` files** (exact match)
- `docs/DATASET_AUDIT_AND_PREPROCESSING_REPORT.md`: **Exists and untouched**

---

## 13. Confirmation: No Preprocessing or Training Started
- `data/processed/`: **`0` files**
- `models/`: **`0` files**
- `evaluation_results/`: **`0` files**

---

## 14. Remaining Issues & Uncertain Labels
1. **2 unpaired Multi-Signers images (flagged `uncertain`, excluded from clean primary counts):**
   - `data/raw/ISLAN/Multi-Signers/Multi-Signers/Signer_1/Number/61(1).jpg` (likely alternate take of number `6`, different SHA-256 from `Numbers/6/61.jpg`)
   - `data/raw/ISLAN/Multi-Signers/Multi-Signers/Signer_6/d6.jpg` (different SHA-256 from `Single Handed/D/d6.jpg`)
2. **ISLAN `J` and `Z` videos in `Signer_2`–`Signer_6`:** Labeled `J_double` / `Z_single` with `label_confidence=inferred_from_naming_convention` (strongly supported by `Signer_1` subfolders, filename casing, and empty `Double Handed/J` folder; recommended to spot-check 1 video each visually when convenient).
3. **INCLUDE Greetings signer IDs:** All `190` videos have `signer_id = unknown` because filenames are `MVI_XXXX.MOV`. Therefore, INCLUDE evaluation splits will be recording-grouped (no duplicate/frame leakage), **not** guaranteed signer-independent unless official signer metadata is added later.
4. **ISLAN small sample count per class:** `5` unique images per number (`1`–`10`) and `6` unique images per alphabet hand-mode (and `6` videos each for `J_double` / `Z_single`). A single failed MediaPipe detection leaves only `4–5` samples — consider Leave-One-Signer-Out CV or adding a larger static ISL dataset before final evaluation.
5. **Minor doc note:** `DATASET_GUIDE.md` and `backend/dataset/registry.py` still mention `0–9` for ISLAN (left untouched to keep edits strictly scoped).
