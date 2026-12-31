# Dataset Guide — ISLAN (A–Z, 0–9) + AI4Bharat INCLUDE (Common Words)

This project supports **both datasets together** inside `data/raw/`, including **mixed images + videos** and **nested folders**.

It **does not bundle** copyrighted raw datasets and **never silently mixes ASL into ISL**.

---

## 1. Recommended Two-Dataset Plan

### Dataset 1 — ISLAN (Alphabets A–Z and Numbers 0–9)
- **Authors:** R. Elakkiya and E. Rajalakshmi
- **Source:** Mendeley Data — DOI `10.17632/rc349j45m5.1`
- **Link:** https://data.mendeley.com/datasets/rc349j45m5/1
- **License:** CC BY 4.0 (verify exact terms on the download page)
- **Data Type:** **Mixed** — 700 sign images (JPEG, 350 unique) + 24 sign videos (12 unique) from 6 volunteer signers. Dynamic action letters like **`J`** and **`Z`** are videos.
- **Placement:** Extract inside `data/raw/ISLAN/`
  - Works whether the folder is flat (`data/raw/ISLAN/A/*.jpg`) **or** nested (`data/raw/ISLAN/Images/A/*.jpg` and `data/raw/ISLAN/Videos/J/*.mp4`).

### Dataset 2 — AI4Bharat INCLUDE (Common ISL Words)
- **Authors:** AI4Bharat, IIT Madras
- **Source:** Zenodo Record `4010759` | Paper DOI `10.1145/3394171.3413528`
- **Link:** https://zenodo.org/records/4010759
- **License:** CC BY-SA 4.0
- **Data Type:** **Videos** across 15 word categories.
- **Recommended for 8 GB RAM:** Download **only 1–2 small categories** first (such as **Greetings** and **Pronouns**). Download **all zip parts** belonging to each chosen category.
- **Placement:** Extract inside `data/raw/INCLUDE/`
  - Nested folders like `data/raw/INCLUDE/Greetings/48. Hello/*.mp4` are detected automatically, and numbered prefixes like `"48. Hello"` are cleaned to `"Hello"`.

### Alternative Static Datasets (Optional)
- **Mendeley Multimodal ISL Dataset** (`10.17632/2tj6c7pzfk.3`, CC BY 4.0) — English A–Z, 0–9, Marathi (copy RGB folder only).
- **Kaggle ISL — Prathum Arikeri** (`prathumarikeri/indian-sign-language-isl`, CC BY-SA 4.0) — A–Z and 1–9 (digit `0` excluded).

---

## 2. Exact Folder Layout (Inside `C:\SignSpeak\...`)

```text
data/
  raw/
    ISLAN/
      Images/        (or direct A/, B/, 0/ folders)
        A/  *.jpg
        B/  *.jpg
        0/  *.jpg
      Videos/
        J/  *.mp4
        Z/  *.mp4
    INCLUDE/
      Greetings/
        48. Hello/   *.mp4
        Thank You/   *.mp4
      Pronouns/
        I/           *.mp4
        You/         *.mp4
```

Optional signer/session CSV for strict signer-independent evaluation:
`data/raw/ISLAN/metadata.csv` or `data/raw/INCLUDE/metadata.csv`
```csv
filepath,signer_id,session_id,label
Images/A/img_001.jpg,signer_1,session_1,A
```

---

## 3. How Images & Videos Are Processed Together

| Sample Type | Saved Static Vector (`126`) | Saved Sequence (`20 × 126`) | `is_real_sequence` Flag |
| --- | --- | --- | --- |
| **ISLAN static image** | Extracted MediaPipe landmarks | Replicated fixed window | `False` |
| **ISLAN video (`J`, `Z`)** | Representative middle frame | **Real temporal sequence** | `True` |
| **INCLUDE word video** | Representative middle frame | **Real temporal sequence** | `True` |

Outputs written to `data/processed/`:
- `isl_static_landmarks.npz` (aligned 126-dim features + `sources` + `media_types` + `is_real_sequence`)
- `isl_sequence_landmarks.npz` (aligned `20×126` sequences + real video flag)
- `metadata.json` (per-source counts, per-class modality breakdown, skipped files)

---

## 4. Windows 11 Commands (For When You Are Ready)

```powershell
# 1. Scan both datasets & check for overlaps/corrupted files (no training yet)
python -B -m backend.scripts.prepare_dataset --scan-only

# 2. Extract landmarks from BOTH ISLAN and INCLUDE
python -B -m backend.scripts.prepare_dataset --max-per-class 200 --seq-len 20

# (Optional) Preprocess only one dataset
python -B -m backend.scripts.prepare_dataset --sources ISLAN
python -B -m backend.scripts.prepare_dataset --sources INCLUDE
```

---

## 5. Disclosure About Existing Images in `public/signs/alphabets/`

The 26 PNG files shipped with the original template (`A.png` to `Z.png`) are **one-handed American Sign Language (ASL)** images, **not** ISL. They are strictly excluded from model training.
