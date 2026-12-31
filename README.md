# SignSync: A Real-Time Sign Recognition and Communication System Using Landmark-Based Machine Learning

Final-year engineering project for assisting people with hearing and speech impairments using **MediaPipe Hand Tracking**, **Indian Sign Language (ISL) Machine Learning Models (SVM, MLP, 1D-CNN)**, **Static Image Comparison (HOG + SVM vs. 2D-CNN)**, **FastAPI**, **React + TypeScript + Vite**, and **Web Speech Synthesis**.

> **Honest Note:** Raw and processed ISL image/video datasets (`data/raw/`, `data/processed/`) are excluded from Git due to their large size (~6.48 GB locally). Historical six-fold LOSO evaluation results are stored separately in `evaluation_results/`, and deployment live-comparison models are stored in `models/experiments/`. Accuracy, precision, recall, F1-score, and confusion matrix values come strictly from real evaluation runs.

---

## Key Features

- **Light Lavender & Soft Purple Dashboard** with 8 dedicated pages:
  1. **Home Dashboard** — Project overview, dataset status, model summary, quick navigation.
  2. **Live Sign Detection** — Real-time webcam tracking with MediaPipe (up to 2 hands, 21 landmarks/hand), live ML prediction or rule-based baseline, confidence display, no-hand detection handling, duplicate suppression, Start/Stop/Clear/Speak buttons.
  3. **Live Model Comparison** — Sends the same webcam frame independently to the trained **HOG + SVM** and **2D-CNN** models and displays predicted sign, estimated model probability, inference time, agreement/disagreement, live agreement rate, bounded history, and Text-to-Speech output.
  4. **Text to Speech** — Browser speech synthesis (`en-IN`, `ta-IN`, `hi-IN`) with Repeat, Clear, Speed, Pitch, and Voice controls + preserved Voice-to-Text for hearing users.
  5. **Model Comparison** — Actual SVM vs. MLP vs. 1D-CNN metrics table, Recharts bar charts, confusion matrices, and best-model highlight.
  6. **Dataset Information** — Verified ISL dataset registry (DOIs & CC licenses), local folder inspector, corrupted file detector, and one-click landmark preprocessing.
  7. **Model Management** — Model availability, file sizes, active model selection, and live background training progress/logs.
  8. **About Project** — Problem statement, objectives, architecture, methodology, algorithms, and future enhancements.
- **Preserved Legacy Features:** Original single-page view (`/legacy`), Voice-to-Text, and Supabase multilingual translation (`translate-text` for Tamil and Hindi with safe offline fallback).

---

## Project Structure

```text
├── backend/
│   ├── main.py                    # FastAPI REST API server
│   ├── config.py                  # Shared paths & landmark geometry constants
│   ├── dataset/
│   │   ├── registry.py            # Verified public ISL datasets (Mendeley, Kaggle, INCLUDE)
│   │   ├── manager.py             # Raw folder scanner, class counts, corrupted file checks
│   │   └── preprocessing.py       # MediaPipe 2-hand extraction & fixed-length sequences
│   ├── ml/
│   │   ├── preprocessing_utils.py # Shared normalization matching src/lib/landmarks.ts
│   │   ├── svm_model.py           # Model 1: SVM (RBF kernel, scikit-learn)
│   │   ├── mlp_model.py           # Model 2: MLP (128-64 ReLU, scikit-learn)
│   │   ├── cnn1d_model.py         # Model 3: 1D-CNN (TensorFlow/Keras)
│   │   └── trainer.py             # Leak-free split & real metrics evaluation
│   ├── scripts/
│   │   ├── prepare_dataset.py     # CLI: scan & extract landmarks
│   │   └── train_models.py        # CLI: train & evaluate models
│   └── tests/
│       └── test_pipeline.py       # Automated pytest suite
├── data/
│   ├── raw/                       # Place downloaded ISL dataset folders here
│   └── processed/                 # Generated .npz landmark files + metadata.json
├── models/                        # Saved trained models (.joblib / .keras)
├── evaluation_results/            # Generated real metrics.json
├── src/                           # React + TypeScript + Vite frontend
├── supabase/                      # Preserved Supabase edge functions
├── requirements.txt               # Python dependencies (Windows 11, 8 GB RAM CPU)
├── .env.example                   # Environment template
├── PROJECT_ANALYSIS.md            # Phase 1 inspection report
├── IMPLEMENTATION_PLAN.md         # Engineering plan
├── TODO.md                        # Task tracker
├── SYSTEM_ARCHITECTURE.md         # Architecture & shared normalization spec
├── DATASET_GUIDE.md               # Verified ISL download & setup instructions
├── MODEL_TRAINING_GUIDE.md        # Training & evaluation guide
└── API_DOCUMENTATION.md           # FastAPI endpoints reference
```

---

## Exact Windows 11 Setup & Run Commands

> **Windows Tip (`MAX_PATH`):** Because the extracted GitHub folder name is very long, if Windows shows `FileNotFoundError` for `__pycache__` or long-path errors when installing `tensorflow-cpu` / `node_modules`, either rename/move the project folder to a short path like `C:\SignSpeak`, or pass `-B` to Python (`python -B -m ...`).

Open **PowerShell** inside the project folder (`Real-Time-Sign-Language-To-Voice-For-People-With-Hearing-And-Speech-Impairments-main`).

### 1. Install Dependencies

**Frontend (Node.js 18+):**
```powershell
npm install
```

**Backend (Python 3.10+, recommended virtual environment):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
*(Optional: If TensorFlow is too heavy or slow to install on 8 GB RAM, you can skip `tensorflow-cpu`; SVM and MLP will still train and run completely.)*

### 2. Download and Prepare an ISL Dataset

See **[DATASET_GUIDE.md](DATASET_GUIDE.md)** for verified download links (Mendeley Multimodal ISL, Kaggle ISL by Prathum Arikeri, or AI4Bharat INCLUDE). Extract class folders under `data/raw/`, then run:

```powershell
.\.venv\Scripts\Activate.ps1
python -m backend.scripts.prepare_dataset --scan-only
python -m backend.scripts.prepare_dataset --max-per-class 200 --seq-len 20
```

### 3. Train the Machine Learning Models

```powershell
.\.venv\Scripts\Activate.ps1
python -m backend.scripts.train_models
```

### 4. Start the Backend (Terminal 1)

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
Backend API runs at `http://127.0.0.1:8000` (Swagger docs at `http://127.0.0.1:8000/docs`).

### 5. Start the Frontend (Terminal 2)

```powershell
npm run dev
```
Open **`http://localhost:8080`** in **Google Chrome** or **Microsoft Edge**.

### 6. Run Tests & Build Verification

```powershell
# Frontend type-check & production build
npx tsc --noEmit
npm run build

# Backend automated tests (uses temporary synthetic fixtures; leaves real metrics clean)
.\.venv\Scripts\Activate.ps1
pytest backend/tests/test_pipeline.py -v
```

---

## Important Disclosures

1. **Legacy Rule-Based Classifier:** The original `SignDetection.tsx` classifier used hand-coded finger-extension rules (not ML). It is preserved as an honest **Rule-Based Heuristic Baseline** (`src/lib/ruleBaseline.ts`).
2. **Existing Alphabet Images:** `public/signs/alphabets/A.png`–`Z.png` are **one-handed ASL** reference illustrations, **not** ISL signs. They are excluded from ISL model training.
3. **Current Scope:** Recognizes isolated signs/characters supported by the active trained model. Continuous full-sentence ISL grammar translation is listed as a future enhancement.
