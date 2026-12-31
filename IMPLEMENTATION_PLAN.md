# Implementation Plan — SignSpeak (ISL to Voice Translation System)

**Target Environment:** Windows 11, 8 GB RAM, CPU-only (lightweight ML architectures).  
**Goal:** Upgrade the existing rule-based SignSpeak app into a complete, honest, modular, final-year engineering project supporting real ISL datasets, MediaPipe landmark extraction, SVM/MLP/1D-CNN models, FastAPI backend, and a lavender-themed 7-page React frontend.

---

## Architecture Overview

```
React + TypeScript + Vite Frontend (Port 8080)
  ├── MediaPipe Hands (Browser, up to 2 hands, 21 landmarks each)
  ├── Pages: Home, Live Detection, Text-to-Speech, Model Comparison,
  │          Dataset Info, Model Management, About Project
  ├── Legacy Rule-Based Baseline (preserved, clearly labeled as non-ML)
  ├── Supabase Translation Integration (preserved with fallback)
  └── REST Client -> FastAPI Backend (Port 8000)
                        ├── Dataset Manager (scan, validate, inspect registry)
                        ├── Preprocessor (MediaPipe landmarks, normalization, sequences)
                        ├── ML Engine (SVM, MLP, 1D-CNN; train, evaluate, predict)
                        └── Artifact Store (models/, data/processed/, evaluation_results/)
```

---

## Phase-by-Phase Plan

### Phase 1: Project Inspection & Planning (Completed)
- Inspect directory tree, frontend, MediaPipe usage, rule-based logic, voice components, Supabase integration, and reference images.
- Create `PROJECT_ANALYSIS.md`, `IMPLEMENTATION_PLAN.md`, and `TODO.md`.

### Phase 2: Dataset Management & Preprocessing (`backend/dataset/`)
- Create `backend/dataset/registry.py` with **verified** publicly available ISL datasets (exact DOIs/URLs, CC licenses, scope, static vs. dynamic, ASL overlap warnings):
  1. **Mendeley Multimodal ISL Dataset** (`10.17632/2tj6c7pzfk.3`, CC BY 4.0) — English A–Z, Digits 0–9, Marathi characters.
  2. **Kaggle ISL Dataset by Prathum Arikeri** (`prathumarikeri/indian-sign-language-isl`, CC BY-SA 4.0) — A–Z, 1–9 (digit `0` excluded per author note).
  3. **INCLUDE by AI4Bharat (IIT Madras)** (Zenodo `4010759`, CC BY-SA 4.0) — Video-based dynamic ISL word-level dataset.
- Create `backend/dataset/manager.py`:
  - Scans `data/raw/` (images or videos organized by class folders, optional signer/session metadata CSV).
  - Lists classes, sample counts, image/video counts, signer/session IDs if present, missing/empty classes, and corrupted files.
  - Exposes structured status JSON indicating clearly whether a dataset is present or pending download.
- Create `backend/dataset/preprocessing.py`:
  - Shared, deterministic landmark normalization (wrist-relative translation + palm-scale invariance, 2-hand 126-dim feature vector = 2 × 21 × 3 with consistent left/right hand ordering).
  - Static image extraction via OpenCV + MediaPipe Hands.
  - Video extraction to fixed-length ordered sequences (e.g., `T = 20` frames × 126 features) for dynamic signs / 1D-CNN.
  - Saves reusable compressed `.npz` datasets + `metadata.json` in `data/processed/`.
  - Handles missing optional heavy dependencies (`mediapipe`, `cv2`, `tensorflow`) with clear error messages instead of crashing.
- Also provide a CLI script `backend/scripts/prepare_dataset.py` and an optional helper script to download public Zenodo/Mendeley metadata or guide manual placement.

### Phase 3 & 4: ML Models, Training & Evaluation (`backend/ml/`)
- Keep existing rule-based classifier in frontend as **Baseline (Non-ML Rule Heuristic)** — clearly labeled.
- Implement three separate lightweight ML models suitable for 8 GB RAM:
  1. **SVM** (`backend/ml/svm_model.py`): `StandardScaler` + `SVC(kernel='rbf', probability=True)` via `scikit-learn`. Saved as `.joblib`.
  2. **MLP** (`backend/ml/mlp_model.py`): `StandardScaler` + `MLPClassifier(hidden_layer_sizes=(128, 64), early_stopping=True)` via `scikit-learn`. Saved as `.joblib`.
  3. **1D-CNN** (`backend/ml/cnn1d_model.py`): Lightweight `Conv1D` + `BatchNormalization` + `MaxPooling1D` + `GlobalAveragePooling1D` + `Dense` via `TensorFlow/Keras` on ordered sequences `(T, 126)`. Saved as `.keras` (or `.h5` fallback). Uses small batch size (16/32) for 8 GB RAM.
- Implement `backend/ml/preprocessing_utils.py` matching the frontend TypeScript normalization math bit-for-bit (so live webcam predictions match training preprocessing!).
- Implement `backend/ml/trainer.py`:
  - Enforces **GroupShuffleSplit / GroupKFold** by `signer_id` or `recording_id` whenever metadata exists (no frames from the same video split across train & test!). Falls back to `StratifiedShuffleSplit` with an explicit warning when signer/session metadata is unavailable.
  - Same eligible dataset split shared across SVM, MLP, and 1D-CNN (for static data, 1D-CNN receives a consistent ordered single-frame/windowed sequence representation or runs on the video sequence dataset; clearly flagged in evaluation report!).
  - Computes **real** metrics on the held-out test set: Accuracy, Macro/Weighted Precision, Macro/Weighted Recall, Macro/Weighted F1-score, Confusion Matrix, Training Time (s), Average Prediction Time (ms/sample), Model File Size (KB/MB).
  - Never fabricates metrics; if no dataset exists, status is explicitly `"pending_dataset"`.
  - Saves `evaluation_results/metrics.json` and per-model metadata JSON.

### Phase 5: FastAPI Backend (`backend/main.py`)
- Single clean FastAPI backend (no duplicate servers) with CORS for `http://localhost:8080` and `http://127.0.0.1:8080`.
- Endpoints:
  - `GET /api/health` — Backend health, Python/library availability (scikit-learn, tensorflow, mediapipe, cv2).
  - `GET /api/dataset/registry` — Verified public ISL datasets with DOIs, URLs, licenses, caveats.
  - `GET /api/dataset/status` — Scans `data/raw/` and `data/processed/`, returns classes, counts, corrupted files, readiness.
  - `POST /api/dataset/preprocess` — Starts background preprocessing task.
  - `GET /api/models` — Lists SVM, MLP, 1D-CNN, and Rule-Based baseline with availability, file size, training status, metrics summary.
  - `POST /api/models/select` — Selects active trained model for inference.
  - `POST /api/models/train` — Triggers background training for one or all eligible models.
  - `GET /api/training/status` — Live training/preprocessing job status, progress, logs, errors.
  - `GET /api/evaluation` — Full real evaluation report, confusion matrices, best-model determination.
  - `POST /api/predict` — Single-frame landmark prediction (SVM/MLP) or frame-sequence prediction (1D-CNN).

### Phase 6: Frontend Redesign & Integration (`src/`)
- Update `src/index.css` to a crisp **light theme: white background with lavender & soft purple palette** (`#FFFFFF`, `#F6F3FF`, `#EDE9FE`, `#7C3AED` / `#8B5CF6`, high-contrast dark slate text for WCAG accessibility).
- Add shared navigation shell (`AppLayout.tsx`) with responsive sidebar/top navigation and backend connection badge.
- Add `src/lib/api.ts` (typed FastAPI client), `src/lib/landmarks.ts` (exact matching 2-hand landmark normalization + sequence buffer), and `src/lib/ruleBaseline.ts` (fixed, cleanly separated rule-based baseline preserving legacy functionality).
- Build all 7 pages via React Router:
  1. `/` — **Home Dashboard** (`DashboardPage.tsx`)
  2. `/detect` — **Live Sign Detection** (`LiveDetectionPage.tsx`) — up to 2 hands MediaPipe, sequence buffer, active model selector, confidence display, no-hand handling, de-duplication, Speak/Clear/Start/Stop, optional Tamil/Hindi translation via Supabase.
  3. `/tts` — **Text to Speech** (`TextToSpeechPage.tsx`) — enhanced TTS with Repeat, Clear, Voice selector, Speed/Pitch sliders + preserved `VoiceToText`.
  4. `/comparison` — **Model Comparison** (`ModelComparisonPage.tsx`) — SVM vs MLP vs 1D-CNN metrics table, Recharts bar charts, confusion matrices, honest pending state if untrained.
  5. `/dataset` — **Dataset Information** (`DatasetPage.tsx`) — verified ISL dataset cards, raw folder inspector, class distribution chart, corrupted file alerts, preprocess trigger, ASL reference image disclaimer.
  6. `/models` — **Model Management** (`ModelsPage.tsx`) — trained/missing status, active model switcher, training controls, live log/status polling.
  7. `/about` — **About Project** (`AboutPage.tsx`) — problem statement, objectives, tech stack, architecture, methodology, ML algorithms, limitations, future enhancements.

### Phase 7: Documentation & Dependencies
- Create/update: `requirements.txt`, `requirements-cnn.txt` (optional TF note or unified `requirements.txt`), `.env.example`, `SYSTEM_ARCHITECTURE.md`, `DATASET_GUIDE.md`, `MODEL_TRAINING_GUIDE.md`, `API_DOCUMENTATION.md`, `README.md`.

### Phase 8: Testing & Verification
- Install frontend dependencies (`npm install`) and run `npm run build` + `npx tsc --noEmit`.
- Create automated Python test suite (`backend/tests/test_pipeline.py`) verifying landmark normalization, dataset manager (empty + synthetic temp dataset), corrupted-file detection, SVM/MLP training/saving/loading/prediction, FastAPI endpoints via `TestClient` (without fabricating real ISL results—all test artifacts strictly in temp directories!).
- Install/verify required Python packages where permitted and run real tests, documenting clearly what passed and what depends on the user downloading an ISL dataset.
