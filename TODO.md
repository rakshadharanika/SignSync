# TODO — SignSpeak Final-Year Engineering Project

Legend: `[x]` Done | `[~]` In Progress | `[ ]` Pending | `[!]` Blocked / Requires User Action

## Phase 1 — Inspect Existing Project
- [x] Inspect complete project directory structure and files
- [x] Read frontend (`package.json`, `App.tsx`, `Index.tsx`, `SignDetection.tsx`, `TextToVoice.tsx`, `TextToSpeechButton.tsx`, `VoiceToText.tsx`, `CameraPreview.tsx`, `Header.tsx`, `LanguageSelector.tsx`, `index.css`)
- [x] Read Supabase integration (`client.ts`, `types.ts`, `config.toml`, `detect-sign`, `translate-text`, `health`)
- [x] Verify `public/signs/alphabets/A.png` & `B.png` are ASL (one-handed), not ISL
- [x] Create `PROJECT_ANALYSIS.md`, `IMPLEMENTATION_PLAN.md`, and `TODO.md`

## Phase 2 — Dataset Management & Preprocessing
- [x] Record verified ISL datasets with DOIs and licenses in `backend/dataset/registry.py`
- [x] Build `backend/dataset/manager.py` (scan folders, classes, sample counts, corrupted files, metadata)
- [x] Build `backend/dataset/preprocessing.py` (MediaPipe 21 landmarks, 2-hand 126-dim normalization, fixed-length video sequences, `.npz` storage)
- [x] Build CLI helper `backend/scripts/prepare_dataset.py`
- [x] Create `data/raw/README.txt` placeholder

## Phase 3 & 4 — Machine Learning Models, Training & Evaluation
- [x] Create `backend/ml/preprocessing_utils.py` (shared deterministic normalization matching frontend)
- [x] Implement Model 1: SVM (`backend/ml/svm_model.py`, scikit-learn)
- [x] Implement Model 2: MLP (`backend/ml/mlp_model.py`, scikit-learn)
- [x] Implement Model 3: 1D-CNN (`backend/ml/cnn1d_model.py`, TensorFlow/Keras)
- [x] Build leak-free training & evaluation pipeline (`backend/ml/trainer.py`) with `models_dir` isolation
- [x] Save real metrics (accuracy, precision, recall, F1, confusion matrix, train time, predict time, model size)
- [x] Build CLI helper `backend/scripts/train_models.py`
- [x] Keep rule-based classifier cleanly isolated as Baseline (non-ML)

## Phase 5 — FastAPI Backend & Integration
- [x] Build `backend/main.py` with CORS, health, dataset, preprocessing, models, training, evaluation, prediction endpoints
- [x] Handle missing datasets, missing models, and missing optional ML packages cleanly

## Phase 6 — Frontend Redesign & 7 Pages (Light Lavender Theme)
- [x] Update `src/index.css` to light white + lavender/soft purple theme
- [x] Create `src/lib/api.ts`, `src/lib/landmarks.ts`, `src/lib/ruleBaseline.ts`
- [x] Fix `TextToSpeechButton.tsx` BCP-47 locale bug and enhance `TextToVoice.tsx`
- [x] Fix `SignDetection.tsx` overlapping `<video>` element and misleading text
- [x] Create `src/components/AppLayout.tsx` (responsive navigation sidebar/header)
- [x] Build all 7 pages (`DashboardPage`, `LiveDetectionPage`, `TextToSpeechPage`, `ModelComparisonPage`, `DatasetPage`, `ModelsPage`, `AboutPage`)
- [x] Update `src/App.tsx` routes and preserve legacy `/legacy` view, `VoiceToText`, and Supabase translation

## Phase 7 — Documentation & Dependencies
- [x] Create `requirements.txt` and `.env.example`
- [x] Create `SYSTEM_ARCHITECTURE.md`, `DATASET_GUIDE.md`, `MODEL_TRAINING_GUIDE.md`, `API_DOCUMENTATION.md`
- [x] Update `README.md` with accurate details and exact Windows 11 commands (including MAX_PATH tip)

## Phase 8 — Testing & Verification
- [x] Install frontend packages (`npm install` succeeded: 391 packages)
- [x] Run TypeScript check (`npx tsc --noEmit` exit 0) and production build (`npm run build` succeeded)
- [x] Install lightweight backend packages (`fastapi`, `scikit-learn`, `joblib`, `pillow`, `pytest`)
- [x] Fix `trainer.py` default-path leak caught during testing so tests never pollute `models/`
- [x] Smoke-test live FastAPI server startup (`GET /api/health` → HTTP 200)
- [x] Write and pass automated pytest suite (`backend/tests/test_pipeline.py`)

## Multi-Dataset Support Update (ISLAN + INCLUDE)
- [x] Add ISLAN (`10.17632/rc349j45m5.1`) to `backend/dataset/registry.py`
- [x] Upgrade `backend/dataset/manager.py` for multi-dataset scanning, nested folders (`INCLUDE/<Category>/<Word>/`, `ISLAN/Images|Videos/<Class>/`), label normalization (`"48. Hello"` -> `"Hello"`), and overlap warnings
- [x] Upgrade `backend/dataset/preprocessing.py` to preserve real video sequences alongside aligned static landmarks (`is_real_sequence`, `sources`, `media_types`)
- [x] Upgrade `backend/ml/trainer.py`, CLI scripts, and `backend/main.py` with `dataset_mode` (`combined`, `static_only`, `dynamic_only`) and optional `sources` filter
- [x] Update `src/lib/api.ts`, `DatasetPage.tsx`, `ModelComparisonPage.tsx`, and `ModelsPage.tsx`
- [x] Update `DATASET_GUIDE.md`, `MODEL_TRAINING_GUIDE.md`, and `API_DOCUMENTATION.md`
- [x] Expand and pass automated tests in `backend/tests/test_pipeline.py` (no fake results, no training started)

## User Action Required After Handoff
- [!] Install optional heavy packages for preprocessing & 1D-CNN: `pip install opencv-python mediapipe==0.10.21 tensorflow-cpu>=2.16.1,<2.18.0`
- [!] Download a verified public ISL dataset (see `DATASET_GUIDE.md`) and place it under `data/raw/`
- [!] Run `python -B -m backend.scripts.prepare_dataset` and `python -B -m backend.scripts.train_models` to generate real trained models and real ISL evaluation metrics
- [!] Perform interactive browser webcam & speech-synthesis verification on your Windows 11 machine (`npm run dev`)
