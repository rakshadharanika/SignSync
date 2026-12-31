# System Architecture — SignSpeak

This document explains how all parts of the **Real-Time Sign Language to Voice Translation System** work together in simple English.

---

## 1. High-Level Architecture Diagram

```text
+-------------------------------------------------------------------+
|               FRONTEND (React + TypeScript + Vite)                |
|                        http://localhost:8080                      |
|                                                                   |
|  - Home Dashboard          - Model Comparison (Recharts + Matrix) |
|  - Live Sign Detection     - Dataset Information                  |
|  - Text to Speech          - Model Management                     |
|  - About Project           - Legacy View (/legacy)                |
|                                                                   |
|  Browser MediaPipe Hands (up to 2 hands, 21 landmarks/hand)       |
|  Shared Normalization (src/lib/landmarks.ts -> 126 floats/frame)  |
|  Sequence Buffer (20 frames x 126 floats for 1D-CNN)              |
|  Rule-Based Baseline (src/lib/ruleBaseline.ts, non-ML fallback)   |
|  Web Speech API (Text-to-Speech en-IN / ta-IN / hi-IN)            |
+-------------------------------+-----------------------------------+
                                |
              REST JSON API     |     Optional Translation Edge Function
          (http://127.0.0.1:8000)     (Supabase translate-text)
                                v
+-------------------------------------------------------------------+
|               BACKEND (Python + FastAPI + Uvicorn)                |
|                      backend/main.py                              |
|                                                                   |
|  Dataset Module (backend/dataset/)                                |
|   - registry.py       (Verified ISL DOIs, licenses, caveats)      |
|   - manager.py        (Scan data/raw/, counts, corrupted files)   |
|   - preprocessing.py  (OpenCV + MediaPipe -> .npz landmarks)      |
|                                                                   |
|  ML Engine (backend/ml/)                                          |
|   - preprocessing_utils.py (Matches src/lib/landmarks.ts exactly) |
|   - svm_model.py           (scikit-learn RBF SVM -> .joblib)      |
|   - mlp_model.py           (scikit-learn MLP 128-64 -> .joblib)   |
|   - cnn1d_model.py         (Keras 1D-CNN -> .keras)               |
|   - trainer.py             (Leak-free split, real metrics)        |
+-------------------------------+-----------------------------------+
                                |
                                v
+-------------------------------------------------------------------+
|                     LOCAL ARTIFACT STORAGE                        |
|                                                                   |
|  data/raw/             Downloaded ISL images or videos            |
|  data/processed/       Compressed .npz landmarks + metadata.json  |
|  models/               Trained .joblib / .keras + active_model    |
|  evaluation_results/   Genuine metrics.json & confusion matrices  |
+-------------------------------------------------------------------+
```

---

## 2. Shared Feature Representation (Preventing Train/Live Mismatch)

Both the **Python preprocessing pipeline** (`backend/ml/preprocessing_utils.py`) and the **TypeScript browser detector** (`src/lib/landmarks.ts`) apply the **exact same math**:

1. Detect up to **2 hands** (essential for two-handed Indian Sign Language alphabets).
2. Each hand yields **21 landmarks**: `(x, y, z)`.
3. **Translation invariance:** Subtract the wrist coordinate `(x0, y0, z0)` from all 21 points so hand position on screen does not affect prediction.
4. **Scale invariance:** Divide all coordinates by the maximum Euclidean distance from the wrist so closer or farther hands produce the same scale.
5. **Deterministic slot layout (126 floats per frame):**
   - Indices `0..62` → Left hand (63 floats, zeros if absent).
   - Indices `63..125` → Right hand (63 floats, zeros if absent).
6. **Temporal sequences (for 1D-CNN):** Ordered matrix of shape `(20, 126)`. Longer videos are uniformly sampled to 20 frames; shorter clips are edge-padded by repeating the final valid frame.

---

## 3. Why This Architecture Fits an 8 GB RAM Laptop

- **Landmark vectors instead of raw RGB pixels:** Each frame is only **126 floating-point numbers (~0.5 KB)** instead of a `640×480×3` image (~900 KB).
- **Compact models:** SVM and MLP train in seconds and produce files well under a few MB. The 1D-CNN has fewer than 200K parameters and uses `tensorflow-cpu` with small batch sizes (`16`).
- **One clean backend:** FastAPI serves both inference and dataset/training management without duplicating servers.
- **Preserved Supabase helpers:** Existing `translate-text` edge function stays intact for Tamil and Hindi output with safe fallback to English if offline.
