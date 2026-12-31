# API Documentation — SignSpeak FastAPI Backend

**Default Base URL:** `http://127.0.0.1:8000`  
**Interactive Swagger Docs:** `http://127.0.0.1:8000/docs`

---

## Endpoints Summary

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Backend health, active model, installed ML library status |
| `GET` | `/api/dataset/registry` | Verified public ISL datasets, DOIs, licenses, ASL asset disclaimer |
| `GET` | `/api/dataset/status?validate=true` | Scan `data/raw/` & `data/processed/`, classes, counts, corrupted files |
| `POST` | `/api/dataset/preprocess` | Start background MediaPipe landmark extraction job |
| `GET` | `/api/models` | List SVM, MLP, 1D-CNN, and rule baseline with status & size |
| `POST` | `/api/models/select` | Persist active model (`svm`, `mlp`, `cnn1d`, or `rule_based`) |
| `POST` | `/api/models/train` | Start background training for selected models |
| `GET` | `/api/training/status` | Poll background job progress, status, errors, and logs |
| `GET` | `/api/evaluation` | Return real held-out test metrics, confusion matrices, best model |
| `POST` | `/api/predict` | Run real-time inference from landmarks, feature vector, or sequence |

---

## Example Requests

### 1. Health Check
```http
GET /api/health
```
Returns `status`, `active_model`, `dependencies` (`scikit_learn`, `tensorflow`, `opencv`, `mediapipe`, `pillow`), `feature_dim` (`126`), and `sequence_length` (`20`).

### 2. Select Active Model
```http
POST /api/models/select
Content-Type: application/json

{ "model_id": "svm" }
```
Returns `404` if the trained model file is missing.

### 3. Predict Sign (SVM / MLP)
```http
POST /api/predict
Content-Type: application/json

{
  "model_id": "svm",
  "feature_vector": [0.0, 0.0, ...]  // 126 floats
}
```
Alternatively, send `"hands": [[[x,y,z], ...]]` with optional `"handedness": ["Left", "Right"]`.

### 4. Predict Dynamic Sign (1D-CNN)
```http
POST /api/predict
Content-Type: application/json

{
  "model_id": "cnn1d",
  "sequence": [[...126 floats...], ...]  // 5 to 20 ordered frames
}
```

### 5. Start Training Job
```http
POST /api/models/train
Content-Type: application/json

{
  "models": ["svm", "mlp", "cnn1d"],
  "dataset_mode": "combined",
  "sources": ["ISLAN", "INCLUDE"],
  "cnn_epochs": 35,
  "test_size": 0.2
}
```
`dataset_mode` accepts `"combined"`, `"static_only"`, or `"dynamic_only"`. Returns `409 Conflict` if another preprocessing/training job is already running.

---

## Preserved Supabase Edge Functions

Located under `supabase/functions/`:
- `translate-text`: Translates detected English sign tokens to Tamil (`ta`) or Hindi (`hi`) using Lovable AI Gateway if configured, with a small fallback dictionary.
- `health`: Legacy health endpoint.
- `detect-sign`: Legacy rule-based edge function (kept for preservation, superseded by FastAPI ML endpoints).
