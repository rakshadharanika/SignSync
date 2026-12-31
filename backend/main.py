"""FastAPI backend for SignSpeak — Real-Time Sign Language to Voice System.

Provides APIs for:
- Health & dependency checks
- Verified ISL dataset registry & local folder scanning
- Background MediaPipe landmark preprocessing
- Model listing, active model selection, and background training
- Genuine evaluation results & confusion matrices
- Real-time single-frame (SVM/MLP) and sequence (1D-CNN) prediction

Start on Windows 11:
    uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
"""

from __future__ import annotations

import importlib.util
import json
import threading
import time
import traceback
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.config import (
    ACTIVE_MODEL_FILE,
    BASELINE_ID,
    FEATURES_PER_FRAME,
    MODEL_IDS,
    SEQUENCE_LENGTH,
    ensure_directories,
)
from backend.dataset.manager import get_full_dataset_status
from backend.dataset.preprocessing import preprocess_raw_dataset
from backend.dataset.registry import get_dataset_registry
from backend.ml.cnn1d_model import (
    CNN1D_META_PATH,
    CNN1D_MODEL_PATH,
    load_cnn1d,
    predict_cnn1d,
)
from backend.ml.mlp_model import MLP_META_PATH, MLP_MODEL_PATH, load_mlp, predict_mlp
from backend.ml.preprocessing_utils import (
    pack_hands_feature_vector,
    pad_or_resample_sequence,
    static_vector_to_sequence,
)
from backend.ml.svm_model import SVM_META_PATH, SVM_MODEL_PATH, load_svm, predict_svm
from backend.ml.trainer import load_evaluation_report, train_and_evaluate_models

ensure_directories()

app = FastAPI(
    title="SignSpeak ML API",
    description=(
        "Backend API for Real-Time Indian Sign Language (ISL) to Voice Translation. "
        "Supports dataset management, MediaPipe landmark preprocessing, SVM/MLP/1D-CNN "
        "training, evaluation metrics, and live landmark prediction."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8080",
        "http://127.0.0.1:8080",
        "http://localhost:8081",
        "http://127.0.0.1:8081",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# In-memory model cache & background job state (thread-safe)
# ---------------------------------------------------------------------------

_state_lock = threading.Lock()
_loaded_models: Dict[str, Dict[str, Any]] = {}

_job_state: Dict[str, Any] = {
    "status": "idle",  # idle | running | completed | failed
    "job_type": None,  # preprocess | train | None
    "progress": 0.0,
    "message": "Ready.",
    "started_at": None,
    "finished_at": None,
    "error": None,
    "logs": [],
}


def _package_available(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def _get_dependency_status() -> Dict[str, bool]:
    return {
        "numpy": _package_available("numpy"),
        "scikit_learn": _package_available("sklearn"),
        "joblib": _package_available("joblib"),
        "tensorflow": _package_available("tensorflow"),
        "opencv": _package_available("cv2"),
        "mediapipe": _package_available("mediapipe"),
        "pillow": _package_available("PIL"),
    }


def _model_paths(model_id: str):
    if model_id == "svm":
        return SVM_MODEL_PATH, SVM_META_PATH
    if model_id == "mlp":
        return MLP_MODEL_PATH, MLP_META_PATH
    if model_id == "cnn1d":
        return CNN1D_MODEL_PATH, CNN1D_META_PATH
    raise ValueError(f"Unknown model_id: {model_id}")


def _read_active_model_id() -> str:
    if ACTIVE_MODEL_FILE.exists():
        try:
            data = json.loads(ACTIVE_MODEL_FILE.read_text(encoding="utf-8"))
            selected = str(data.get("active_model", BASELINE_ID)).lower()
            if selected == BASELINE_ID:
                return BASELINE_ID
            if selected in MODEL_IDS:
                model_path, _ = _model_paths(selected)
                if model_path.exists():
                    return selected
        except Exception:
            pass

    # Default to first available trained model, otherwise rule_based baseline
    for mid in MODEL_IDS:
        model_path, _ = _model_paths(mid)
        if model_path.exists():
            return mid
    return BASELINE_ID


def _write_active_model_id(model_id: str) -> None:
    ACTIVE_MODEL_FILE.write_text(
        json.dumps(
            {
                "active_model": model_id,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def _get_or_load_model(model_id: str) -> Dict[str, Any]:
    if model_id not in MODEL_IDS:
        raise HTTPException(status_code=400, detail=f"Unsupported model_id '{model_id}'.")

    model_path, meta_path = _model_paths(model_id)
    if not model_path.exists():
        raise HTTPException(
            status_code=404,
            detail=(
                f"Trained model file for '{model_id}' is missing ({model_path.name}). "
                "Train the model first from Model Management or using train_models.py."
            ),
        )

    mtime = model_path.stat().st_mtime
    with _state_lock:
        cached = _loaded_models.get(model_id)
        if cached and cached.get("mtime") == mtime:
            return cached

    try:
        if model_id == "svm":
            model, meta = load_svm(model_path, meta_path)
        elif model_id == "mlp":
            model, meta = load_mlp(model_path, meta_path)
        else:
            model, meta = load_cnn1d(model_path, meta_path)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Failed to load model '{model_id}': {exc}"
        ) from exc

    entry = {
        "model": model,
        "meta": meta,
        "classes": [str(c) for c in meta.get("classes", [])],
        "mtime": mtime,
    }
    with _state_lock:
        _loaded_models[model_id] = entry
    return entry


def _update_job(
    *,
    status: Optional[str] = None,
    job_type: Optional[str] = None,
    progress: Optional[float] = None,
    message: Optional[str] = None,
    error: Optional[str] = None,
    append_log: Optional[str] = None,
    finished: bool = False,
) -> None:
    with _state_lock:
        if status is not None:
            _job_state["status"] = status
        if job_type is not None:
            _job_state["job_type"] = job_type
        if progress is not None:
            _job_state["progress"] = float(progress)
        if message is not None:
            _job_state["message"] = message
        if error is not None:
            _job_state["error"] = error
        if append_log is not None:
            ts = datetime.now().strftime("%H:%M:%S")
            _job_state["logs"].append(f"[{ts}] {append_log}")
            if len(_job_state["logs"]) > 200:
                _job_state["logs"] = _job_state["logs"][-200:]
        if finished:
            _job_state["finished_at"] = datetime.now(timezone.utc).isoformat()


def _start_background_job(job_type: str, target_fn) -> None:
    with _state_lock:
        if _job_state["status"] == "running":
            raise HTTPException(
                status_code=409,
                detail=f"Another job ({_job_state['job_type']}) is already running.",
            )
        _job_state.update(
            {
                "status": "running",
                "job_type": job_type,
                "progress": 0.0,
                "message": f"Starting {job_type}...",
                "started_at": datetime.now(timezone.utc).isoformat(),
                "finished_at": None,
                "error": None,
                "logs": [f"[{datetime.now().strftime('%H:%M:%S')}] Started {job_type} job."],
            }
        )

    def runner():
        try:
            target_fn()
            _update_job(
                status="completed",
                progress=100.0,
                message=f"{job_type.capitalize()} completed successfully.",
                append_log=f"{job_type.capitalize()} completed successfully.",
                finished=True,
            )
        except Exception as exc:
            _update_job(
                status="failed",
                message=f"{job_type.capitalize()} failed: {exc}",
                error=str(exc),
                append_log=f"ERROR: {exc}\n{traceback.format_exc(limit=3)}",
                finished=True,
            )

    thread = threading.Thread(target=runner, daemon=True)
    thread.start()


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------


class SelectModelRequest(BaseModel):
    model_id: str = Field(..., description="One of: svm, mlp, cnn1d, rule_based")


class PreprocessRequest(BaseModel):
    sequence_length: int = Field(default=SEQUENCE_LENGTH, ge=5, le=60)
    max_samples_per_class: Optional[int] = Field(default=None, ge=5, le=5000)
    min_detection_confidence: float = Field(default=0.5, ge=0.1, le=0.95)
    sources: Optional[List[str]] = Field(
        default=None,
        description="Optional list of dataset folders (e.g. ['ISLAN', 'INCLUDE']).",
    )


class TrainRequest(BaseModel):
    models: List[str] = Field(default_factory=lambda: list(MODEL_IDS))
    dataset_mode: str = Field(
        default="combined",
        description="One of: combined, static_only, dynamic_only.",
    )
    sources: Optional[List[str]] = Field(
        default=None,
        description="Optional source filter (e.g. ['ISLAN', 'INCLUDE']).",
    )
    cnn_epochs: int = Field(default=35, ge=1, le=200)
    test_size: float = Field(default=0.2, ge=0.1, le=0.4)


class PredictRequest(BaseModel):
    model_id: Optional[str] = Field(default=None, description="Defaults to active model.")
    hands: Optional[List[List[List[float]]]] = Field(
        default=None, description="List of 1 or 2 hands, each 21 x [x,y,z]."
    )
    handedness: Optional[List[str]] = Field(
        default=None, description="Optional ['Left', 'Right'] labels matching hands."
    )
    landmarks: Optional[List[List[float]]] = Field(
        default=None, description="Legacy single-hand 21 x [x,y,z] format."
    )
    feature_vector: Optional[List[float]] = Field(
        default=None, description="Pre-normalized 126-float vector."
    )
    sequence: Optional[List[List[float]]] = Field(
        default=None, description="Ordered sequence of 126-float vectors for 1D-CNN."
    )


class LiveComparisonPredictRequest(BaseModel):
    image: str = Field(
        ...,
        description="Base64-encoded image string or data URL (e.g. data:image/jpeg;base64,...).",
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    deps = _get_dependency_status()
    active_model = _read_active_model_id()
    return {
        "status": "healthy",
        "service": "SignSpeak ML API",
        "version": "2.0.0",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "active_model": active_model,
        "dependencies": deps,
        "feature_dim": FEATURES_PER_FRAME,
        "sequence_length": SEQUENCE_LENGTH,
    }


@app.get("/api/dataset/registry")
def dataset_registry() -> Dict[str, Any]:
    return get_dataset_registry()


@app.get("/api/dataset/status")
def dataset_status(validate: bool = Query(default=True)) -> Dict[str, Any]:
    return get_full_dataset_status(validate_files=validate)


@app.post("/api/dataset/preprocess")
def start_preprocessing(req: PreprocessRequest) -> Dict[str, Any]:
    def task():
        preprocess_raw_dataset(
            sequence_length=req.sequence_length,
            max_samples_per_class=req.max_samples_per_class,
            sources_filter=req.sources,
            min_detection_confidence=req.min_detection_confidence,
            progress_callback=lambda pct, msg: _update_job(
                progress=pct, message=msg, append_log=msg
            ),
        )

    _start_background_job("preprocess", task)
    return {"accepted": True, "job_type": "preprocess", "message": "Preprocessing started."}


@app.get("/api/models")
def list_models() -> Dict[str, Any]:
    eval_report = load_evaluation_report()
    eval_models = eval_report.get("models") or {}
    deps = _get_dependency_status()
    active_model = _read_active_model_id()

    catalog = [
        {
            "model_id": "svm",
            "model_name": "SVM (RBF Kernel)",
            "framework": "scikit-learn",
            "input_type": "static_landmarks_126",
            "description": "Support Vector Machine with StandardScaler and RBF kernel. Fast, lightweight, strong on normalized landmark features.",
            "dependency_ready": deps["scikit_learn"] and deps["joblib"],
            "is_ml": True,
        },
        {
            "model_id": "mlp",
            "model_name": "MLP Neural Network (128-64)",
            "framework": "scikit-learn",
            "input_type": "static_landmarks_126",
            "description": "Two-layer feedforward neural network (128 → 64 ReLU units) with Adam optimizer and early stopping.",
            "dependency_ready": deps["scikit_learn"] and deps["joblib"],
            "is_ml": True,
        },
        {
            "model_id": "cnn1d",
            "model_name": "1D-CNN Sequence Network",
            "framework": "tensorflow/keras",
            "input_type": "sequence_landmarks",
            "description": "Lightweight 1D Convolutional Neural Network processing ordered frame sequences (T=20 × 126) for dynamic sign recognition.",
            "dependency_ready": deps["tensorflow"],
            "is_ml": True,
        },
    ]

    result: List[Dict[str, Any]] = []
    for item in catalog:
        mid = item["model_id"]
        model_path, meta_path = _model_paths(mid)
        exists = model_path.exists()
        meta: Dict[str, Any] = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                meta = {}
        eval_entry = eval_models.get(mid) or {}

        status = "missing"
        if exists:
            status = "trained"
        elif eval_entry.get("status") == "dependency_missing" or not item["dependency_ready"]:
            status = "dependency_missing"

        result.append(
            {
                **item,
                "status": status,
                "file_exists": exists,
                "file_size_kb": round(model_path.stat().st_size / 1024, 2) if exists else 0.0,
                "classes": meta.get("classes", []),
                "num_classes": meta.get("num_classes", 0),
                "sequence_length": meta.get("sequence_length"),
                "sequence_data_source": meta.get("sequence_data_source"),
                "trained_at": eval_entry.get("trained_at"),
                "metrics": eval_entry.get("metrics"),
                "error": eval_entry.get("error"),
                "is_active": active_model == mid,
            }
        )

    # Always include the preserved rule-based heuristic baseline (honestly labeled!)
    result.append(
        {
            "model_id": BASELINE_ID,
            "model_name": "Rule-Based Heuristic (Baseline)",
            "framework": "TypeScript (browser)",
            "input_type": "single_hand_rules",
            "description": "Original geometric finger-extension rules preserved as a non-ML baseline. NOT a trained machine learning model.",
            "dependency_ready": True,
            "is_ml": False,
            "status": "baseline_ready",
            "file_exists": True,
            "file_size_kb": 0.0,
            "classes": ["1", "2", "3", "4", "Hello", "YES", "NO", "OK", "I LOVE YOU", "L", "Y"],
            "num_classes": 11,
            "sequence_length": None,
            "sequence_data_source": None,
            "trained_at": None,
            "metrics": None,
            "error": None,
            "is_active": active_model == BASELINE_ID,
        }
    )

    return {
        "active_model": active_model,
        "best_model": eval_report.get("best_model"),
        "models": result,
    }


@app.post("/api/models/select")
def select_model(req: SelectModelRequest) -> Dict[str, Any]:
    target = req.model_id.strip().lower()
    if target == BASELINE_ID:
        _write_active_model_id(BASELINE_ID)
        return {
            "active_model": BASELINE_ID,
            "message": "Selected Rule-Based Heuristic (non-ML baseline).",
        }

    if target not in MODEL_IDS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid model_id '{target}'. Allowed: {list(MODEL_IDS) + [BASELINE_ID]}",
        )

    model_path, _ = _model_paths(target)
    if not model_path.exists():
        raise HTTPException(
            status_code=404,
            detail=(
                f"Cannot select '{target}': trained model file not found. "
                "Train this model first."
            ),
        )

    # Validate loadability immediately
    _get_or_load_model(target)
    _write_active_model_id(target)
    return {
        "active_model": target,
        "message": f"Active model set to {target.upper()}.",
    }


@app.post("/api/models/train")
def start_training(req: TrainRequest) -> Dict[str, Any]:
    requested = [m.strip().lower() for m in req.models if m.strip().lower() in MODEL_IDS]
    if not requested:
        raise HTTPException(
            status_code=400,
            detail=f"No valid models specified. Choose from: {list(MODEL_IDS)}",
        )

    def task():
        report = train_and_evaluate_models(
            selected_models=requested,
            dataset_mode=req.dataset_mode,
            sources_filter=req.sources,
            cnn_epochs=req.cnn_epochs,
            test_size=req.test_size,
            progress_callback=lambda pct, msg: _update_job(
                progress=pct, message=msg, append_log=msg
            ),
        )
        # Invalidate model cache so newly trained weights are picked up immediately
        with _state_lock:
            for mid in requested:
                _loaded_models.pop(mid, None)
        if report.get("best_model"):
            _write_active_model_id(report["best_model"])

    _start_background_job("train", task)
    return {
        "accepted": True,
        "job_type": "train",
        "models": requested,
        "message": f"Training started for: {', '.join(requested)}",
    }


@app.get("/api/training/status")
def training_status() -> Dict[str, Any]:
    with _state_lock:
        return dict(_job_state)


@app.get("/api/evaluation")
def evaluation_results() -> Dict[str, Any]:
    return load_evaluation_report()


@app.get("/api/experiments/svm-vs-2dcnn")
def static_comparison_results() -> Dict[str, Any]:
    """Read-only endpoint for ISLAN static HOG+SVM vs 2D-CNN comparison results.

    Returns `status='not_available'` with `message='Evaluation not available yet'`
    until real evaluation has been executed.
    """
    from backend.experiments.evaluator import load_comparison_results

    return load_comparison_results()


@app.get("/api/live-comparison/status")
def live_comparison_status(attempt_load: bool = Query(default=True)) -> Dict[str, Any]:
    """Check availability and preprocessing metadata for HOG+SVM and 2D-CNN live models."""
    from backend.experiments.live_comparison import live_comparison_service

    return live_comparison_service.get_status(attempt_load=attempt_load)


@app.post("/api/live-comparison/load")
def live_comparison_load() -> Dict[str, Any]:
    """Explicitly load (or reload) both HOG+SVM and 2D-CNN models into memory once."""
    from backend.experiments.live_comparison import live_comparison_service

    live_comparison_service.ensure_loaded(force_reload=True)
    return live_comparison_service.get_status(attempt_load=False)


@app.post("/api/live-comparison/predict")
def live_comparison_predict(req: LiveComparisonPredictRequest) -> Dict[str, Any]:
    """Run HOG+SVM and 2D-CNN independently on the exact same camera frame."""
    from backend.experiments.live_comparison import (
        decode_base64_image,
        live_comparison_service,
    )

    try:
        frame_bgr = decode_base64_image(req.image)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        return live_comparison_service.predict_frame(frame_bgr)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/predict")
def predict_sign(req: PredictRequest) -> Dict[str, Any]:
    model_id = (req.model_id or _read_active_model_id()).strip().lower()
    if model_id == BASELINE_ID:
        raise HTTPException(
            status_code=400,
            detail="Rule-based baseline runs directly in the browser. Select a trained ML model (svm, mlp, cnn1d) for backend inference.",
        )

    entry = _get_or_load_model(model_id)
    model = entry["model"]
    classes = entry["classes"]
    meta = entry["meta"]

    t0 = time.perf_counter()

    if model_id in ("svm", "mlp"):
        if req.feature_vector is not None:
            if len(req.feature_vector) != FEATURES_PER_FRAME:
                raise HTTPException(
                    status_code=400,
                    detail=f"feature_vector must have length {FEATURES_PER_FRAME}, got {len(req.feature_vector)}.",
                )
            vec = np.asarray(req.feature_vector, dtype=np.float32)
        elif req.hands is not None:
            vec = pack_hands_feature_vector(req.hands, req.handedness)
        elif req.landmarks is not None:
            vec = pack_hands_feature_vector([req.landmarks], req.handedness)
        else:
            raise HTTPException(
                status_code=400,
                detail="Provide 'feature_vector', 'hands', or 'landmarks' for SVM/MLP prediction.",
            )

        if float(np.max(np.abs(vec))) < 1e-6:
            return {
                "detected": False,
                "model_id": model_id,
                "label": None,
                "confidence": 0.0,
                "message": "No valid hand landmarks provided.",
            }

        pred = predict_svm(model, vec, classes) if model_id == "svm" else predict_mlp(model, vec, classes)

    else:  # cnn1d
        seq_len = int(meta.get("sequence_length", SEQUENCE_LENGTH))
        if req.sequence is not None and len(req.sequence) > 0:
            seq_arr = pad_or_resample_sequence(
                [np.asarray(frame, dtype=np.float32) for frame in req.sequence],
                target_length=seq_len,
            )
        elif req.feature_vector is not None and len(req.feature_vector) == FEATURES_PER_FRAME:
            seq_arr = static_vector_to_sequence(
                np.asarray(req.feature_vector, dtype=np.float32), target_length=seq_len
            )
        elif req.hands is not None:
            vec = pack_hands_feature_vector(req.hands, req.handedness)
            seq_arr = static_vector_to_sequence(vec, target_length=seq_len)
        elif req.landmarks is not None:
            vec = pack_hands_feature_vector([req.landmarks], req.handedness)
            seq_arr = static_vector_to_sequence(vec, target_length=seq_len)
        else:
            raise HTTPException(
                status_code=400,
                detail="Provide 'sequence' (or single-frame 'hands'/'feature_vector') for 1D-CNN prediction.",
            )

        if float(np.max(np.abs(seq_arr))) < 1e-6:
            return {
                "detected": False,
                "model_id": model_id,
                "label": None,
                "confidence": 0.0,
                "message": "No valid hand landmarks in sequence.",
            }

        pred = predict_cnn1d(model, seq_arr, classes)

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "detected": True,
        "model_id": model_id,
        "model_name": meta.get("model_name", model_id.upper()),
        "label": pred["label"],
        "confidence": pred["confidence"],
        "top_predictions": pred["top_predictions"],
        "latency_ms": latency_ms,
        "supported_classes": classes,
    }
