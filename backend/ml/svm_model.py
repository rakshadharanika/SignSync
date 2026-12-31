"""Model 1: Support Vector Machine (SVM) classifier using scikit-learn.

Uses a StandardScaler + RBF-kernel SVC with probability calibration.
Lightweight and fast on CPU with 8 GB RAM for 126-dim hand landmark vectors.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from backend.config import MODELS_DIR, RANDOM_SEED, ensure_directories

SVM_MODEL_PATH = MODELS_DIR / "svm_model.joblib"
SVM_META_PATH = MODELS_DIR / "svm_metadata.json"


def _require_sklearn_and_joblib():
    try:
        import joblib  # type: ignore
        from sklearn.pipeline import Pipeline  # type: ignore
        from sklearn.preprocessing import StandardScaler  # type: ignore
        from sklearn.svm import SVC  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "scikit-learn and joblib are required for SVM. "
            "Run: pip install scikit-learn joblib"
        ) from exc
    return joblib, Pipeline, StandardScaler, SVC


def build_svm_pipeline(C: float = 10.0, gamma: str = "scale"):
    """Construct the lightweight SVM pipeline."""
    _, Pipeline, StandardScaler, SVC = _require_sklearn_and_joblib()
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "svm",
                SVC(
                    kernel="rbf",
                    C=C,
                    gamma=gamma,
                    probability=True,
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )


def train_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    classes: List[str],
    model_path: Path = SVM_MODEL_PATH,
    meta_path: Path = SVM_META_PATH,
):
    """Train, save, and return the SVM model artifact."""
    ensure_directories()
    joblib, _, _, _ = _require_sklearn_and_joblib()
    model = build_svm_pipeline()
    model.fit(X_train, y_train)
    joblib.dump(model, model_path)

    meta = {
        "model_id": "svm",
        "model_name": "SVM (RBF Kernel)",
        "framework": "scikit-learn",
        "input_type": "static_landmarks_126",
        "feature_dim": int(X_train.shape[1]),
        "classes": classes,
        "num_classes": len(classes),
        "model_path": str(model_path),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return model, meta


def load_svm(
    model_path: Path = SVM_MODEL_PATH,
    meta_path: Path = SVM_META_PATH,
) -> Tuple[Any, Dict[str, Any]]:
    """Load a previously trained SVM model and its metadata."""
    if not model_path.exists():
        raise FileNotFoundError(f"Trained SVM model not found at {model_path}")
    joblib, _, _, _ = _require_sklearn_and_joblib()
    model = joblib.load(model_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return model, meta


def predict_svm(
    model: Any,
    feature_vector: np.ndarray,
    classes: List[str],
) -> Dict[str, Any]:
    """Run single-sample prediction using a trained SVM pipeline."""
    X = np.asarray(feature_vector, dtype=np.float32).reshape(1, -1)
    probs = model.predict_proba(X)[0]
    best_idx = int(np.argmax(probs))
    confidence = float(probs[best_idx])
    label = classes[best_idx] if best_idx < len(classes) else str(best_idx)

    top_indices = np.argsort(probs)[::-1][:3]
    top_k = [
        {
            "label": classes[int(i)] if int(i) < len(classes) else str(int(i)),
            "confidence": round(float(probs[int(i)]), 4),
        }
        for i in top_indices
    ]
    return {
        "label": label,
        "confidence": round(confidence, 4),
        "top_predictions": top_k,
    }
