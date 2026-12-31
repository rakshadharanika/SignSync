"""Model 2: Multi-Layer Perceptron (MLP) neural network using scikit-learn.

Lightweight feedforward network (128 -> 64 hidden units) with StandardScaler
and early stopping so it trains rapidly on CPU with 8 GB RAM.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from backend.config import MODELS_DIR, RANDOM_SEED, ensure_directories

MLP_MODEL_PATH = MODELS_DIR / "mlp_model.joblib"
MLP_META_PATH = MODELS_DIR / "mlp_metadata.json"


def _require_sklearn_and_joblib():
    try:
        import joblib  # type: ignore
        from sklearn.neural_network import MLPClassifier  # type: ignore
        from sklearn.pipeline import Pipeline  # type: ignore
        from sklearn.preprocessing import StandardScaler  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "scikit-learn and joblib are required for MLP. "
            "Run: pip install scikit-learn joblib"
        ) from exc
    return joblib, Pipeline, StandardScaler, MLPClassifier


def build_mlp_pipeline(can_early_stop: bool = True):
    """Construct the lightweight MLP pipeline."""
    _, Pipeline, StandardScaler, MLPClassifier = _require_sklearn_and_joblib()
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(128, 64),
                    activation="relu",
                    solver="adam",
                    alpha=1e-3,
                    batch_size="auto",
                    learning_rate_init=1e-3,
                    max_iter=200,
                    early_stopping=can_early_stop,
                    n_iter_no_change=12,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )


def train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    classes: List[str],
    model_path: Path = MLP_MODEL_PATH,
    meta_path: Path = MLP_META_PATH,
):
    """Train, save, and return the MLP model artifact."""
    ensure_directories()
    joblib, _, _, _ = _require_sklearn_and_joblib()

    # scikit-learn early_stopping requires at least 1 validation sample per class
    _, counts = np.unique(y_train, return_counts=True)
    can_early_stop = bool(len(y_train) >= 40 and np.all(counts >= 2))

    model = build_mlp_pipeline(can_early_stop=can_early_stop)
    model.fit(X_train, y_train)
    joblib.dump(model, model_path)

    meta = {
        "model_id": "mlp",
        "model_name": "MLP Neural Network (128-64)",
        "framework": "scikit-learn",
        "input_type": "static_landmarks_126",
        "feature_dim": int(X_train.shape[1]),
        "classes": classes,
        "num_classes": len(classes),
        "early_stopping_used": can_early_stop,
        "model_path": str(model_path),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return model, meta


def load_mlp(
    model_path: Path = MLP_MODEL_PATH,
    meta_path: Path = MLP_META_PATH,
) -> Tuple[Any, Dict[str, Any]]:
    """Load a previously trained MLP model and its metadata."""
    if not model_path.exists():
        raise FileNotFoundError(f"Trained MLP model not found at {model_path}")
    joblib, _, _, _ = _require_sklearn_and_joblib()
    model = joblib.load(model_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return model, meta


def predict_mlp(
    model: Any,
    feature_vector: np.ndarray,
    classes: List[str],
) -> Dict[str, Any]:
    """Run single-sample prediction using a trained MLP pipeline."""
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
