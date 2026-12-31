"""Model 3: Lightweight 1D-CNN sequence classifier using TensorFlow/Keras.

Designed for ordered MediaPipe hand-landmark frame sequences of shape
(sequence_length, 126), supporting dynamic signs (from video datasets) as well
as unified comparison on static datasets (flagged explicitly in metadata).
Tuned for CPU-only systems with 8 GB RAM.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from backend.config import MODELS_DIR, RANDOM_SEED, ensure_directories

CNN1D_MODEL_PATH = MODELS_DIR / "cnn1d_model.keras"
CNN1D_META_PATH = MODELS_DIR / "cnn1d_metadata.json"


def is_tensorflow_available() -> bool:
    """Return True if TensorFlow can be imported in the current environment."""
    try:
        import tensorflow  # type: ignore  # noqa: F401

        return True
    except ImportError:
        return False


def _require_tensorflow():
    try:
        import tensorflow as tf  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is not installed. The 1D-CNN model requires TensorFlow. "
            "Run: pip install tensorflow-cpu==2.16.2  (recommended for 8 GB RAM Windows 11)"
        ) from exc
    return tf


def build_cnn1d_model(sequence_length: int, num_features: int, num_classes: int):
    """Build a compact 1D-CNN architecture (<200K parameters) for 8 GB RAM."""
    tf = _require_tensorflow()
    tf.keras.utils.set_random_seed(RANDOM_SEED)

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(sequence_length, num_features)),
            tf.keras.layers.Conv1D(64, kernel_size=3, padding="same", activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling1D(pool_size=2),
            tf.keras.layers.Dropout(0.25),
            tf.keras.layers.Conv1D(128, kernel_size=3, padding="same", activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.GlobalAveragePooling1D(),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ],
        name="signspeak_lightweight_1d_cnn",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_cnn1d(
    X_train: np.ndarray,
    y_train: np.ndarray,
    classes: List[str],
    sequence_data_source: str = "video_sequences",
    epochs: int = 35,
    batch_size: int = 16,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    model_path: Path = CNN1D_MODEL_PATH,
    meta_path: Path = CNN1D_META_PATH,
):
    """Train, save, and return the lightweight 1D-CNN model artifact."""
    ensure_directories()
    tf = _require_tensorflow()

    if X_train.ndim != 3:
        raise ValueError(
            f"1D-CNN expects 3D input (N, T, F), got shape {X_train.shape}."
        )

    seq_len = int(X_train.shape[1])
    num_features = int(X_train.shape[2])
    num_classes = len(classes)

    model = build_cnn1d_model(seq_len, num_features, num_classes)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss" if X_val is not None else "loss",
            patience=6,
            restore_best_weights=True,
        )
    ]

    fit_kwargs: Dict[str, Any] = {
        "epochs": epochs,
        "batch_size": min(batch_size, max(4, len(X_train))),
        "verbose": 0,
        "callbacks": callbacks,
    }
    if X_val is not None and y_val is not None and len(X_val) > 0:
        fit_kwargs["validation_data"] = (X_val, y_val)

    history = model.fit(X_train, y_train, **fit_kwargs)
    model.save(model_path)

    meta = {
        "model_id": "cnn1d",
        "model_name": "1D-CNN Sequence Network",
        "framework": "tensorflow/keras",
        "input_type": "sequence_landmarks",
        "sequence_length": seq_len,
        "feature_dim": num_features,
        "classes": classes,
        "num_classes": num_classes,
        "epochs_completed": len(history.history.get("loss", [])),
        "sequence_data_source": sequence_data_source,
        "total_parameters": int(model.count_params()),
        "model_path": str(model_path),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return model, meta


def load_cnn1d(
    model_path: Path = CNN1D_MODEL_PATH,
    meta_path: Path = CNN1D_META_PATH,
) -> Tuple[Any, Dict[str, Any]]:
    """Load a previously trained Keras 1D-CNN model and its metadata."""
    if not model_path.exists():
        raise FileNotFoundError(f"Trained 1D-CNN model not found at {model_path}")
    tf = _require_tensorflow()
    model = tf.keras.models.load_model(model_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return model, meta


def predict_cnn1d(
    model: Any,
    sequence_array: np.ndarray,
    classes: List[str],
) -> Dict[str, Any]:
    """Run prediction on a single (T, 126) landmark sequence."""
    X = np.asarray(sequence_array, dtype=np.float32)
    if X.ndim == 2:
        X = np.expand_dims(X, axis=0)
    probs = model.predict(X, verbose=0)[0]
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
