"""Dedicated HOG + SVM classifier for static ISLAN image comparison.

Uses OpenCV's built-in `cv2.HOGDescriptor` (no extra dependencies required).
Strictly kept separate from the landmark-based `backend/ml/svm_model.py`.

Leakage guarantees:
- Feature scaling (`StandardScaler`) lives inside the scikit-learn `Pipeline`,
  so it is fitted ONLY on training data.
- Hyperparameter tuning uses `GroupKFold` strictly inside the training fold.
- No training or bulk feature extraction is executed upon import.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from backend.config import MODELS_DIR, RANDOM_SEED

HOG_SVM_MODEL_PATH = MODELS_DIR / "experiments" / "islan_hog_svm.joblib"
HOG_SVM_META_PATH = MODELS_DIR / "experiments" / "islan_hog_svm_metadata.json"


@dataclass(frozen=True)
class HOGConfig:
    """Deterministic OpenCV HOG feature-extraction settings (CPU-friendly)."""

    image_width: int = 64
    image_height: int = 64
    block_size: int = 16
    block_stride: int = 8
    cell_size: int = 8
    nbins: int = 9

    def descriptor_length(self) -> int:
        blocks_x = (self.image_width - self.block_size) // self.block_stride + 1
        blocks_y = (self.image_height - self.block_size) // self.block_stride + 1
        cells_per_block = (self.block_size // self.cell_size) ** 2
        return blocks_x * blocks_y * cells_per_block * self.nbins


def _create_hog_descriptor(config: HOGConfig):
    import cv2  # type: ignore

    return cv2.HOGDescriptor(
        _winSize=(config.image_width, config.image_height),
        _blockSize=(config.block_size, config.block_stride * 2)
        if config.block_size != config.block_stride * 2
        else (config.block_size, config.block_size),
        _blockStride=(config.block_stride, config.block_stride),
        _cellSize=(config.cell_size, config.cell_size),
        _nbins=config.nbins,
    )


def extract_hog_features(
    image: np.ndarray,
    config: HOGConfig = HOGConfig(),
) -> np.ndarray:
    """Extract a 1D float32 HOG feature vector from a single BGR/RGB/grayscale image.

    Does NOT modify the input image on disk or in-place.
    """
    import cv2  # type: ignore

    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Invalid or empty image provided to extract_hog_features.")

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif image.ndim == 2:
        gray = image
    else:
        raise ValueError(f"Expected 2D or 3D image array, got shape {image.shape}.")

    # Ensure uint8 range [0, 255] for OpenCV HOGDescriptor
    if gray.dtype != np.uint8:
        max_val = float(np.max(gray)) if gray.size > 0 else 1.0
        scaled = gray * 255.0 if max_val <= 1.0 else gray
        gray = np.clip(scaled, 0, 255).astype(np.uint8)

    resized = cv2.resize(
        gray,
        (config.image_width, config.image_height),
        interpolation=cv2.INTER_AREA,
    )
    hog = cv2.HOGDescriptor(
        (config.image_width, config.image_height),
        (config.block_size, config.block_size),
        (config.block_stride, config.block_stride),
        (config.cell_size, config.cell_size),
        config.nbins,
    )
    features = hog.compute(resized)
    if features is None or features.size == 0:
        raise RuntimeError("OpenCV HOGDescriptor returned empty features.")
    return features.reshape(-1).astype(np.float32)


def extract_hog_batch(
    images: Sequence[np.ndarray],
    config: HOGConfig = HOGConfig(),
) -> np.ndarray:
    """Extract HOG features for a list/sequence of in-memory images."""
    if not images:
        raise ValueError("Cannot extract HOG features from an empty image sequence.")
    return np.stack([extract_hog_features(img, config=config) for img in images], axis=0).astype(
        np.float32
    )


def build_hog_svm_pipeline(
    kernel: str = "rbf",
    C: float = 10.0,
    gamma: str | float = "scale",
    class_weight: Optional[str] = "balanced",
    probability: bool = True,
):
    """Build a StandardScaler + SVC pipeline (scaler always fitted on train split only)."""
    from sklearn.pipeline import Pipeline  # type: ignore
    from sklearn.preprocessing import StandardScaler  # type: ignore
    from sklearn.svm import SVC  # type: ignore

    if kernel not in {"linear", "rbf", "poly", "sigmoid"}:
        raise ValueError(f"Unsupported SVM kernel: '{kernel}'.")

    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "svm",
                SVC(
                    kernel=kernel,
                    C=C,
                    gamma=gamma,
                    probability=probability,
                    class_weight=class_weight,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )


def build_inner_cv_tuner(
    param_grid: Optional[Dict[str, List[Any]]] = None,
    n_splits: int = 3,
):
    """Return a GroupKFold-based GridSearchCV to tune SVM strictly on training data."""
    from sklearn.model_selection import GridSearchCV, GroupKFold  # type: ignore

    grid = param_grid or {
        "svm__kernel": ["linear", "rbf"],
        "svm__C": [1.0, 10.0],
        "svm__gamma": ["scale"],
    }
    return GridSearchCV(
        estimator=build_hog_svm_pipeline(),
        param_grid=grid,
        scoring="f1_macro",
        cv=GroupKFold(n_splits=n_splits),
        n_jobs=1,  # CPU-safe for 8 GB RAM
        refit=True,
    )


def train_hog_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    classes: List[str],
    *,
    kernel: str = "rbf",
    C: float = 10.0,
    gamma: str | float = "scale",
    train_groups: Optional[np.ndarray] = None,
    tune_hyperparameters: bool = False,
    hog_config: HOGConfig = HOGConfig(),
) -> Tuple[Any, Dict[str, Any]]:
    """Fit HOG+SVM strictly on training features (never pass test data here!)."""
    if X_train.ndim != 2 or len(X_train) == 0:
        raise ValueError(f"Expected 2D non-empty X_train, got shape {X_train.shape}.")
    if len(X_train) != len(y_train):
        raise ValueError("X_train and y_train lengths must match.")
    if len(classes) < 2:
        raise ValueError(f"Need at least 2 classes to train SVM, got {len(classes)}.")
    if len(np.unique(y_train)) < 2:
        raise ValueError("Training fold contains fewer than 2 distinct classes.")

    best_params: Dict[str, Any] = {"kernel": kernel, "C": C, "gamma": gamma}
    if tune_hyperparameters and train_groups is not None:
        unique_groups = len(set(np.asarray(train_groups).tolist()))
        if unique_groups >= 2:
            n_splits = min(3, unique_groups)
            tuner = build_inner_cv_tuner(n_splits=n_splits)
            tuner.fit(X_train, y_train, groups=train_groups)
            model = tuner.best_estimator_
            best_params = dict(tuner.best_params_)
        else:
            model = build_hog_svm_pipeline(kernel=kernel, C=C, gamma=gamma)
            model.fit(X_train, y_train)
    else:
        model = build_hog_svm_pipeline(kernel=kernel, C=C, gamma=gamma)
        model.fit(X_train, y_train)

    meta = {
        "model_name": "SVM (HOG Features)",
        "model_id": "hog_svm",
        "framework": "scikit-learn + OpenCV HOG",
        "feature_type": "hog_grayscale_image",
        "hog_config": asdict(hog_config),
        "feature_dim": int(X_train.shape[1]),
        "classes": list(classes),
        "num_classes": len(classes),
        "hyperparameters": best_params,
        "tuned_with_inner_cv": bool(tune_hyperparameters and train_groups is not None),
    }
    return model, meta


def predict_hog_svm(
    model: Any,
    X: np.ndarray,
    classes: List[str],
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Predict class indices (and probabilities when enabled) from HOG features."""
    if X.ndim == 1:
        X = X.reshape(1, -1)
    y_pred = np.asarray(model.predict(X), dtype=np.int32)
    probs = None
    if hasattr(model, "predict_proba"):
        probs = np.asarray(model.predict_proba(X), dtype=np.float32)
    if len(classes) == 0:
        raise ValueError("classes list cannot be empty.")
    return y_pred, probs


def save_hog_svm(
    model: Any,
    meta: Dict[str, Any],
    model_path: Path = HOG_SVM_MODEL_PATH,
    meta_path: Path = HOG_SVM_META_PATH,
) -> Tuple[Path, Path]:
    """Save trained HOG+SVM pipeline and JSON metadata."""
    import joblib  # type: ignore

    model_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    meta_payload = {**meta, "model_path": str(model_path)}
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    return model_path, meta_path


def load_hog_svm(
    model_path: Path = HOG_SVM_MODEL_PATH,
    meta_path: Path = HOG_SVM_META_PATH,
) -> Tuple[Any, Dict[str, Any]]:
    """Load saved HOG+SVM pipeline and JSON metadata."""
    import joblib  # type: ignore

    if not model_path.exists():
        raise FileNotFoundError(f"HOG+SVM model not found at {model_path}")
    model = joblib.load(model_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return model, meta
