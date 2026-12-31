"""Dedicated lightweight 2D-CNN for static ISLAN image comparison (TensorFlow CPU).

Tuned for Windows 11, 8 GB RAM, CPU-only systems.
Strictly separate from `backend/ml/cnn1d_model.py` (the INCLUDE video 1D-CNN),
which remains completely untouched.

Design choices:
- Input: static RGB images resized to `(96, 96, 3)` normalized to `[0, 1]`.
- Training-only augmentation (gentle rotation, zoom, translation, contrast;
  NO horizontal flip because handedness changes sign meaning!).
- Compact Conv2D blocks + BatchNorm + ReLU + MaxPooling + GlobalAveragePooling
  + Dropout (keeps parameter count low and avoids overfitting on small datasets).
- No training is executed on import.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from backend.config import MODELS_DIR, RANDOM_SEED

CNN2D_MODEL_PATH = MODELS_DIR / "experiments" / "islan_cnn2d.keras"
CNN2D_META_PATH = MODELS_DIR / "experiments" / "islan_cnn2d_metadata.json"


@dataclass(frozen=True)
class CNN2DConfig:
    """CPU-friendly hyperparameters for the static 2D-CNN (Stage 2 stabilized)."""

    image_height: int = 96
    image_width: int = 96
    channels: int = 3
    learning_rate: float = 1e-3
    batch_size: int = 16
    epochs: int = 60
    early_stopping_patience: int = 12
    dropout_conv: float = 0.10
    dropout_head: float = 0.20
    bn_momentum: float = 0.85
    spatial_pooling: str = "flatten_6x6x64"
    use_augmentation: bool = True

    @property
    def input_shape(self) -> Tuple[int, int, int]:
        return (self.image_height, self.image_width, self.channels)


def _require_tensorflow():
    try:
        import tensorflow as tf  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is required for the 2D-CNN model. "
            "Verify your environment has tensorflow-cpu==2.16.1 installed."
        ) from exc
    return tf


def is_tensorflow_available() -> bool:
    """Return True if TensorFlow can be imported."""
    try:
        import tensorflow  # type: ignore  # noqa: F401

        return True
    except ImportError:
        return False


def build_training_augmentation(tf_module: Any):
    """Build gentle, handedness-safe data augmentation active ONLY during training.

    Stage 2 tuned gently so a small 60-class scratch CNN (~4 imgs/class) can converge.
    NOTE: Horizontal flipping is intentionally excluded because flipping left/right
    handshapes can alter sign language meaning.
    """
    return tf_module.keras.Sequential(
        [
            tf_module.keras.layers.RandomRotation(factor=0.03),
            tf_module.keras.layers.RandomZoom(height_factor=0.05, width_factor=0.05),
            tf_module.keras.layers.RandomTranslation(height_factor=0.03, width_factor=0.03),
            tf_module.keras.layers.RandomContrast(factor=0.05),
        ],
        name="training_only_augmentation",
    )


def build_cnn2d_model(
    num_classes: int,
    config: CNN2DConfig = CNN2DConfig(),
):
    """Build a compact 2D-CNN preserving a 6×6 spatial grid for static RGB sign images.

    Stage 2 changes vs baseline run1:
    - Replaced `GlobalAveragePooling2D` with `MaxPooling2D` -> `Flatten` (6×6×64)
      so finger spatial positions are preserved instead of averaged away.
    - Lowered `BatchNormalization` momentum (0.99 -> 0.85) so moving stats adapt
      during small-batch CPU runs (~15 batches/epoch).
    - Kept gentle regularization (`dropout_conv=0.10`, `dropout_head=0.20`) without
      over-regularizing ~4 training images/class.
    - Parameter count for 60 classes stays lightweight (~175k params < 200k).
    """
    if num_classes < 2:
        raise ValueError(f"2D-CNN requires at least 2 classes, got {num_classes}.")

    tf = _require_tensorflow()
    tf.keras.utils.set_random_seed(RANDOM_SEED)

    layers: List[Any] = [
        tf.keras.layers.Input(shape=config.input_shape, name="rgb_image"),
    ]
    if config.use_augmentation:
        # Keras Random* preprocessing layers automatically act ONLY when training=True
        layers.append(build_training_augmentation(tf))

    layers.extend(
        [
            tf.keras.layers.Conv2D(16, kernel_size=3, padding="same", activation="relu"),
            tf.keras.layers.BatchNormalization(momentum=config.bn_momentum),
            tf.keras.layers.MaxPooling2D(pool_size=2),  # 48x48
            tf.keras.layers.Conv2D(32, kernel_size=3, padding="same", activation="relu"),
            tf.keras.layers.BatchNormalization(momentum=config.bn_momentum),
            tf.keras.layers.MaxPooling2D(pool_size=2),  # 24x24
            tf.keras.layers.Dropout(config.dropout_conv),
            tf.keras.layers.Conv2D(64, kernel_size=3, padding="same", activation="relu"),
            tf.keras.layers.BatchNormalization(momentum=config.bn_momentum),
            tf.keras.layers.MaxPooling2D(pool_size=2),  # 12x12
            tf.keras.layers.MaxPooling2D(pool_size=2),  # 6x6
            tf.keras.layers.Flatten(),  # 2304 spatial features
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(config.dropout_head),
            tf.keras.layers.Dense(num_classes, activation="softmax", name="class_probs"),
        ]
    )

    model = tf.keras.Sequential(layers, name="signspeak_lightweight_2d_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def normalize_rgb_images(
    images: np.ndarray,
    config: CNN2DConfig = CNN2DConfig(),
) -> np.ndarray:
    """Resize (in memory) and scale RGB images to float32 [0.0, 1.0]."""
    import cv2  # type: ignore

    arr = np.asarray(images)
    if arr.ndim != 4 or arr.shape[-1] != config.channels:
        raise ValueError(
            f"Expected 4D RGB image batch (N, H, W, {config.channels}), got shape {arr.shape}."
        )
    out = np.empty((arr.shape[0], config.image_height, config.image_width, config.channels), dtype=np.float32)
    for i in range(arr.shape[0]):
        img = arr[i]
        if img.shape[0] != config.image_height or img.shape[1] != config.image_width:
            img = cv2.resize(
                img,
                (config.image_width, config.image_height),
                interpolation=cv2.INTER_AREA,
            )
        img_f = img.astype(np.float32)
        if float(np.max(img_f)) > 1.0:
            img_f /= 255.0
        out[i] = np.clip(img_f, 0.0, 1.0)
    return out


def build_cnn2d_callbacks(
    checkpoint_path: Optional[Path] = None,
    patience: int = 8,
    monitor: str = "val_loss",
) -> List[Any]:
    """Configure EarlyStopping and optional best-model ModelCheckpoint."""
    tf = _require_tensorflow()
    callbacks: List[Any] = [
        tf.keras.callbacks.EarlyStopping(
            monitor=monitor,
            patience=patience,
            restore_best_weights=True,
        )
    ]
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        callbacks.append(
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(checkpoint_path),
                monitor=monitor,
                save_best_only=True,
            )
        )
    return callbacks


def summarize_training_history(
    history_dict: Dict[str, Sequence[float]],
    *,
    max_epochs: int,
    monitor: str = "val_loss",
    patience: int = 12,
    restore_best_weights: bool = True,
) -> Dict[str, Any]:
    """Serialize per-epoch Keras training history cleanly for JSON diagnostics."""
    train_loss = [round(float(v), 6) for v in history_dict.get("loss", [])]
    train_acc = [round(float(v), 6) for v in history_dict.get("accuracy", [])]
    val_loss = [round(float(v), 6) for v in history_dict.get("val_loss", [])]
    val_acc = [round(float(v), 6) for v in history_dict.get("val_accuracy", [])]

    epochs_completed = len(train_loss)
    monitored_series = val_loss if (monitor == "val_loss" and val_loss) else train_loss
    if monitored_series:
        best_idx = int(np.argmin(monitored_series))
        best_epoch = best_idx + 1
        best_value: Optional[float] = float(monitored_series[best_idx])
    else:
        best_epoch = 0
        best_value = None

    return {
        "epochs_completed": epochs_completed,
        "max_epochs": int(max_epochs),
        "best_epoch": best_epoch,
        "best_monitored_value": best_value,
        "monitor": monitor,
        "early_stopping_patience": int(patience),
        "early_stopped": epochs_completed < int(max_epochs),
        "restore_best_weights": bool(restore_best_weights),
        "train_loss_per_epoch": train_loss,
        "val_loss_per_epoch": val_loss,
        "train_accuracy_per_epoch": train_acc,
        "val_accuracy_per_epoch": val_acc,
        "final_train_loss": train_loss[-1] if train_loss else None,
        "final_train_accuracy": train_acc[-1] if train_acc else None,
        "final_val_loss": val_loss[-1] if val_loss else None,
        "final_val_accuracy": val_acc[-1] if val_acc else None,
    }


def train_cnn2d(
    X_train: np.ndarray,
    y_train: np.ndarray,
    classes: List[str],
    *,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    checkpoint_path: Optional[Path] = None,
    config: CNN2DConfig = CNN2DConfig(),
) -> Tuple[Any, Dict[str, Any]]:
    """Train the 2D-CNN strictly on training images (+ optional inner validation signer)."""
    if len(classes) < 2:
        raise ValueError(f"Need at least 2 classes to train 2D-CNN, got {len(classes)}.")
    if len(X_train) == 0 or len(X_train) != len(y_train):
        raise ValueError("X_train and y_train must be non-empty and match in length.")

    X_tr = normalize_rgb_images(X_train, config=config)
    y_tr = np.asarray(y_train, dtype=np.int32)

    fit_kwargs: Dict[str, Any] = {
        "epochs": config.epochs,
        "batch_size": min(config.batch_size, max(4, len(X_tr))),
        "verbose": 0,
    }
    if X_val is not None and y_val is not None and len(X_val) > 0:
        X_v = normalize_rgb_images(X_val, config=config)
        y_v = np.asarray(y_val, dtype=np.int32)
        fit_kwargs["validation_data"] = (X_v, y_v)
        monitor = "val_loss"
    else:
        monitor = "loss"

    fit_kwargs["callbacks"] = build_cnn2d_callbacks(
        checkpoint_path=checkpoint_path,
        patience=config.early_stopping_patience,
        monitor=monitor,
    )

    model = build_cnn2d_model(num_classes=len(classes), config=config)
    history = model.fit(X_tr, y_tr, **fit_kwargs)
    training_history = summarize_training_history(
        history.history,
        max_epochs=config.epochs,
        monitor=monitor,
        patience=config.early_stopping_patience,
        restore_best_weights=True,
    )

    meta = {
        "model_name": "2D-CNN (Static RGB Images)",
        "model_id": "cnn2d",
        "framework": "tensorflow/keras",
        "feature_type": "raw_rgb_image",
        "config": asdict(config),
        "input_shape": list(config.input_shape),
        "classes": list(classes),
        "num_classes": len(classes),
        "total_parameters": int(model.count_params()),
        "epochs_completed": training_history["epochs_completed"],
        "best_epoch": training_history["best_epoch"],
        "training_history": training_history,
        "augmentation_train_only": config.use_augmentation,
    }
    return model, meta


def predict_cnn2d(
    model: Any,
    images: np.ndarray,
    config: CNN2DConfig = CNN2DConfig(),
) -> Tuple[np.ndarray, np.ndarray]:
    """Run inference on static RGB images (augmentation automatically disabled)."""
    X = normalize_rgb_images(images, config=config)
    probs = np.asarray(model.predict(X, verbose=0), dtype=np.float32)
    preds = np.argmax(probs, axis=1).astype(np.int32)
    return preds, probs


def save_cnn2d(
    model: Any,
    meta: Dict[str, Any],
    model_path: Path = CNN2D_MODEL_PATH,
    meta_path: Path = CNN2D_META_PATH,
) -> Tuple[Path, Path]:
    """Save trained Keras 2D-CNN model and JSON metadata."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    meta_payload = {**meta, "model_path": str(model_path)}
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    return model_path, meta_path


def load_cnn2d(
    model_path: Path = CNN2D_MODEL_PATH,
    meta_path: Path = CNN2D_META_PATH,
) -> Tuple[Any, Dict[str, Any]]:
    """Load saved Keras 2D-CNN model and JSON metadata."""
    if not model_path.exists():
        raise FileNotFoundError(f"2D-CNN model not found at {model_path}")
    tf = _require_tensorflow()
    model = tf.keras.models.load_model(model_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return model, meta
