"""Transfer-learning model for the isolated ISLAN MobileNetV2 pilot."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np


IMAGE_HEIGHT = 96
IMAGE_WIDTH = 96
IMAGE_CHANNELS = 3
DEFAULT_BATCH_SIZE = 8
DEFAULT_EPOCHS = 30
DEFAULT_PATIENCE = 7


def _require_tensorflow():
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("TensorFlow CPU 2.16.1 is required.") from exc
    return tf


def build_mobilenet2d(num_classes: int):
    """Build a frozen ImageNet MobileNetV2 with a trainable classification head."""
    if num_classes < 2:
        raise ValueError("At least two classes are required.")

    tf = _require_tensorflow()

    inputs = tf.keras.Input(
        shape=(IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS),
        name="rgb_image",
    )

    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS),
        include_top=False,
        weights="imagenet",
    )
    backbone.trainable = False

    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        name="sign_predictions",
    )(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_mobilenet2d(
    X_train: np.ndarray,
    y_train: np.ndarray,
    num_classes: int,
    *,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    patience: int = DEFAULT_PATIENCE,
) -> Tuple[Any, Dict[str, Any]]:
    """Train only the classification head; keep the pretrained backbone frozen."""
    tf = _require_tensorflow()

    if len(X_train) == 0 or len(X_train) != len(y_train):
        raise ValueError("Training images and labels must be non-empty and equal in length.")
    if len(X_val) == 0 or len(X_val) != len(y_val):
        raise ValueError("Validation images and labels must be non-empty and equal in length.")
    if X_train.ndim != 4 or X_train.shape[1:] != (96, 96, 3):
        raise ValueError(f"Expected training images shaped (N,96,96,3), got {X_train.shape}.")
    if X_val.ndim != 4 or X_val.shape[1:] != (96, 96, 3):
        raise ValueError(f"Expected validation images shaped (N,96,96,3), got {X_val.shape}.")

    tf.keras.utils.set_random_seed(42)

    model = build_mobilenet2d(num_classes)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        )
    ]

    history = model.fit(
        X_train,
        np.asarray(y_train, dtype=np.int32),
        validation_data=(X_val, np.asarray(y_val, dtype=np.int32)),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        callbacks=callbacks,
        verbose=1,
    )

    history_data = {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }
    history_data["epochs_completed"] = len(history.epoch)
    history_data["max_epochs"] = epochs
    history_data["early_stopping_patience"] = patience
    history_data["backbone_trainable"] = False
    history_data["batch_size"] = batch_size

    return model, history_data


def predict_mobilenet2d(model: Any, images: np.ndarray):
    """Predict class indices and probabilities from RGB uint8 images."""
    if images.ndim != 4 or images.shape[1:] != (96, 96, 3):
        raise ValueError(f"Expected images shaped (N,96,96,3), got {images.shape}.")

    probs = np.asarray(model.predict(images, batch_size=8, verbose=0), dtype=np.float32)
    predictions = np.argmax(probs, axis=1).astype(np.int32)
    return predictions, probs


def save_mobilenet2d(model: Any, model_path: Path) -> Path:
    """Save the trained model without touching existing project models."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    return model_path
