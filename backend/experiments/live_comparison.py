"""Live side-by-side inference service for HOG + SVM vs 2D-CNN comparison.

Uses the exact training preprocessing pipelines from the existing static ISLAN
experiments:
- Shared decode + letterbox pad to square with neutral gray (128, 128, 128)
  and NO auto-rotation (matching `backend.run_svm_vs_2dcnn_evaluation.letterbox_pad_to_square`).
- HOG + SVM: 64x64 grayscale (INTER_AREA), OpenCV HOGDescriptor (block 16x16,
  stride 8x8, cell 8x8, 9 bins -> 1764-dim float32), reusing
  `backend.experiments.svm_hog.extract_hog_features` and `load_hog_svm`.
- 2D-CNN: 96x96 RGB (INTER_AREA), float32 normalized to [0, 1], reusing
  `backend.experiments.cnn2d_model.normalize_rgb_images` and `load_cnn2d`.

Design guarantees:
- Loads each model at most once (reloaded only if the file mtime changes).
- Never fabricates predictions, class labels, or confidence scores.
- Never crashes if one or both model files are missing or fail to load.
- Computes actual per-model and total wall-clock prediction times.
"""

from __future__ import annotations

import base64
import binascii
import json
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from backend.experiments.cnn2d_model import (
    CNN2D_META_PATH,
    CNN2D_MODEL_PATH,
    CNN2DConfig,
    load_cnn2d,
    normalize_rgb_images,
)
from backend.experiments.svm_hog import (
    HOG_SVM_META_PATH,
    HOG_SVM_MODEL_PATH,
    HOGConfig,
    extract_hog_features,
    load_hog_svm,
)


def _letterbox_pad_to_square(
    bgr: np.ndarray,
    pad_value: Tuple[int, int, int] = (128, 128, 128),
) -> np.ndarray:
    """Pad shorter side with neutral gray to preserve aspect ratio (NO auto-rotation).

    Exact match to `backend.run_svm_vs_2dcnn_evaluation.letterbox_pad_to_square`.
    """
    import cv2  # type: ignore

    height, width = bgr.shape[:2]
    if height == width:
        return bgr
    if height > width:
        diff = height - width
        left = diff // 2
        right = diff - left
        top = bottom = 0
    else:
        diff = width - height
        top = diff // 2
        bottom = diff - top
        left = right = 0
    return cv2.copyMakeBorder(
        bgr, top, bottom, left, right, borderType=cv2.BORDER_CONSTANT, value=pad_value
    )


def decode_base64_image(image_data: str) -> np.ndarray:
    """Decode a base64 string or data URL (e.g. `data:image/jpeg;base64,...`) into BGR uint8."""
    import cv2  # type: ignore

    if not image_data or not isinstance(image_data, str):
        raise ValueError("Image payload must be a non-empty base64 string.")

    raw_b64 = image_data.strip()
    if "," in raw_b64 and raw_b64.startswith("data:"):
        raw_b64 = raw_b64.split(",", 1)[1]

    try:
        img_bytes = base64.b64decode(raw_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Invalid base64 image data: {exc}") from exc

    if not img_bytes:
        raise ValueError("Decoded image payload is empty.")

    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None or bgr.size == 0:
        raise ValueError("Could not decode image bytes into a valid frame.")
    return bgr


def _load_hog_config_from_meta(meta: Dict[str, Any]) -> HOGConfig:
    raw = meta.get("hog_config") if isinstance(meta, dict) else None
    if not isinstance(raw, dict):
        return HOGConfig()
    return HOGConfig(
        image_width=int(raw.get("image_width", 64)),
        image_height=int(raw.get("image_height", 64)),
        block_size=int(raw.get("block_size", 16)),
        block_stride=int(raw.get("block_stride", 8)),
        cell_size=int(raw.get("cell_size", 8)),
        nbins=int(raw.get("nbins", 9)),
    )


def _load_cnn_config_from_meta(meta: Dict[str, Any]) -> CNN2DConfig:
    raw = meta.get("config") if isinstance(meta, dict) else None
    if not isinstance(raw, dict):
        return CNN2DConfig()
    return CNN2DConfig(
        image_height=int(raw.get("image_height", 96)),
        image_width=int(raw.get("image_width", 96)),
        channels=int(raw.get("channels", 3)),
    )


def _extract_classes(meta: Dict[str, Any]) -> List[str]:
    if not isinstance(meta, dict):
        return []
    classes = meta.get("classes")
    if isinstance(classes, list) and classes:
        return [str(c) for c in classes]
    class_mapping = meta.get("class_mapping")
    if isinstance(class_mapping, dict) and class_mapping:
        return [str(k) for k, _ in sorted(class_mapping.items(), key=lambda kv: kv[1])]
    return []


def _format_top_predictions(
    probs: np.ndarray,
    classes: List[str],
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    if probs.size == 0 or not classes:
        return []
    flat = probs.reshape(-1)
    n = min(len(flat), len(classes))
    indices = np.argsort(flat[:n])[::-1][:top_k]
    return [
        {"label": classes[int(i)], "confidence": round(float(flat[int(i)]), 4)}
        for i in indices
    ]


class LiveComparisonService:
    """Thread-safe service managing once-loaded HOG+SVM and 2D-CNN models."""

    def __init__(
        self,
        *,
        svm_model_path: Path = HOG_SVM_MODEL_PATH,
        svm_meta_path: Path = HOG_SVM_META_PATH,
        cnn_model_path: Path = CNN2D_MODEL_PATH,
        cnn_meta_path: Path = CNN2D_META_PATH,
    ) -> None:
        self.svm_model_path = Path(svm_model_path)
        self.svm_meta_path = Path(svm_meta_path)
        self.cnn_model_path = Path(cnn_model_path)
        self.cnn_meta_path = Path(cnn_meta_path)
        self._lock = threading.Lock()
        self._svm_entry: Optional[Dict[str, Any]] = None
        self._cnn_entry: Optional[Dict[str, Any]] = None

    def _try_load_svm(self) -> Dict[str, Any]:
        if not self.svm_model_path.exists():
            return {
                "status": "unavailable",
                "model": None,
                "meta": {},
                "classes": [],
                "config": HOGConfig(),
                "mtime": None,
                "error": (
                    f"Trained HOG + SVM model file not found at '{self.svm_model_path}'. "
                    "Previous LOSO evaluation runs used save_fold_models=false, so no "
                    "islan_hog_svm.joblib artifact was saved."
                ),
            }

        mtime = self.svm_model_path.stat().st_mtime
        if self._svm_entry and self._svm_entry.get("mtime") == mtime and self._svm_entry.get("status") == "ready":
            return self._svm_entry

        try:
            model, meta = load_hog_svm(self.svm_model_path, self.svm_meta_path)
            classes = _extract_classes(meta)
            hog_cfg = _load_hog_config_from_meta(meta)
            return {
                "status": "ready",
                "model": model,
                "meta": meta,
                "classes": classes,
                "config": hog_cfg,
                "mtime": mtime,
                "error": None,
            }
        except Exception as exc:
            return {
                "status": "error",
                "model": None,
                "meta": {},
                "classes": [],
                "config": HOGConfig(),
                "mtime": mtime,
                "error": f"Failed to load HOG + SVM model: {exc}",
            }

    def _try_load_cnn(self) -> Dict[str, Any]:
        if not self.cnn_model_path.exists():
            return {
                "status": "unavailable",
                "model": None,
                "meta": {},
                "classes": [],
                "config": CNN2DConfig(),
                "mtime": None,
                "error": (
                    f"Trained 2D-CNN model file not found at '{self.cnn_model_path}'. "
                    "Previous LOSO evaluation runs used save_fold_models=false, so no "
                    "islan_cnn2d.keras artifact was saved."
                ),
            }

        mtime = self.cnn_model_path.stat().st_mtime
        if self._cnn_entry and self._cnn_entry.get("mtime") == mtime and self._cnn_entry.get("status") == "ready":
            return self._cnn_entry

        try:
            model, meta = load_cnn2d(self.cnn_model_path, self.cnn_meta_path)
            classes = _extract_classes(meta)
            cnn_cfg = _load_cnn_config_from_meta(meta)
            return {
                "status": "ready",
                "model": model,
                "meta": meta,
                "classes": classes,
                "config": cnn_cfg,
                "mtime": mtime,
                "error": None,
            }
        except Exception as exc:
            return {
                "status": "error",
                "model": None,
                "meta": {},
                "classes": [],
                "config": CNN2DConfig(),
                "mtime": mtime,
                "error": f"Failed to load 2D-CNN model: {exc}",
            }

    def ensure_loaded(self, force_reload: bool = False) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Load both models once (or reload when forced / file mtime changed)."""
        with self._lock:
            if force_reload:
                self._svm_entry = None
                self._cnn_entry = None
            self._svm_entry = self._try_load_svm()
            self._cnn_entry = self._try_load_cnn()
            return self._svm_entry, self._cnn_entry

    def _build_status_payload(
        self,
        svm_entry: Dict[str, Any],
        cnn_entry: Dict[str, Any],
    ) -> Dict[str, Any]:
        hog_cfg: HOGConfig = svm_entry["config"]
        cnn_cfg: CNN2DConfig = cnn_entry["config"]
        svm_ready = svm_entry["status"] == "ready"
        cnn_ready = cnn_entry["status"] == "ready"

        return {
            "both_ready": svm_ready and cnn_ready,
            "any_ready": svm_ready or cnn_ready,
            "svm": {
                "model_id": "hog_svm",
                "model_name": svm_entry["meta"].get("model_name", "SVM (HOG Features)"),
                "status": svm_entry["status"],
                "loaded": svm_ready,
                "file_exists": self.svm_model_path.exists(),
                "model_path": str(self.svm_model_path),
                "meta_path": str(self.svm_meta_path),
                "num_classes": len(svm_entry["classes"]),
                "classes": svm_entry["classes"],
                "preprocessing": {
                    "color_mode": "grayscale",
                    "image_size": f"{hog_cfg.image_width}x{hog_cfg.image_height}",
                    "padding": "letterbox_square_gray_128_no_autorotate",
                    "hog": asdict(hog_cfg),
                    "feature_dim": hog_cfg.descriptor_length(),
                },
                "error": svm_entry["error"],
            },
            "cnn": {
                "model_id": "cnn2d",
                "model_name": cnn_entry["meta"].get("model_name", "2D-CNN (Static RGB Images)"),
                "status": cnn_entry["status"],
                "loaded": cnn_ready,
                "file_exists": self.cnn_model_path.exists(),
                "model_path": str(self.cnn_model_path),
                "meta_path": str(self.cnn_meta_path),
                "num_classes": len(cnn_entry["classes"]),
                "classes": cnn_entry["classes"],
                "preprocessing": {
                    "color_mode": "RGB",
                    "image_size": f"{cnn_cfg.image_width}x{cnn_cfg.image_height}x{cnn_cfg.channels}",
                    "padding": "letterbox_square_gray_128_no_autorotate",
                    "normalization": "float32 [0.0, 1.0]",
                    "input_shape": list(cnn_cfg.input_shape),
                },
                "error": cnn_entry["error"],
            },
        }

    def get_status(self, *, attempt_load: bool = True) -> Dict[str, Any]:
        """Return availability and preprocessing details for both models."""
        if attempt_load:
            svm_entry, cnn_entry = self.ensure_loaded(force_reload=False)
        else:
            with self._lock:
                svm_entry = self._svm_entry or {
                    "status": "unavailable" if not self.svm_model_path.exists() else "not_loaded",
                    "meta": {},
                    "classes": [],
                    "config": HOGConfig(),
                    "error": None if self.svm_model_path.exists() else f"Model file not found at '{self.svm_model_path}'.",
                }
                cnn_entry = self._cnn_entry or {
                    "status": "unavailable" if not self.cnn_model_path.exists() else "not_loaded",
                    "meta": {},
                    "classes": [],
                    "config": CNN2DConfig(),
                    "error": None if self.cnn_model_path.exists() else f"Model file not found at '{self.cnn_model_path}'.",
                }
        return self._build_status_payload(svm_entry, cnn_entry)

    def _predict_single_svm(
        self,
        squared_bgr: np.ndarray,
        svm_entry: Dict[str, Any],
    ) -> Dict[str, Any]:
        base: Dict[str, Any] = {
            "model_id": "hog_svm",
            "model_name": svm_entry["meta"].get("model_name", "SVM (HOG Features)"),
            "model_path": str(self.svm_model_path),
            "status": svm_entry["status"],
            "predicted_class": None,
            "confidence": None,
            "confidence_type": None,
            "prediction_time_ms": None,
            "top_predictions": [],
            "error": svm_entry["error"],
        }
        if svm_entry["status"] != "ready" or svm_entry["model"] is None:
            return base

        model = svm_entry["model"]
        classes: List[str] = svm_entry["classes"]
        hog_cfg: HOGConfig = svm_entry["config"]

        t0 = time.perf_counter()
        try:
            hog_vec = extract_hog_features(squared_bgr, config=hog_cfg).reshape(1, -1)
            pred_idx = int(np.asarray(model.predict(hog_vec)).reshape(-1)[0])
            predicted_label = (
                classes[pred_idx] if 0 <= pred_idx < len(classes) else str(pred_idx)
            )

            confidence: Optional[float] = None
            confidence_type: Optional[str] = None
            top_predictions: List[Dict[str, Any]] = []

            if hasattr(model, "predict_proba"):
                try:
                    probs = np.asarray(model.predict_proba(hog_vec), dtype=np.float32)
                    if probs.size > 0 and np.isfinite(probs).all():
                        if 0 <= pred_idx < probs.shape[1]:
                            confidence = round(float(probs[0][pred_idx]), 4)
                        else:
                            confidence = round(float(np.max(probs[0])), 4)
                        confidence_type = "probability"
                        top_predictions = _format_top_predictions(probs[0], classes, top_k=3)
                except Exception:
                    confidence = None
                    confidence_type = None

            if confidence is None and hasattr(model, "decision_function"):
                try:
                    scores = np.asarray(model.decision_function(hog_vec), dtype=np.float32).reshape(-1)
                    if scores.size > 0 and np.isfinite(scores).all():
                        confidence = round(float(np.max(scores)), 4)
                        confidence_type = "decision_score"
                except Exception:
                    pass

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            base.update(
                {
                    "status": "ready",
                    "predicted_class": predicted_label,
                    "confidence": confidence,
                    "confidence_type": confidence_type,
                    "prediction_time_ms": elapsed_ms,
                    "top_predictions": top_predictions,
                    "error": None,
                }
            )
            return base
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            base.update(
                {
                    "status": "error",
                    "prediction_time_ms": elapsed_ms,
                    "error": f"SVM prediction failed: {exc}",
                }
            )
            return base

    def _predict_single_cnn(
        self,
        squared_bgr: np.ndarray,
        cnn_entry: Dict[str, Any],
    ) -> Dict[str, Any]:
        import cv2  # type: ignore

        base: Dict[str, Any] = {
            "model_id": "cnn2d",
            "model_name": cnn_entry["meta"].get("model_name", "2D-CNN (Static RGB Images)"),
            "model_path": str(self.cnn_model_path),
            "status": cnn_entry["status"],
            "predicted_class": None,
            "confidence": None,
            "confidence_type": None,
            "prediction_time_ms": None,
            "top_predictions": [],
            "error": cnn_entry["error"],
        }
        if cnn_entry["status"] != "ready" or cnn_entry["model"] is None:
            return base

        model = cnn_entry["model"]
        classes: List[str] = cnn_entry["classes"]
        cnn_cfg: CNN2DConfig = cnn_entry["config"]

        t0 = time.perf_counter()
        try:
            resized = cv2.resize(
                squared_bgr,
                (cnn_cfg.image_width, cnn_cfg.image_height),
                interpolation=cv2.INTER_AREA,
            )
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            batch = normalize_rgb_images(rgb[np.newaxis, ...], config=cnn_cfg)
            probs = np.asarray(model.predict(batch, verbose=0), dtype=np.float32)
            pred_idx = int(np.argmax(probs[0]))
            predicted_label = (
                classes[pred_idx] if 0 <= pred_idx < len(classes) else str(pred_idx)
            )
            max_prob = float(probs[0][pred_idx])
            confidence = round(max_prob, 4) if np.isfinite(max_prob) else None
            top_predictions = _format_top_predictions(probs[0], classes, top_k=3)

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            base.update(
                {
                    "status": "ready",
                    "predicted_class": predicted_label,
                    "confidence": confidence,
                    "confidence_type": "probability" if confidence is not None else None,
                    "prediction_time_ms": elapsed_ms,
                    "top_predictions": top_predictions,
                    "error": None,
                }
            )
            return base
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            base.update(
                {
                    "status": "error",
                    "prediction_time_ms": elapsed_ms,
                    "error": f"2D-CNN prediction failed: {exc}",
                }
            )
            return base

    def predict_frame(self, bgr_frame: np.ndarray) -> Dict[str, Any]:
        """Run both models independently on the EXACT same BGR image frame."""
        if bgr_frame is None or not isinstance(bgr_frame, np.ndarray) or bgr_frame.size == 0:
            raise ValueError("Invalid or empty image frame provided.")

        svm_entry, cnn_entry = self.ensure_loaded(force_reload=False)
        total_t0 = time.perf_counter()

        height, width = bgr_frame.shape[:2]
        squared_bgr = _letterbox_pad_to_square(bgr_frame)

        svm_res = self._predict_single_svm(squared_bgr, svm_entry)
        cnn_res = self._predict_single_cnn(squared_bgr, cnn_entry)

        total_ms = round((time.perf_counter() - total_t0) * 1000.0, 2)

        svm_pred = svm_res["predicted_class"]
        cnn_pred = cnn_res["predicted_class"]

        if svm_pred is not None and cnn_pred is not None:
            agreement: Optional[bool] = svm_pred == cnn_pred
            agreement_status = "agree" if agreement else "disagree"
        elif svm_pred is None and cnn_pred is None:
            agreement = None
            agreement_status = "both_unavailable"
        else:
            agreement = None
            agreement_status = "one_unavailable"

        return {
            "svm": svm_res,
            "cnn": cnn_res,
            "agreement": agreement,
            "agreement_status": agreement_status,
            "total_prediction_time_ms": total_ms,
            "frame_width": int(width),
            "frame_height": int(height),
        }


# Singleton instance reused across FastAPI requests
live_comparison_service = LiveComparisonService()
