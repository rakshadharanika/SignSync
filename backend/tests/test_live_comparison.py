"""Unit and API tests for Live Model Comparison (HOG + SVM vs 2D-CNN)."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.experiments.live_comparison import (
    LiveComparisonService,
    _letterbox_pad_to_square,
    decode_base64_image,
)
from backend.experiments.svm_hog import HOGConfig, extract_hog_features, save_hog_svm, train_hog_svm
from backend.main import app


def _make_jpeg_data_url(width: int = 160, height: int = 120) -> tuple[np.ndarray, str]:
    rng = np.random.default_rng(42)
    img = rng.integers(0, 255, size=(height, width, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return img, f"data:image/jpeg;base64,{b64}"


def _make_temp_svm(tmp_path: Path, classes: list[str]) -> tuple[Path, Path]:
    hog_cfg = HOGConfig()
    rng = np.random.default_rng(123)
    X_list = []
    y_list = []
    for cls_idx in range(len(classes)):
        for _ in range(4):
            img = np.full((64, 64, 3), fill_value=cls_idx * 90 + 20, dtype=np.uint8)
            noise = rng.integers(-10, 10, size=img.shape, dtype=np.int16)
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            X_list.append(extract_hog_features(img, config=hog_cfg))
            y_list.append(cls_idx)
    X = np.stack(X_list, axis=0)
    y = np.asarray(y_list, dtype=np.int32)
    model, meta = train_hog_svm(X, y, classes, kernel="rbf", C=1.0, hog_config=hog_cfg)
    model_path = tmp_path / "islan_hog_svm.joblib"
    meta_path = tmp_path / "islan_hog_svm_metadata.json"
    save_hog_svm(model, meta, model_path=model_path, meta_path=meta_path)
    return model_path, meta_path


class _DummyKerasModel:
    """Minimal deterministic object mimicking Keras model.predict for unit tests."""

    def __init__(self, probs: list[float]) -> None:
        self._probs = np.asarray([probs], dtype=np.float32)
        self.last_input_shape: tuple[int, ...] | None = None
        self.last_min: float | None = None
        self.last_max: float | None = None

    def predict(self, x: np.ndarray, verbose: int = 0) -> np.ndarray:
        self.last_input_shape = tuple(x.shape)
        self.last_min = float(np.min(x))
        self.last_max = float(np.max(x))
        return self._probs


def test_decode_base64_image_accepts_data_url_and_raw_b64() -> None:
    _, data_url = _make_jpeg_data_url(80, 60)
    decoded_url = decode_base64_image(data_url)
    assert decoded_url.shape == (60, 80, 3)

    raw_b64 = data_url.split(",", 1)[1]
    decoded_raw = decode_base64_image(raw_b64)
    assert decoded_raw.shape == (60, 80, 3)


def test_decode_base64_image_rejects_invalid_payload() -> None:
    with pytest.raises(ValueError):
        decode_base64_image("")
    with pytest.raises(ValueError):
        decode_base64_image("not-valid-base64!!!")


def test_letterbox_pad_to_square_preserves_aspect_without_rotation() -> None:
    landscape = np.zeros((120, 160, 3), dtype=np.uint8)
    padded = _letterbox_pad_to_square(landscape)
    assert padded.shape == (160, 160, 3)
    # Top padding row must be neutral gray (128, 128, 128)
    assert tuple(padded[0, 0]) == (128, 128, 128)
    # Center row comes from the original black image
    assert tuple(padded[80, 80]) == (0, 0, 0)


def test_hog_descriptor_matches_expected_1764_dims() -> None:
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    vec = extract_hog_features(_letterbox_pad_to_square(img), config=HOGConfig())
    assert vec.shape == (1764,)
    assert vec.dtype == np.float32


def test_both_models_missing_handled_gracefully(tmp_path: Path) -> None:
    svc = LiveComparisonService(
        svm_model_path=tmp_path / "missing_svm.joblib",
        svm_meta_path=tmp_path / "missing_svm.json",
        cnn_model_path=tmp_path / "missing_cnn.keras",
        cnn_meta_path=tmp_path / "missing_cnn.json",
    )
    status = svc.get_status(attempt_load=True)
    assert status["both_ready"] is False
    assert status["any_ready"] is False
    assert status["svm"]["status"] == "unavailable"
    assert status["cnn"]["status"] == "unavailable"

    img, _ = _make_jpeg_data_url(120, 90)
    pred = svc.predict_frame(img)
    assert pred["agreement"] is None
    assert pred["agreement_status"] == "both_unavailable"
    assert pred["svm"]["predicted_class"] is None
    assert pred["cnn"]["predicted_class"] is None
    assert pred["svm"]["confidence"] is None
    assert pred["cnn"]["confidence"] is None


def test_one_model_available_reports_one_unavailable(tmp_path: Path) -> None:
    svm_path, svm_meta = _make_temp_svm(tmp_path, ["A_single", "B_single"])
    svc = LiveComparisonService(
        svm_model_path=svm_path,
        svm_meta_path=svm_meta,
        cnn_model_path=tmp_path / "missing_cnn.keras",
        cnn_meta_path=tmp_path / "missing_cnn.json",
    )
    img, _ = _make_jpeg_data_url(120, 90)
    pred = svc.predict_frame(img)
    assert pred["svm"]["status"] == "ready"
    assert pred["svm"]["predicted_class"] in {"A_single", "B_single"}
    assert pred["svm"]["confidence_type"] == "probability"
    assert 0.0 <= float(pred["svm"]["confidence"]) <= 1.0
    assert pred["svm"]["prediction_time_ms"] is not None
    assert pred["svm"]["prediction_time_ms"] >= 0.0
    assert pred["cnn"]["status"] == "unavailable"
    assert pred["agreement"] is None
    assert pred["agreement_status"] == "one_unavailable"


def test_same_frame_agreement_and_disagreement_and_cnn_preprocessing(tmp_path: Path) -> None:
    classes = ["A_single", "B_single"]
    svm_path, svm_meta = _make_temp_svm(tmp_path, classes)
    svc = LiveComparisonService(
        svm_model_path=svm_path,
        svm_meta_path=svm_meta,
        cnn_model_path=tmp_path / "missing_cnn.keras",
        cnn_meta_path=tmp_path / "missing_cnn.json",
    )
    img, _ = _make_jpeg_data_url(160, 120)
    # Prime SVM first to discover its actual prediction
    first = svc.predict_frame(img)
    svm_label = first["svm"]["predicted_class"]
    assert svm_label in classes

    # Inject a deterministic CNN stub matching the same class -> agree
    agree_probs = [0.85, 0.15] if svm_label == "A_single" else [0.15, 0.85]
    dummy_agree = _DummyKerasModel(agree_probs)
    svc._cnn_entry = {
        "status": "ready",
        "model": dummy_agree,
        "meta": {"model_name": "2D-CNN (Test Stub)", "classes": classes},
        "classes": classes,
        "config": svc._cnn_entry["config"],
        "mtime": 1.0,
        "error": None,
    }
    # Bypass mtime check for the in-memory test stub by calling helper directly
    squared = _letterbox_pad_to_square(img)
    cnn_out = svc._predict_single_cnn(squared, svc._cnn_entry)
    assert dummy_agree.last_input_shape == (1, 96, 96, 3)
    assert dummy_agree.last_min is not None and dummy_agree.last_min >= 0.0
    assert dummy_agree.last_max is not None and dummy_agree.last_max <= 1.0
    assert cnn_out["predicted_class"] == svm_label
    assert cnn_out["confidence"] == pytest.approx(0.85, abs=1e-4)

    # Disagreement case
    disagree_probs = [0.1, 0.9] if svm_label == "A_single" else [0.9, 0.1]
    dummy_disagree = _DummyKerasModel(disagree_probs)
    svc._cnn_entry["model"] = dummy_disagree
    cnn_out_dis = svc._predict_single_cnn(squared, svc._cnn_entry)
    assert cnn_out_dis["predicted_class"] != svm_label


def test_fastapi_live_comparison_endpoints_handle_current_workspace() -> None:
    client = TestClient(app)
    resp = client.get("/api/live-comparison/status")
    assert resp.status_code == 200
    body = resp.json()
    assert "svm" in body and "cnn" in body
    assert "model_path" in body["svm"]
    assert "model_path" in body["cnn"]

    # Bad base64 returns HTTP 400
    bad = client.post("/api/live-comparison/predict", json={"image": "invalid!!!"})
    assert bad.status_code == 400

    # Real encoded image returns honest status (never crashes even when models are missing)
    _, data_url = _make_jpeg_data_url(120, 90)
    ok = client.post("/api/live-comparison/predict", json={"image": data_url})
    assert ok.status_code == 200
    pred = ok.json()
    assert pred["frame_width"] == 120
    assert pred["frame_height"] == 90
    assert pred["agreement_status"] in {
        "agree",
        "disagree",
        "one_unavailable",
        "both_unavailable",
    }
    assert isinstance(pred["total_prediction_time_ms"], (int, float))
    assert pred["total_prediction_time_ms"] >= 0.0
    # Ensure metadata path serialized cleanly
    assert json.dumps(pred)


@pytest.mark.parametrize(
    "origin",
    [
        "http://localhost:8080",
        "http://localhost:8081",
        "http://127.0.0.1:8080",
        "http://127.0.0.1:8081",
    ],
)
@pytest.mark.parametrize(
    "path,method",
    [
        ("/api/health", "GET"),
        ("/api/models", "GET"),
        ("/api/evaluation", "GET"),
        ("/api/live-comparison/status", "GET"),
        ("/api/live-comparison/predict", "POST"),
    ],
)
def test_cors_preflight_allows_vite_dev_origins(origin: str, path: str, method: str) -> None:
    client = TestClient(app)
    resp = client.options(
        path,
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": method,
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == origin
    assert resp.headers.get("access-control-allow-credentials") == "true"


def test_cors_preflight_rejects_disallowed_origin() -> None:
    client = TestClient(app)
    resp = client.options(
        "/api/health",
        headers={
            "Origin": "http://evil.example.com",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert resp.status_code == 400
    assert "access-control-allow-origin" not in resp.headers


def test_core_endpoints_return_valid_json() -> None:
    client = TestClient(app)
    for path in ("/api/health", "/api/models", "/api/evaluation", "/api/live-comparison/status?attempt_load=true"):
        resp = client.get(path)
        assert resp.status_code == 200
        assert isinstance(resp.json(), dict)


def test_saved_models_load_once_and_stay_cached() -> None:
    from backend.experiments.live_comparison import live_comparison_service

    svm_1, cnn_1 = live_comparison_service.ensure_loaded(force_reload=False)
    assert svm_1["status"] == "ready"
    assert cnn_1["status"] == "ready"
    svm_obj_1 = svm_1["model"]
    cnn_obj_1 = cnn_1["model"]

    svm_2, cnn_2 = live_comparison_service.ensure_loaded(force_reload=False)
    assert svm_2["model"] is svm_obj_1
    assert cnn_2["model"] is cnn_obj_1
