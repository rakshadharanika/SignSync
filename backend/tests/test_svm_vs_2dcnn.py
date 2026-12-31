"""Synthetic unit tests for the ISLAN static HOG+SVM vs Lightweight 2D-CNN experiment.

IMPORTANT:
- Uses ONLY synthetic arrays and synthetic manifest rows.
- NEVER preprocesses the real dataset.
- NEVER trains either model on real data.
- NEVER writes files into `data/raw/`, `models/`, or `evaluation_results/`.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from backend.experiments.evaluator import (
    CSV_FIELDNAMES,
    build_model_result_record,
    compute_evaluation_metrics,
    load_comparison_results,
    save_comparison_results,
)
from backend.experiments.static_dataset import (
    build_class_mapping,
    build_inner_train_val_split,
    build_loso_folds,
    filter_static_islan_rows,
    load_fold_assignments,
    load_static_islan_samples,
    save_fold_assignments,
    summarize_static_dataset,
)


def _synthetic_manifest_rows():
    """Return synthetic manifest rows mimicking real ISLAN + INCLUDE structure."""
    rows = []
    # Single-handed A, Double-handed A, and numbers 1 & 10 across signers 1..3
    specs = [
        ("A_single", "A", "single", "signer_1", "h_as_1"),
        ("A_single", "A", "single", "signer_2", "h_as_2"),
        ("A_single", "A", "single", "signer_3", "h_as_3"),
        ("A_double", "A", "double", "signer_1", "h_ad_1"),
        ("A_double", "A", "double", "signer_2", "h_ad_2"),
        ("A_double", "A", "double", "signer_3", "h_ad_3"),
        ("1", "1", "NA", "signer_1", "h_n1_1"),
        ("1", "1", "NA", "signer_2", "h_n1_2"),
        ("10", "10", "NA", "signer_1", "h_n10_1"),
        ("10", "10", "NA", "signer_2", "h_n10_2"),
    ]
    for cls_lbl, sign_lbl, alpha, signer, sha in specs:
        rows.append(
            {
                "relative_path": f"data/raw/ISLAN/{cls_lbl}/{signer}.jpg",
                "dataset_name": "ISLAN",
                "source_folder": "Alphabets" if alpha != "NA" else "Numbers",
                "sign_label": sign_lbl,
                "class_label": cls_lbl,
                "media_type": "image",
                "alphabet_type": alpha,
                "signer_id": signer,
                "sha256_hash": sha,
                "duplicate_group_id": "",
                "duplicate_status": "canonical",
                "split_group_id": f"signer:ISLAN:{signer}",
                "label_confidence": "verified",
                "notes": "",
            }
        )

    # Duplicate copy of A_double/signer_1 (MUST be excluded)
    rows.append(
        {
            "relative_path": "data/raw/ISLAN/Multi-Signers/Signer_1/A1.jpg",
            "dataset_name": "ISLAN",
            "source_folder": "Multi-Signers/signer_1",
            "sign_label": "A",
            "class_label": "A_double",
            "media_type": "image",
            "alphabet_type": "double",
            "signer_id": "signer_1",
            "sha256_hash": "h_ad_1",
            "duplicate_group_id": "dup_0001",
            "duplicate_status": "duplicate",
            "split_group_id": "signer:ISLAN:signer_1",
            "label_confidence": "verified_from_subfolder",
            "notes": "",
        }
    )

    # Uncertain unpaired Multi-Signers image (MUST be excluded)
    rows.append(
        {
            "relative_path": "data/raw/ISLAN/Multi-Signers/Signer_3/d6.jpg",
            "dataset_name": "ISLAN",
            "source_folder": "Multi-Signers/signer_3",
            "sign_label": "D",
            "class_label": "D_single",
            "media_type": "image",
            "alphabet_type": "single",
            "signer_id": "signer_3",
            "sha256_hash": "h_unc_1",
            "duplicate_group_id": "",
            "duplicate_status": "unique",
            "split_group_id": "signer:ISLAN:signer_3",
            "label_confidence": "uncertain_unpaired_multisigner_image",
            "notes": "",
        }
    )

    # ISLAN dynamic video (MUST be excluded from static comparison)
    rows.append(
        {
            "relative_path": "data/raw/ISLAN/Multi-Signers/Signer_1/J1.mp4",
            "dataset_name": "ISLAN",
            "source_folder": "Multi-Signers/signer_1",
            "sign_label": "J",
            "class_label": "J_double",
            "media_type": "video",
            "alphabet_type": "double",
            "signer_id": "signer_1",
            "sha256_hash": "h_vid_j1",
            "duplicate_group_id": "",
            "duplicate_status": "unique",
            "split_group_id": "signer:ISLAN:signer_1",
            "label_confidence": "verified_from_signer1_subfolder",
            "notes": "",
        }
    )

    # INCLUDE video (MUST be excluded from static comparison)
    rows.append(
        {
            "relative_path": "data/raw/INCLUDE/Greetings/48. Hello/MVI_0029.MOV",
            "dataset_name": "INCLUDE",
            "source_folder": "Greetings",
            "sign_label": "Hello",
            "class_label": "Hello",
            "media_type": "video",
            "alphabet_type": "NA",
            "signer_id": "unknown",
            "sha256_hash": "h_inc_1",
            "duplicate_group_id": "",
            "duplicate_status": "unique",
            "split_group_id": "rec:INCLUDE/Greetings/48. Hello/MVI_0029.MOV",
            "label_confidence": "verified",
            "notes": "",
        }
    )
    return rows


def test_filter_class_mapping_separation_and_exclusions():
    rows = _synthetic_manifest_rows()
    samples, stats = filter_static_islan_rows(rows)
    class_to_idx, idx_to_class = build_class_mapping(samples)

    assert stats["included_static_images"] == 10
    assert stats["excluded_other_datasets"] == 1
    assert stats["excluded_videos"] == 1
    assert stats["excluded_duplicates"] == 1
    assert stats["excluded_uncertain"] == 1

    # Single & Double separated; numbers 1 & 10 present; NO invented 0; NO videos
    assert set(class_to_idx.keys()) == {"1", "10", "A_double", "A_single"}
    assert "0" not in class_to_idx
    assert "J_double" not in class_to_idx
    assert "Hello" not in class_to_idx
    assert "D_single" not in class_to_idx
    assert all(idx_to_class[idx] == cls for cls, idx in class_to_idx.items())


def test_shared_loso_folds_leakage_prevention_and_persistence(tmp_path: Path):
    rows = _synthetic_manifest_rows()
    samples, stats = filter_static_islan_rows(rows)
    class_to_idx, _ = build_class_mapping(samples)
    folds, warnings = build_loso_folds(samples, class_to_idx)

    # 3 signers -> 3 LOSO folds
    assert len(folds) == 3
    for fold in folds:
        assert fold.is_signer_independent is True
        assert not (set(fold.train_indices) & set(fold.test_indices))
        tr_signers = {samples[i].signer_id for i in fold.train_indices}
        te_signers = {samples[i].signer_id for i in fold.test_indices}
        assert not (tr_signers & te_signers)
        tr_hashes = {samples[i].sha256_hash for i in fold.train_indices}
        te_hashes = {samples[i].sha256_hash for i in fold.test_indices}
        assert not (tr_hashes & te_hashes)

    # signer_3 has no number 1 / 10 samples -> MUST be reported honestly
    f_s3 = [f for f in folds if f.held_out_signer == "signer_3"][0]
    assert set(f_s3.missing_test_classes) == {"1", "10"}
    assert any("absent from test set" in w for w in warnings)

    # Inner train/val split NEVER touches held-out test signer
    f0 = folds[0]
    in_tr, in_val, val_signer = build_inner_train_val_split(samples, f0.train_indices)
    assert val_signer != f0.held_out_signer
    assert not (set(in_tr) & set(in_val))
    assert not (set(in_val) & set(f0.test_indices))

    # Save & reload fold assignments JSON
    out_file = tmp_path / "folds.json"
    save_fold_assignments(folds, class_to_idx, stats, warnings, output_path=out_file)
    loaded = load_fold_assignments(out_file)
    assert loaded["strategy"] == "leave_one_signer_out"
    assert loaded["class_to_idx"] == class_to_idx
    assert len(loaded["folds"]) == 3


def test_loso_refuses_unknown_signers():
    bad_rows = [
        {
            "relative_path": "data/raw/ISLAN/A/x1.jpg",
            "dataset_name": "ISLAN",
            "class_label": "A_single",
            "sign_label": "A",
            "media_type": "image",
            "alphabet_type": "single",
            "signer_id": "unknown",
            "sha256_hash": "h1",
            "duplicate_status": "unique",
            "label_confidence": "verified",
        },
        {
            "relative_path": "data/raw/ISLAN/B/x2.jpg",
            "dataset_name": "ISLAN",
            "class_label": "B_single",
            "sign_label": "B",
            "media_type": "image",
            "alphabet_type": "single",
            "signer_id": "signer_1",
            "sha256_hash": "h2",
            "duplicate_status": "unique",
            "label_confidence": "verified",
        },
    ]
    samples, _ = filter_static_islan_rows(bad_rows)
    mapping, _ = build_class_mapping(samples)
    with pytest.raises(ValueError, match="unknown signer_id"):
        build_loso_folds(samples, mapping)


def test_real_manifest_static_islan_read_only_summary():
    """Read-only check against the actual CSV manifest (NO image loading, NO training)."""
    manifest_path = Path("F:/SignSpeakApp/data/interim/dataset_manifest.csv")
    if not manifest_path.exists():
        pytest.skip("dataset_manifest.csv not present")

    samples, stats = load_static_islan_samples(manifest_path)
    mapping, _ = build_class_mapping(samples)
    summary = summarize_static_dataset(samples, mapping)
    folds, warnings = build_loso_folds(samples, mapping)

    assert summary["total_samples"] == 350
    assert summary["num_classes"] == 60
    assert len(summary["alphabet_single_classes"]) == 25  # A-Y (Z is video)
    assert len(summary["alphabet_double_classes"]) == 25  # A-I, K-Z (J is video)
    assert summary["number_classes"] == [str(i) for i in range(1, 11)]
    assert "0" not in mapping
    assert stats["excluded_videos"] == 12
    assert stats["excluded_duplicates"] == 350
    assert stats["excluded_uncertain"] == 2
    assert len(folds) == 6
    # signer_6 lacks numbers 1-10 -> must appear in missing_test_classes
    s6_fold = [f for f in folds if f.held_out_signer == "signer_6"][0]
    assert set(s6_fold.missing_test_classes) == {str(i) for i in range(1, 11)}
    assert len(warnings) >= 1


def test_hog_feature_extraction_and_svm_pipeline_synthetic():
    pytest.importorskip("cv2")
    pytest.importorskip("sklearn")
    from backend.experiments.svm_hog import (
        HOGConfig,
        build_hog_svm_pipeline,
        extract_hog_batch,
        extract_hog_features,
        train_hog_svm,
    )

    cfg = HOGConfig()
    img1 = np.zeros((120, 100, 3), dtype=np.uint8)
    img1[20:90, 30:70] = 255
    img2 = np.zeros((64, 64), dtype=np.uint8)
    img2[10:50, 10:50] = 200

    feat1 = extract_hog_features(img1, config=cfg)
    assert feat1.dtype == np.float32
    assert feat1.shape == (cfg.descriptor_length(),)
    assert cfg.descriptor_length() == 1764

    batch = extract_hog_batch([img1, img2], config=cfg)
    assert batch.shape == (2, 1764)

    pipe = build_hog_svm_pipeline(kernel="rbf", C=1.0)
    assert "scaler" in pipe.named_steps and "svm" in pipe.named_steps

    # Error handling for single class / insufficient samples
    with pytest.raises(ValueError):
        train_hog_svm(batch, np.array([0, 0]), classes=["A_single"])


def test_cnn2d_architecture_synthetic_input_and_output_dim():
    tf = pytest.importorskip("tensorflow")
    from backend.experiments.cnn2d_model import (
        CNN2DConfig,
        build_cnn2d_callbacks,
        build_cnn2d_model,
        normalize_rgb_images,
    )

    num_classes = 60
    cfg = CNN2DConfig(image_height=96, image_width=96, channels=3, use_augmentation=True)
    model = build_cnn2d_model(num_classes=num_classes, config=cfg)

    assert model.input_shape == (None, 96, 96, 3)
    assert model.output_shape == (None, num_classes)
    assert model.count_params() < 200_000  # lightweight for 8 GB RAM CPU

    # Verify augmentation layer does NOT use horizontal flip
    aug_layer = model.get_layer("training_only_augmentation")
    inner_types = [type(layer).__name__ for layer in aug_layer.layers]
    assert "RandomFlip" not in inner_types

    # Synthetic forward pass only (NO training!)
    synth = np.random.randint(0, 256, size=(2, 128, 160, 3), dtype=np.uint8)
    norm = normalize_rgb_images(synth, config=cfg)
    assert norm.shape == (2, 96, 96, 3)
    assert float(norm.min()) >= 0.0 and float(norm.max()) <= 1.0
    out = model(norm, training=False).numpy()
    assert out.shape == (2, num_classes)
    assert np.allclose(out.sum(axis=1), 1.0, atol=1e-4)

    cbs = build_cnn2d_callbacks(checkpoint_path=None, patience=5)
    assert any(isinstance(cb, tf.keras.callbacks.EarlyStopping) for cb in cbs)


def test_evaluator_metrics_json_csv_and_missing_unavailable(tmp_path: Path):
    # 1. Missing results file reports honest unavailable status
    missing = load_comparison_results(tmp_path / "does_not_exist.json")
    assert missing["status"] == "not_available"
    assert missing["message"] == "Evaluation not available yet"
    assert missing["records"] == []

    # 2. Compute metrics on small synthetic predictions
    classes = ["A_double", "A_single", "1"]
    y_true = [0, 0, 1, 1, 2, 2]
    y_pred_svm = [0, 1, 1, 1, 2, 2]  # 5/6 correct
    m_svm = compute_evaluation_metrics(
        y_true, y_pred_svm, classes, training_time_sec=0.42, prediction_time_sec=0.005
    )
    assert m_svm["accuracy"] == round(5 / 6, 4)
    assert m_svm["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [0, 0, 2]]
    assert len(m_svm["per_class"]) == 3
    assert "macro_f1_score" in m_svm and "weighted_f1_score" in m_svm

    mapping = {c: i for i, c in enumerate(classes)}
    rec = build_model_result_record(
        model_name="SVM (HOG Features)",
        model_id="hog_svm",
        dataset_name="ISLAN_static",
        class_mapping=mapping,
        evaluation_fold="LOSO_signer_1",
        train_samples=12,
        test_samples=6,
        metrics=m_svm,
        warnings_and_limitations=["Synthetic unit test only."],
    )

    json_p, csv_p = save_comparison_results(
        [rec],
        json_path=tmp_path / "comparison.json",
        csv_path=tmp_path / "comparison.csv",
        class_mapping=mapping,
    )
    loaded = load_comparison_results(json_p)
    assert loaded["status"] == "completed"
    assert loaded["models"]["hog_svm"]["accuracy"] == round(5 / 6, 4)
    with csv_p.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == CSV_FIELDNAMES
        rows = list(reader)
        assert len(rows) == 1
        assert rows[0]["model_name"] == "SVM (HOG Features)"
        assert rows[0]["evaluation_fold"] == "LOSO_signer_1"


def test_api_static_comparison_endpoint_unavailable():
    fastapi_test = pytest.importorskip("fastapi.testclient")
    from backend.main import app

    client = fastapi_test.TestClient(app)
    res = client.get("/api/experiments/svm-vs-2dcnn")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "not_available"
    assert body["message"] == "Evaluation not available yet"
    assert body["records"] == []
    assert body["summary_records"] == []
    assert body["folds_by_model"] == {}


def test_multifold_aggregation_preserves_folds_and_averages_separately(tmp_path: Path):
    classes = ["1", "A_double", "A_single"]
    mapping = {c: i for i, c in enumerate(classes)}

    # SVM: Fold 1 (5/6), Fold 2 (4/6) -> mean accuracy = 4.5/6 = 0.75
    svm_f1 = build_model_result_record(
        model_name="SVM (HOG Features)",
        model_id="hog_svm",
        dataset_name="ISLAN_static",
        class_mapping=mapping,
        evaluation_fold="LOSO_signer_1",
        train_samples=12,
        test_samples=6,
        metrics=compute_evaluation_metrics(
            [0, 0, 1, 1, 2, 2], [0, 1, 1, 1, 2, 2], classes,
            training_time_sec=1.0, prediction_time_sec=0.01,
        ),
    )
    svm_f2 = build_model_result_record(
        model_name="SVM (HOG Features)",
        model_id="hog_svm",
        dataset_name="ISLAN_static",
        class_mapping=mapping,
        evaluation_fold="LOSO_signer_2",
        train_samples=12,
        test_samples=6,
        metrics=compute_evaluation_metrics(
            [0, 0, 1, 1, 2, 2], [0, 1, 1, 2, 2, 2], classes,
            training_time_sec=2.0, prediction_time_sec=0.03,
        ),
    )

    # 2D-CNN: Fold 1 (6/6), Fold 2 (3/6) -> mean accuracy = 0.75
    # Plus an unsupported/skipped Fold 3 (MUST NOT be counted as zero!)
    cnn_f1 = build_model_result_record(
        model_name="2D-CNN (Static RGB Images)",
        model_id="cnn2d",
        dataset_name="ISLAN_static",
        class_mapping=mapping,
        evaluation_fold="LOSO_signer_1",
        train_samples=12,
        test_samples=6,
        metrics=compute_evaluation_metrics(
            [0, 0, 1, 1, 2, 2], [0, 0, 1, 1, 2, 2], classes,
            training_time_sec=10.0, prediction_time_sec=0.10,
        ),
    )
    # Fold 2 mimics signer_6 missing class "1" (index 0) -> support=0 for class "1"
    cnn_f2 = build_model_result_record(
        model_name="2D-CNN (Static RGB Images)",
        model_id="cnn2d",
        dataset_name="ISLAN_static",
        class_mapping=mapping,
        evaluation_fold="LOSO_signer_6",
        train_samples=14,
        test_samples=4,
        metrics=compute_evaluation_metrics(
            [1, 1, 2, 2], [1, 2, 2, 1], classes,
            training_time_sec=12.0, prediction_time_sec=0.20,
        ),
    )
    cnn_f3_skipped = {
        "record_type": "fold",
        "status": "unsupported",
        "model_id": "cnn2d",
        "model_name": "2D-CNN (Static RGB Images)",
        "dataset_name": "ISLAN_static",
        "class_mapping": mapping,
        "evaluation_fold": "LOSO_signer_3",
        "train_samples": 12,
        "test_samples": 0,
        "accuracy": None,
        "macro_precision": None,
        "macro_recall": None,
        "macro_f1_score": None,
        "weighted_f1_score": None,
        "training_duration_sec": 0.0,
        "prediction_duration_sec": 0.0,
        "confusion_matrix_location": "",
        "confusion_matrix": [],
        "labels": [],
        "per_class": [],
        "warnings_and_limitations": ["Skipped synthetic fold."],
    }

    json_p, csv_p = save_comparison_results(
        [svm_f1, svm_f2, cnn_f1, cnn_f2, cnn_f3_skipped],
        json_path=tmp_path / "multi_comparison.json",
        csv_path=tmp_path / "multi_comparison.csv",
        class_mapping=mapping,
    )
    loaded = load_comparison_results(json_p)

    # 1. All 5 individual fold records preserved untouched
    assert loaded["status"] == "completed"
    assert len(loaded["records"]) == 5
    assert len(loaded["folds_by_model"]["hog_svm"]) == 2
    assert len(loaded["folds_by_model"]["cnn2d"]) == 3

    # 2. Separate aggregated summaries keyed under models
    svm_sum = loaded["models"]["hog_svm"]
    cnn_sum = loaded["models"]["cnn2d"]
    assert svm_sum["evaluation_fold"] == "LOSO_all_folds"
    assert cnn_sum["evaluation_fold"] == "LOSO_all_folds"
    assert svm_sum["is_aggregated"] is True
    assert cnn_sum["is_aggregated"] is True
    assert svm_sum["evaluated_folds"] == 2
    assert svm_sum["skipped_folds"] == 0
    # Unsupported fold 3 NOT counted as zero!
    assert cnn_sum["evaluated_folds"] == 2
    assert cnn_sum["skipped_folds"] == 1
    assert cnn_sum["skipped_fold_names"] == ["LOSO_signer_3"]
    assert loaded["evaluated_folds_by_model"] == {"hog_svm": 2, "cnn2d": 2}

    # 3. Mean metrics and timing verified (NOT overwritten by last fold)
    expected_svm_acc = round((svm_f1["accuracy"] + svm_f2["accuracy"]) / 2, 4)
    expected_cnn_acc = round((cnn_f1["accuracy"] + cnn_f2["accuracy"]) / 2, 4)
    assert svm_sum["accuracy"] == expected_svm_acc
    assert svm_sum["accuracy"] != svm_f2["accuracy"]
    assert svm_sum["training_duration_sec"] == 1.5
    assert svm_sum["total_training_duration_sec"] == 3.0
    assert cnn_sum["accuracy"] == expected_cnn_acc
    assert cnn_sum["training_duration_sec"] == 11.0
    assert cnn_sum["total_training_duration_sec"] == 22.0

    # 4. Per-class missing class ("1" absent in cnn_f2) averages ONLY folds with support > 0
    cnn_pc_1 = [p for p in cnn_sum["per_class"] if p["class_label"] == "1"][0]
    assert cnn_pc_1["folds_evaluated"] == 1
    assert cnn_pc_1["f1_score"] == 1.0  # NOT dragged down to 0.5!
    assert any("absent from one or more evaluated folds" in w for w in cnn_sum["warnings_and_limitations"])

    # 5. Identical class ordering -> confusion matrices summed element-wise
    assert svm_sum["confusion_matrix_aggregated"] is True
    expected_svm_cm = (
        np.asarray(svm_f1["confusion_matrix"]) + np.asarray(svm_f2["confusion_matrix"])
    ).tolist()
    assert svm_sum["confusion_matrix"] == expected_svm_cm

    # 6. CSV includes all 5 individual fold rows + 2 aggregated summary rows = 7 rows
    with csv_p.open("r", encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 7
    agg_rows = [r for r in csv_rows if r["record_type"] == "aggregated_summary"]
    assert len(agg_rows) == 2
    assert {r["evaluation_fold"] for r in agg_rows} == {"LOSO_all_folds"}


def test_incompatible_confusion_matrices_not_combined(tmp_path: Path):
    classes_a = ["A_single", "B_single"]
    classes_b = ["B_single", "A_single"]  # reversed ordering -> incompatible!

    f1 = build_model_result_record(
        model_name="SVM (HOG Features)",
        model_id="hog_svm",
        dataset_name="ISLAN_static",
        class_mapping={"A_single": 0, "B_single": 1},
        evaluation_fold="LOSO_signer_1",
        train_samples=4,
        test_samples=2,
        metrics=compute_evaluation_metrics([0, 1], [0, 1], classes_a, training_time_sec=0.5, prediction_time_sec=0.01),
    )
    f2 = build_model_result_record(
        model_name="SVM (HOG Features)",
        model_id="hog_svm",
        dataset_name="ISLAN_static",
        class_mapping={"B_single": 0, "A_single": 1},
        evaluation_fold="LOSO_signer_2",
        train_samples=4,
        test_samples=2,
        metrics=compute_evaluation_metrics([0, 1], [0, 0], classes_b, training_time_sec=0.6, prediction_time_sec=0.02),
    )

    json_p, _ = save_comparison_results(
        [f1, f2],
        json_path=tmp_path / "incompat.json",
        csv_path=tmp_path / "incompat.csv",
    )
    loaded = load_comparison_results(json_p)
    summary = loaded["models"]["hog_svm"]
    assert summary["confusion_matrix_aggregated"] is False
    assert summary["confusion_matrix"] == []
    assert "NOT combined" in summary["confusion_matrix_note"]
    assert len(loaded["records"]) == 2  # individual matrices preserved!
    assert len(loaded["records"][0]["confusion_matrix"]) == 2
    assert len(loaded["records"][1]["confusion_matrix"]) == 2


def test_empty_and_all_unavailable_folds_return_honest_unavailable(tmp_path: Path):
    # Empty list
    jp1, _ = save_comparison_results(
        [],
        json_path=tmp_path / "empty.json",
        csv_path=tmp_path / "empty.csv",
    )
    res_empty = load_comparison_results(jp1)
    assert res_empty["status"] == "not_available"
    assert res_empty["message"] == "Evaluation not available yet"
    assert res_empty["summary_records"] == []

    # Only skipped/unsupported fold -> MUST NOT produce fake 0.0 score
    skipped_only = {
        "model_id": "hog_svm",
        "model_name": "SVM (HOG Features)",
        "evaluation_fold": "LOSO_signer_1",
        "status": "skipped",
        "test_samples": 0,
        "accuracy": 0.0,
    }
    jp2, _ = save_comparison_results(
        [skipped_only],
        json_path=tmp_path / "skipped.json",
        csv_path=tmp_path / "skipped.csv",
    )
    res_skip = load_comparison_results(jp2)
    assert res_skip["status"] == "not_available"
    assert res_skip["models"] == {}
    assert "hog_svm" in res_skip["unavailable_models"]


def test_api_returns_aggregated_results_when_saved(tmp_path: Path, monkeypatch):
    fastapi_test = pytest.importorskip("fastapi.testclient")
    import backend.experiments.evaluator as evaluator_mod
    from backend.main import app

    classes = ["A_double", "A_single"]
    mapping = {c: i for i, c in enumerate(classes)}
    f1 = build_model_result_record(
        model_name="SVM (HOG Features)",
        model_id="hog_svm",
        dataset_name="ISLAN_static",
        class_mapping=mapping,
        evaluation_fold="LOSO_signer_1",
        train_samples=6,
        test_samples=2,
        metrics=compute_evaluation_metrics([0, 1], [0, 1], classes, training_time_sec=1.0, prediction_time_sec=0.01),
    )
    f2 = build_model_result_record(
        model_name="SVM (HOG Features)",
        model_id="hog_svm",
        dataset_name="ISLAN_static",
        class_mapping=mapping,
        evaluation_fold="LOSO_signer_2",
        train_samples=6,
        test_samples=2,
        metrics=compute_evaluation_metrics([0, 1], [0, 0], classes, training_time_sec=3.0, prediction_time_sec=0.03),
    )
    fake_json, fake_csv = save_comparison_results(
        [f1, f2],
        json_path=tmp_path / "api_comp.json",
        csv_path=tmp_path / "api_comp.csv",
        class_mapping=mapping,
    )
    monkeypatch.setattr(evaluator_mod, "COMPARISON_JSON_PATH", fake_json)
    orig_load = evaluator_mod.load_comparison_results
    monkeypatch.setattr(
        evaluator_mod,
        "load_comparison_results",
        lambda json_path=fake_json: orig_load(json_path),
    )

    client = fastapi_test.TestClient(app)
    res = client.get("/api/experiments/svm-vs-2dcnn")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "completed"
    assert body["models"]["hog_svm"]["evaluation_fold"] == "LOSO_all_folds"
    assert body["models"]["hog_svm"]["evaluated_folds"] == 2
    assert body["models"]["hog_svm"]["accuracy"] == 0.75
    assert len(body["records"]) == 2
    assert len(body["summary_records"]) == 1


def test_runner_safe_mode_and_arg_parsing(tmp_path: Path):
    from backend.run_svm_vs_2dcnn_evaluation import (
        evaluate_fold_eligibility,
        parse_args,
        run_evaluation,
        validate_readiness,
    )

    # Default arguments MUST keep safe mode ON (run_training=False)
    args = parse_args([])
    assert args.run_training is False
    assert args.overwrite is False
    assert args.tune_svm is False
    assert args.seed == 42

    # Explicit --run-training flag toggles mode
    args_train = parse_args(["--run-training", "--epochs", "10", "--batch-size", "8"])
    assert args_train.run_training is True
    assert args_train.epochs == 10
    assert args_train.batch_size == 8

    # Calling run_evaluation() without --run-training MUST refuse loudly
    with pytest.raises(RuntimeError, match="--run-training"):
        run_evaluation(args)

    # Build a synthetic manifest + dummy output dirs (NO real images!)
    manifest_csv = tmp_path / "manifest.csv"
    rows = _synthetic_manifest_rows()
    fieldnames = list(rows[0].keys())
    with manifest_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    out_dir = tmp_path / "out"
    models_dir = tmp_path / "models"
    safe_args = parse_args(
        [
            "--manifest", str(manifest_csv),
            "--output-dir", str(out_dir),
            "--models-dir", str(models_dir),
        ]
    )
    report = validate_readiness(safe_args, check_files_exist=False)
    assert report["ready"] is True
    assert report["summary"]["total_samples"] == 10
    assert report["summary"]["num_classes"] == 4
    assert len(report["fold_reports"]) == 3
    assert all(f["eligible"] for f in report["fold_reports"])
    # Safe mode MUST NOT create any output directory or files!
    assert not out_dir.exists()
    assert not models_dir.exists()

    # Identical train/test sample IDs & zero signer/duplicate leakage across folds
    samples = report["samples"]
    for fold in report["selected_folds"]:
        ok, reasons = evaluate_fold_eligibility(samples, fold, report["class_to_idx"])
        assert ok is True and reasons == []
        assert not (set(fold.train_paths) & set(fold.test_paths))

    # Overwrite protection when existing results exist without --overwrite
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison_results.json").write_text("{}", encoding="utf-8")
    train_no_ow = parse_args(
        [
            "--run-training",
            "--manifest", str(manifest_csv),
            "--output-dir", str(out_dir),
            "--models-dir", str(models_dir),
        ]
    )
    ow_report = validate_readiness(train_no_ow, check_files_exist=False)
    assert ow_report["ready"] is False
    assert any("--overwrite" in e for e in ow_report["errors"])

    # Invalid configuration fails cleanly with clear messages
    bad_epochs = parse_args(["--epochs", "0"])
    with pytest.raises(ValueError, match="--epochs"):
        validate_readiness(bad_epochs, check_files_exist=False)

    bad_c = parse_args(["--svm-c", "-1"])
    with pytest.raises(ValueError, match="--svm-c"):
        validate_readiness(bad_c, check_files_exist=False)

    bad_out = parse_args(["--output-dir", "F:/SignSpeakApp/data/raw/should_refuse"])
    with pytest.raises(ValueError, match="data/raw"):
        validate_readiness(bad_out, check_files_exist=False)

    bad_fold = parse_args(["--manifest", str(manifest_csv), "--folds", "99"])
    with pytest.raises(ValueError, match="Invalid fold ID"):
        validate_readiness(bad_fold, check_files_exist=False)


def test_macro_metrics_exclude_absent_classes_but_penalize_wrong_present_classes():
    """Hand-calculated check: absent class C MUST NOT lower macro score,
    while present class B with 0 correct predictions MUST still score 0.0.
    """
    classes = ["A", "B", "C"]
    # Class A (0, sup=2): TP=2, FP=2, FN=0 -> P=0.5, R=1.0, F1=2/3 (0.6667)
    # Class B (1, sup=2): TP=0, FP=0, FN=2 -> P=0.0, R=0.0, F1=0.0
    # Class C (2, sup=0): ABSENT -> excluded from macro average!
    y_true = [0, 0, 1, 1]
    y_pred = [0, 0, 0, 0]

    m = compute_evaluation_metrics(
        y_true, y_pred, classes, training_time_sec=0.1, prediction_time_sec=0.01
    )

    assert m["total_classes"] == 3
    assert m["supported_test_classes"] == 2
    assert m["supported_classes"] == ["A", "B"]
    assert m["absent_test_classes"] == ["C"]
    assert m["macro_metric_scope"] == "supported_test_classes_only"

    # Expected macro over [A, B] ONLY: P=0.25, R=0.5, F1=1/3 (0.3333)
    assert m["macro_precision"] == 0.25
    assert m["macro_recall"] == 0.5
    assert m["macro_f1_score"] == round((2 / 3 + 0.0) / 2, 4)

    # Expected weighted over [A (sup=2), B (sup=2)]
    assert m["weighted_precision"] == 0.25
    assert m["weighted_recall"] == 0.5
    assert m["weighted_f1_score"] == round((2 / 3 + 0.0) / 2, 4)

    # Confusion matrix keeps FULL 3x3 dimensions and original label ordering
    assert m["labels"] == ["A", "B", "C"]
    assert m["confusion_matrix"] == [[2, 0, 0], [2, 0, 0], [0, 0, 0]]

    # Per-class clearly distinguishes present (0 correct) from absent (sup=0)
    pc_map = {item["class_label"]: item for item in m["per_class"]}
    assert pc_map["B"]["present_in_test"] is True and pc_map["B"]["support"] == 2 and pc_map["B"]["f1_score"] == 0.0
    assert pc_map["C"]["present_in_test"] is False and pc_map["C"]["support"] == 0


def test_six_fold_loso_60_classes_with_signer6_missing_numbers(tmp_path: Path):
    """Simulate full 6-fold ISLAN LOSO (60 classes): folds 0..4 test 60 classes,
    fold 5 (signer_6) tests 50 alphabet classes (numbers 1..10 absent).
    """
    alpha_classes = [f"A{i}" for i in range(50)]
    num_classes = [str(i) for i in range(1, 11)]
    classes = sorted(alpha_classes + num_classes)  # 60 total classes
    mapping = {c: i for i, c in enumerate(classes)}
    alpha_indices = [mapping[c] for c in alpha_classes]

    records = []
    # Build 6 folds each for SVM and 2D-CNN
    for model_id, model_name, train_t in (
        ("hog_svm", "SVM (HOG Features)", 1.0),
        ("cnn2d", "2D-CNN (Static RGB Images)", 10.0),
    ):
        for fold_idx in range(6):
            if fold_idx < 5:
                # All 60 classes present, perfect predictions -> macro_f1 = 1.0
                y_true = list(range(60))
                y_pred = list(range(60))
                tr_n, te_n = 290, 60
            else:
                # signer_6: ONLY 50 alphabet classes present, 10 numbers absent!
                # Perfect predictions on the 50 present classes -> MUST score macro_f1 = 1.0 (NOT 50/60 = 0.8333!)
                y_true = list(alpha_indices)
                y_pred = list(alpha_indices)
                tr_n, te_n = 300, 50

            metrics = compute_evaluation_metrics(
                y_true, y_pred, classes, training_time_sec=train_t, prediction_time_sec=0.05
            )
            assert metrics["total_classes"] == 60
            assert metrics["supported_test_classes"] == (60 if fold_idx < 5 else 50)
            assert metrics["macro_f1_score"] == 1.0
            assert metrics["confusion_matrix"] and len(metrics["confusion_matrix"]) == 60
            assert len(metrics["confusion_matrix"][0]) == 60

            records.append(
                build_model_result_record(
                    model_name=model_name,
                    model_id=model_id,
                    dataset_name="ISLAN_static",
                    class_mapping=mapping,
                    evaluation_fold=f"LOSO_signer_{fold_idx + 1}",
                    train_samples=tr_n,
                    test_samples=te_n,
                    metrics=metrics,
                )
            )

    json_p, csv_p = save_comparison_results(
        records,
        json_path=tmp_path / "loso6_comp.json",
        csv_path=tmp_path / "loso6_comp.csv",
        class_mapping=mapping,
    )
    loaded = load_comparison_results(json_p)
    assert loaded["status"] == "completed"
    assert len(loaded["records"]) == 12
    assert len(loaded["summary_records"]) == 2
    assert loaded["evaluated_folds_by_model"] == {"hog_svm": 6, "cnn2d": 6}

    for mid in ("hog_svm", "cnn2d"):
        s = loaded["models"][mid]
        assert s["total_classes"] == 60
        assert s["supported_test_classes"] == 60
        assert s["min_supported_test_classes_per_fold"] == 50
        assert s["max_supported_test_classes_per_fold"] == 60
        assert s["mean_supported_test_classes_per_fold"] == 58.33
        assert s["macro_precision"] == 1.0
        assert s["macro_recall"] == 1.0
        assert s["macro_f1_score"] == 1.0
        assert s["weighted_f1_score"] == 1.0
        assert s["confusion_matrix_aggregated"] is True
        assert len(s["confusion_matrix"]) == 60
        assert sum(sum(row) for row in s["confusion_matrix"]) == 350
        # Numbers 1..10 evaluated in 5 folds; alphabets in 6 folds
        pc_map = {p["class_label"]: p for p in s["per_class"]}
        assert pc_map["1"]["folds_evaluated"] == 5 and pc_map["1"]["support"] == 5
        assert pc_map["A0"]["folds_evaluated"] == 6 and pc_map["A0"]["support"] == 6

    with csv_p.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 14  # 12 individual folds + 2 aggregated summaries


def test_single_pass_shared_image_loader_and_output_dir_isolation(tmp_path: Path, monkeypatch):
    """Verify single-pass decoding calls cv2.imread ONCE per image, chooses reduced JPEG
    decode only for large JPEGs, pre-allocates exact compact shapes, and isolates --output-dir.
    """
    cv2 = pytest.importorskip("cv2")
    from backend.experiments.cnn2d_model import CNN2DConfig
    from backend.experiments.static_dataset import StaticSample
    from backend.experiments.svm_hog import HOGConfig
    import backend.run_svm_vs_2dcnn_evaluation as runner_mod

    # Create 2 tiny synthetic JPEGs and 1 synthetic large JPEG inside tmp_path ONLY
    small_dir = tmp_path / "imgs"
    small_dir.mkdir()
    img_paths = []
    for i in range(2):
        arr = np.full((120, 100, 3), fill_value=40 + i * 80, dtype=np.uint8)
        arr[20:90, 30:70] = 255
        p = small_dir / f"synth_{i}.jpg"
        cv2.imwrite(str(p), arr)
        img_paths.append(p)

    # Tiny JPEG must use full IMREAD_COLOR (never over-shrunk)
    assert runner_mod._choose_cv2_imread_flag(img_paths[0]) == cv2.IMREAD_COLOR

    # Large JPEG (>= 1024 min side) must pick IMREAD_REDUCED_COLOR_4
    large_p = small_dir / "large_synth.jpg"
    large_arr = np.zeros((1100, 1200, 3), dtype=np.uint8)
    large_arr[200:900, 300:900] = 200
    cv2.imwrite(str(large_p), large_arr)
    assert runner_mod._choose_cv2_imread_flag(large_p) == cv2.IMREAD_REDUCED_COLOR_4

    # Track cv2.imread calls to prove each image is decoded EXACTLY ONCE
    decode_calls = []
    orig_imread = cv2.imread

    def spy_imread(path_str, flag=cv2.IMREAD_COLOR):
        decode_calls.append((path_str, flag))
        return orig_imread(path_str, flag)

    monkeypatch.setattr(cv2, "imread", spy_imread)

    samples = [
        StaticSample(
            relative_path=f"imgs/{p.name}",
            dataset_name="ISLAN",
            sign_label="A" if idx == 0 else "B",
            class_label="A_single" if idx == 0 else "B_single",
            alphabet_type="single",
            signer_id=f"signer_{idx + 1}",
            sha256_hash=f"h_{idx}",
            duplicate_group_id="",
            duplicate_status="unique",
            split_group_id=f"signer:ISLAN:signer_{idx + 1}",
            label_confidence="verified",
        )
        for idx, p in enumerate([*img_paths, large_p])
    ]
    hog_cfg = HOGConfig()
    cnn_cfg = CNN2DConfig(image_height=96, image_width=96, channels=3)
    hog_arr, rgb_arr = runner_mod.load_compact_representations(
        samples, tmp_path, hog_cfg, cnn_cfg, progress_every=1
    )

    assert len(decode_calls) == len(samples)  # 3 images -> EXACTLY 3 decodes (NOT 6!)
    assert hog_arr.shape == (3, 1764) and hog_arr.dtype == np.float32
    assert rgb_arr.shape == (3, 96, 96, 3) and rgb_arr.dtype == np.uint8
    assert np.isfinite(hog_arr).all()

    # Verify separate --output-dir never touches an existing partial result directory
    old_dir = tmp_path / "existing_partial"
    old_dir.mkdir()
    (old_dir / "folds.json").write_text('{"kept": true}', encoding="utf-8")
    (old_dir / "experiment_config.json").write_text('{"kept": true}', encoding="utf-8")

    new_dir = tmp_path / "fresh_run"
    manifest_csv = tmp_path / "manifest.csv"
    rows = _synthetic_manifest_rows()
    with manifest_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Old dir blocks without --overwrite
    args_old = runner_mod.parse_args(
        ["--run-training", "--manifest", str(manifest_csv), "--output-dir", str(old_dir)]
    )
    assert runner_mod.validate_readiness(args_old, check_files_exist=False)["ready"] is False

    # Separate new --output-dir passes readiness cleanly while old dir stays untouched
    args_new = runner_mod.parse_args(
        ["--run-training", "--manifest", str(manifest_csv), "--output-dir", str(new_dir)]
    )
    rep_new = runner_mod.validate_readiness(args_new, check_files_exist=False)
    assert rep_new["ready"] is True
    assert rep_new["existing_results"] == []
    assert (old_dir / "folds.json").read_text(encoding="utf-8") == '{"kept": true}'
    assert (old_dir / "experiment_config.json").read_text(encoding="utf-8") == '{"kept": true}'


def test_stage2_inner_val_prefers_full_coverage_never_test_or_incomplete():
    from backend.experiments.static_dataset import inspect_inner_val_split

    # Synthetic rows: signer_1 & signer_2 have all 4 classes; signer_3 lacks "1" & "10"
    rows = _synthetic_manifest_rows()
    samples, _ = filter_static_islan_rows(rows)
    mapping, _ = build_class_mapping(samples)
    classes = sorted(mapping.keys())
    folds, _ = build_loso_folds(samples, mapping)

    for fold in folds:
        in_tr, in_val, info = inspect_inner_val_split(
            samples, fold.train_indices, required_classes=classes
        )
        # Never picks held-out test signer and never touches test indices
        assert info["chosen_signer"] != fold.held_out_signer
        assert not (set(in_tr) & set(in_val))
        assert not (set(in_val) & set(fold.test_indices))
        # ALWAYS picks a full-coverage signer (signer_1 or signer_2), NEVER incomplete signer_3!
        assert info["is_full_coverage"] is True
        assert info["covered_class_count"] == 4
        assert info["chosen_signer"] in {"signer_1", "signer_2"}

        # Explicitly asking for test signer MUST raise ValueError
        with pytest.raises(ValueError, match="not inside the training fold"):
            inspect_inner_val_split(
                samples, fold.train_indices, val_signer=fold.held_out_signer
            )

    # Real manifest read-only check: ALL 6 ISLAN folds MUST get a 60/60 val signer (never signer_6!)
    manifest_path = Path("F:/SignSpeakApp/data/interim/dataset_manifest.csv")
    if manifest_path.exists():
        real_samples, _ = load_static_islan_samples(manifest_path)
        real_map, _ = build_class_mapping(real_samples)
        real_classes = sorted(real_map.keys())
        real_folds, _ = build_loso_folds(real_samples, real_map)
        for fold in real_folds:
            _, _, info = inspect_inner_val_split(
                real_samples, fold.train_indices, required_classes=real_classes
            )
            assert info["chosen_signer"] != fold.held_out_signer
            assert info["chosen_signer"] != "signer_6"
            assert info["is_full_coverage"] is True
            assert info["covered_class_count"] == 60

    # If NO full-coverage signer exists, require_full_coverage=True MUST raise ValueError
    only_incomplete = [s for s in samples if s.signer_id != "signer_1"]
    # Remove class "1" from signer_2 so neither signer_2 nor signer_3 has full coverage
    reduced = [s for s in only_incomplete if not (s.signer_id == "signer_2" and s.class_label == "1")]
    with pytest.raises(ValueError, match="No candidate training signer covers all"):
        inspect_inner_val_split(
            reduced,
            list(range(len(reduced))),
            required_classes=classes,
            require_full_coverage=True,
        )


def test_stage2_training_history_serialization_and_cnn_updates():
    tf = pytest.importorskip("tensorflow")
    from backend.experiments.cnn2d_model import (
        CNN2DConfig,
        build_cnn2d_model,
        summarize_training_history,
    )

    cfg = CNN2DConfig()
    assert cfg.epochs == 60
    assert cfg.early_stopping_patience == 12
    assert cfg.bn_momentum == 0.85
    assert cfg.dropout_conv == 0.10
    assert cfg.dropout_head == 0.20

    model = build_cnn2d_model(num_classes=60, config=cfg)
    assert model.input_shape == (None, 96, 96, 3)
    assert model.output_shape == (None, 60)
    assert model.count_params() < 200_000  # still lightweight (~175k params)

    layer_types = [type(l).__name__ for l in model.layers]
    assert "GlobalAveragePooling2D" not in layer_types
    assert "Flatten" in layer_types
    bn_layers = [l for l in model.layers if isinstance(l, tf.keras.layers.BatchNormalization)]
    assert len(bn_layers) == 3
    assert all(float(l.momentum) == pytest.approx(0.85) for l in bn_layers)

    # Synthetic history summary (NO real training!)
    fake_hist = {
        "loss": [4.1, 3.5, 2.8, 2.2],
        "accuracy": [0.02, 0.10, 0.25, 0.40],
        "val_loss": [4.0, 3.4, 3.1, 3.3],
        "val_accuracy": [0.03, 0.12, 0.20, 0.18],
    }
    summary = summarize_training_history(
        fake_hist, max_epochs=60, monitor="val_loss", patience=12, restore_best_weights=True
    )
    assert summary["epochs_completed"] == 4
    assert summary["best_epoch"] == 3
    assert summary["best_monitored_value"] == 3.1
    assert summary["early_stopped"] is True
    assert summary["restore_best_weights"] is True
    assert summary["final_val_loss"] == 3.3

    rec = build_model_result_record(
        model_name="2D-CNN (Static RGB Images)",
        model_id="cnn2d",
        dataset_name="ISLAN_static",
        class_mapping={"A": 0, "B": 1},
        evaluation_fold="LOSO_signer_1",
        train_samples=10,
        test_samples=4,
        metrics=compute_evaluation_metrics([0, 0, 1, 1], [0, 1, 1, 1], ["A", "B"], training_time_sec=1.0, prediction_time_sec=0.1),
        validation_info={"chosen_signer": "signer_2", "covered_class_count": 2, "expected_class_count": 2},
        training_history=summary,
    )
    encoded = json.loads(json.dumps(rec))
    assert encoded["training_history"]["best_epoch"] == 3
    assert encoded["validation_info"]["chosen_signer"] == "signer_2"


def test_stage2_letterbox_padding_preserves_aspect_ratio_no_rotation():
    pytest.importorskip("cv2")
    from backend.run_svm_vs_2dcnn_evaluation import letterbox_pad_to_square

    # Portrait 120x80 -> 120x120 with left/right gray padding (20 px each)
    portrait = np.full((120, 80, 3), fill_value=255, dtype=np.uint8)
    pad_p = letterbox_pad_to_square(portrait)
    assert pad_p.shape == (120, 120, 3)
    assert np.all(pad_p[:, :20] == 128)
    assert np.all(pad_p[:, 100:] == 128)
    assert np.all(pad_p[:, 20:100] == 255)  # NO stretching, NO rotation!

    # Landscape 80x120 -> 120x120 with top/bottom gray padding (20 px each)
    landscape = np.full((80, 120, 3), fill_value=255, dtype=np.uint8)
    pad_l = letterbox_pad_to_square(landscape)
    assert pad_l.shape == (120, 120, 3)
    assert np.all(pad_l[:20, :] == 128)
    assert np.all(pad_l[100:, :] == 128)
    assert np.all(pad_l[20:100, :] == 255)

    # Already square 100x100 -> unchanged
    square = np.full((100, 100, 3), fill_value=50, dtype=np.uint8)
    assert letterbox_pad_to_square(square).shape == (100, 100, 3)
