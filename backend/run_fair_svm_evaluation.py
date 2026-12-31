from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

from backend.config import BASE_DIR, DATASET_MANIFEST_FILE, EVALUATION_DIR
from backend.experiments.static_dataset import (
    build_class_mapping,
    build_loso_folds,
    inspect_inner_val_split,
    load_static_islan_samples,
)
from backend.experiments.svm_hog import (
    HOGConfig,
    train_hog_svm,
    predict_hog_svm,
)
from backend.experiments.evaluator import compute_evaluation_metrics
from backend.run_svm_vs_2dcnn_evaluation import _load_single_hog_and_rgb


DEFAULT_OUTPUT = EVALUATION_DIR / "fair_svm"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fair SVM-only LOSO evaluation using the same inner split as CNN experiments."
    )
    parser.add_argument("--run-training", action="store_true")
    parser.add_argument("--manifest", type=Path, default=DATASET_MANIFEST_FILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def main():
    args = parse_args()

    print("\n===== FAIR SVM EXPERIMENT =====")
    print("Mode:", "TRAINING" if args.run_training else "READ-ONLY VALIDATION")
    print("Manifest:", args.manifest)
    print("Output:", args.output_dir)

    if not args.manifest.exists():
        raise FileNotFoundError(f"Manifest not found: {args.manifest}")

    samples, audit_stats = load_static_islan_samples(args.manifest)
    class_to_idx, idx_to_class = build_class_mapping(samples)
    classes = [idx_to_class[i] for i in sorted(idx_to_class)]
    folds, fold_warnings = build_loso_folds(samples, class_to_idx)

    print("\nDataset samples:", len(samples))
    print("Classes:", len(classes))
    print("LOSO folds:", len(folds))

    if len(folds) != 6:
        raise RuntimeError(f"Expected 6 LOSO folds, found {len(folds)}")

    # Check all image paths without decoding or modifying images.
    missing_paths = [
        str(BASE_DIR / sample.relative_path)
        for sample in samples
        if not (BASE_DIR / sample.relative_path).is_file()
    ]
    if missing_paths:
        raise FileNotFoundError(
            f"{len(missing_paths)} dataset images are missing. First examples: "
            + ", ".join(missing_paths[:5])
        )

    split_records = []

    for fold in folds:
        inner_train, inner_val, val_info = inspect_inner_val_split(
            samples,
            fold.train_indices,
            required_classes=classes,
            require_full_coverage=True,
        )

        train_set = set(inner_train)
        val_set = set(inner_val)
        test_set = set(fold.test_indices)

        if train_set & val_set or train_set & test_set or val_set & test_set:
            raise RuntimeError(f"Data leakage detected in {fold.fold_name}")

        if len(inner_val) == 0 or len(inner_train) == 0:
            raise RuntimeError(f"Empty inner split in {fold.fold_name}")

        split_records.append({
            "fold_id": fold.fold_id,
            "fold_name": fold.fold_name,
            "held_out_signer": fold.held_out_signer,
            "train_count": len(inner_train),
            "validation_count": len(inner_val),
            "test_count": len(fold.test_indices),
            "validation_info": val_info,
        })

        print(
            f"{fold.fold_name} | test={fold.held_out_signer} | "
            f"train={len(inner_train)} | validation={len(inner_val)} | "
            f"test={len(fold.test_indices)}"
        )

    print("\nAll six splits passed the basic checks.")

    if not args.run_training:
        print("\nREAD-ONLY CHECK COMPLETE.")
        print("No image preprocessing, feature extraction, training, or files were written.")
        print("To explicitly start training, use --run-training.")
        return

    # Refuse to overwrite an existing fair-SVM result directory.
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty: {args.output_dir}. "
            "Choose a new output directory to protect existing results."
        )

    hog_cfg = HOGConfig()
    print("\nExtracting HOG features using the existing experiment preprocessing...")

    features = []
    for i, sample in enumerate(samples, start=1):
        image_path = BASE_DIR / sample.relative_path
        hog_vector, _ = _load_single_hog_and_rgb(
            image_path, hog_cfg, 96, 96
        )
        features.append(hog_vector)

        if i % 25 == 0 or i == len(samples):
            print(f"Processed {i}/{len(samples)} images")

    X_all = np.asarray(features, dtype=np.float32)
    y_all = np.asarray(
        [class_to_idx[sample.class_label] for sample in samples],
        dtype=np.int32,
    )

    print("HOG feature matrix:", X_all.shape)

    results = []

    for fold in folds:
        inner_train, inner_val, val_info = inspect_inner_val_split(
            samples,
            fold.train_indices,
            required_classes=classes,
            require_full_coverage=True,
        )

        print(f"\nTraining {fold.fold_name} | held-out {fold.held_out_signer}")

        start = time.perf_counter()
        model, model_info = train_hog_svm(
            X_all[inner_train],
            y_all[inner_train],
            classes,
            kernel="rbf",
            C=10.0,
            gamma="scale",
            tune_hyperparameters=False,
            hog_config=hog_cfg,
        )
        training_seconds = time.perf_counter() - start

        start = time.perf_counter()
        predictions, _ = predict_hog_svm(
            model,
            X_all[fold.test_indices],
            classes,
        )
        prediction_seconds = time.perf_counter() - start

        metrics = compute_evaluation_metrics(
            y_all[fold.test_indices],
            predictions,
            classes,
            training_time_sec=training_seconds,
            prediction_time_sec=prediction_seconds,
        )

        record = {
            "fold_id": fold.fold_id,
            "fold_name": fold.fold_name,
            "held_out_signer": fold.held_out_signer,
            "train_count": len(inner_train),
            "validation_count": len(inner_val),
            "test_count": len(fold.test_indices),
            "validation_info": val_info,
            "model_info": model_info,
            "metrics": metrics,
        }
        results.append(record)

        print(json.dumps(metrics, indent=2, default=json_default))

    args.output_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "experiment": "fair_svm_same_inner_split_as_cnn",
        "dataset": "ISLAN",
        "samples": len(samples),
        "class_count": len(classes),
        "classes": classes,
        "audit_stats": audit_stats,
        "configuration": {
            "kernel": "rbf",
            "C": 10.0,
            "gamma": "scale",
            "hyperparameter_tuning": False,
            "hog_config": {
                "image_width": hog_cfg.image_width,
                "image_height": hog_cfg.image_height,
                "block_size": hog_cfg.block_size,
                "block_stride": hog_cfg.block_stride,
                "cell_size": hog_cfg.cell_size,
                "nbins": hog_cfg.nbins,
            },
        },
        "folds": results,
    }

    json_path = args.output_dir / "fair_svm_results.json"
    csv_path = args.output_dir / "fair_svm_results.csv"

    json_path.write_text(
        json.dumps(payload, indent=2, default=json_default),
        encoding="utf-8",
    )

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "fold_id",
                "fold_name",
                "held_out_signer",
                "train_count",
                "validation_count",
                "test_count",
                "accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
                "training_time_sec",
                "prediction_time_sec",
            ],
        )
        writer.writeheader()

        for record in results:
            metrics = record["metrics"]
            writer.writerow({
                "fold_id": record["fold_id"],
                "fold_name": record["fold_name"],
                "held_out_signer": record["held_out_signer"],
                "train_count": record["train_count"],
                "validation_count": record["validation_count"],
                "test_count": record["test_count"],
                **metrics,
            })

    print("\n===== FAIR SVM COMPLETE =====")
    print("JSON:", json_path)
    print("CSV:", csv_path)


if __name__ == "__main__":
    main()
