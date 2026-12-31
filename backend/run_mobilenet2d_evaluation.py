"""Safe MobileNetV2 transfer-learning pilot for ISLAN static signs.

Default mode: read-only dataset and fold validation.
Training requires the explicit --run-training flag.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from backend.config import BASE_DIR, DATASET_MANIFEST_FILE
from backend.experiments.cnn2d_model import CNN2DConfig
from backend.experiments.static_dataset import inspect_inner_val_split
from backend.experiments.svm_hog import HOGConfig
from backend.run_svm_vs_2dcnn_evaluation import (
    load_compact_representations,
    parse_args as parse_existing_args,
    validate_readiness,
)
from backend.experiments.mobilenet2d_model import (
    predict_mobilenet2d,
    save_mobilenet2d,
    train_mobilenet2d,
)


DEFAULT_OUTPUT_DIR = BASE_DIR / "evaluation_results" / "mobilenet2d_pilot"


def parse_pilot_args(argv=None):
    parser = argparse.ArgumentParser(
        description="ISLAN MobileNetV2 one-fold transfer-learning pilot."
    )
    parser.add_argument("--run-training", action="store_true", default=False)
    parser.add_argument("--overwrite", action="store_true", default=False)
    parser.add_argument("--manifest", type=Path, default=DATASET_MANIFEST_FILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--fold-id", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args(argv)


def build_existing_args(pilot_args):
    argv = [
        "--output-dir", str(pilot_args.output_dir),
        "--models-dir", str(pilot_args.output_dir / "models"),
        "--manifest", str(pilot_args.manifest),
        "--folds", str(pilot_args.fold_id),
        "--epochs", str(pilot_args.epochs),
        "--batch-size", str(pilot_args.batch_size),
    ]

    if pilot_args.run_training:
        argv.append("--run-training")
    if pilot_args.overwrite:
        argv.append("--overwrite")

    return parse_existing_args(argv)


def print_safe_report(report, output_dir, fold_id):
    summary = report["summary"]

    print("\n=== MobileNetV2 Pilot: SAFE MODE ===")
    print("No image decoding, training, or file writing was performed.")
    print(f"Dataset images:       {summary['total_samples']}")
    print(f"Classes:              {summary['num_classes']}")
    print(f"Missing image files:  {report['missing_files_count']}")
    print(f"TensorFlow available: {report['tensorflow_available']}")
    print(f"Output directory:     {output_dir}")
    print(f"Selected fold:        {fold_id}")

    for fold in report["fold_reports"]:
        print("\nFold information:")
        print(f"  Held-out signer:    {fold['held_out_signer']}")
        print(f"  Outer train count:  {fold['train_samples']}")
        print(f"  Test count:         {fold['test_samples']}")
        print(f"  Validation signer:  {fold['inner_val_signer']}")
        print(f"  Validation coverage:{fold['inner_val_coverage']}")
        print(f"  Eligible:           {fold['eligible']}")

    if report["errors"]:
        print("\nValidation errors:")
        for error in report["errors"]:
            print(" -", error)

    print("\nSAFE MODE COMPLETE. No files were created.")


def run_pilot(pilot_args):
    existing_args = build_existing_args(pilot_args)

    report = validate_readiness(
        existing_args,
        project_root=BASE_DIR,
        check_files_exist=True,
    )

    print_safe_report(report, pilot_args.output_dir, pilot_args.fold_id)

    if not report["ready"]:
        raise RuntimeError("Readiness validation failed. Training was not started.")

    if not pilot_args.run_training:
        return 0

    output_dir = pilot_args.output_dir
    model_path = output_dir / "mobilenet2d_fold1.keras"
    result_path = output_dir / "mobilenet2d_fold1_results.json"

    existing = [p for p in (model_path, result_path) if p.exists()]
    if existing and not pilot_args.overwrite:
        raise FileExistsError(
            "Pilot output already exists: "
            + ", ".join(str(p) for p in existing)
            + ". Use --overwrite only if you intend to replace it."
        )

    samples = report["samples"]
    class_to_idx = report["class_to_idx"]
    classes = [name for name, _ in sorted(class_to_idx.items(), key=lambda item: item[1])]
    fold = report["selected_folds"][0]

    train_indices, val_indices, val_info = inspect_inner_val_split(
        samples,
        fold.train_indices,
        required_classes=classes,
    )

    if not val_info["is_full_coverage"]:
        raise RuntimeError("Validation signer does not cover all classes. Training stopped.")

    print("\nLoading images using the existing memory-conscious loader...")
    _, rgb_images = load_compact_representations(
        samples,
        BASE_DIR,
        HOGConfig(),
        CNN2DConfig(),
        progress_every=25,
    )

    y_all = np.asarray(
        [class_to_idx[sample.class_label] for sample in samples],
        dtype=np.int32,
    )

    print("\n=== Pilot split ===")
    print(f"Training images:   {len(train_indices)}")
    print(f"Validation images: {len(val_indices)}")
    print(f"Testing images:    {len(fold.test_indices)}")
    print(f"Training signer IDs: {sorted({samples[i].signer_id for i in train_indices})}")
    print(f"Validation signer: {val_info['chosen_signer']}")
    print(f"Test signer:       {fold.held_out_signer}")

    print("\nStarting MobileNetV2 training because --run-training was explicitly supplied.")

    model, history = train_mobilenet2d(
        rgb_images[np.asarray(train_indices)],
        y_all[np.asarray(train_indices)],
        len(classes),
        X_val=rgb_images[np.asarray(val_indices)],
        y_val=y_all[np.asarray(val_indices)],
        epochs=pilot_args.epochs,
        batch_size=pilot_args.batch_size,
    )

    test_indices = np.asarray(fold.test_indices, dtype=np.int32)

    predictions, probabilities = predict_mobilenet2d(
        model,
        rgb_images[test_indices],
    )

    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        precision_recall_fscore_support,
    )

    y_true = y_all[test_indices]
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        predictions,
        labels=np.arange(len(classes)),
        average="macro",
        zero_division=0,
    )

    accuracy = accuracy_score(y_true, predictions)

    save_mobilenet2d(model, model_path)

    result = {
        "experiment": "mobilenet2d_islan_static_pilot",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "fold_id": fold.fold_id,
        "held_out_signer": fold.held_out_signer,
        "validation_signer": val_info["chosen_signer"],
        "class_mapping": class_to_idx,
        "train_samples": len(train_indices),
        "validation_samples": len(val_indices),
        "test_samples": len(test_indices),
        "accuracy": float(accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "confusion_matrix": confusion_matrix(
            y_true,
            predictions,
            labels=np.arange(len(classes)),
        ).tolist(),
        "classes": classes,
        "training_history": history,
        "prediction_class_count": int(len(np.unique(predictions))),
        "mean_max_probability": float(np.mean(np.max(probabilities, axis=1))),
        "model_path": str(model_path),
        "note": (
            "Exploratory one-fold pilot. Do not compare this single-fold score "
            "directly with the six-fold aggregate SVM and 2D-CNN scores."
        ),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("\n=== MobileNetV2 Pilot Results ===")
    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Macro precision:   {precision:.4f}")
    print(f"Macro recall:      {recall:.4f}")
    print(f"Macro F1:          {f1:.4f}")
    print(f"Predicted classes: {len(np.unique(predictions))}/{len(classes)}")
    print(f"Model saved:       {model_path}")
    print(f"Results saved:     {result_path}")

    return 0


def main(argv=None):
    try:
        args = parse_pilot_args(argv)
        return run_pilot(args)
    except Exception as exc:
        print(f"\n[ERROR] {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
