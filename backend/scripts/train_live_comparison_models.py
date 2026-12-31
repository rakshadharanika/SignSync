"""Train and save deployment HOG+SVM and 2D-CNN models for Live Model Comparison.

Strictly protects:
- `data/raw/` (read-only; uses orientation-corrected `data/processed/ISLAN_orientation_corrected`)
- `evaluation_results/` (never touched; historical LOSO results remain unchanged)

Saves deployment artifacts ONLY to:
- `models/experiments/islan_hog_svm.joblib`
- `models/experiments/islan_hog_svm_metadata.json`
- `models/experiments/islan_cnn2d.keras`
- `models/experiments/islan_cnn2d_metadata.json`

Usage (from project root with .venv):
    python -B -m backend.scripts.train_live_comparison_models
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import numpy as np

from backend.config import BASE_DIR, DATASET_MANIFEST_FILE
from backend.experiments.cnn2d_model import (
    CNN2D_META_PATH,
    CNN2D_MODEL_PATH,
    CNN2DConfig,
    predict_cnn2d,
    save_cnn2d,
    train_cnn2d,
)
from backend.experiments.static_dataset import (
    build_class_mapping,
    inspect_inner_val_split,
    load_static_islan_samples,
    summarize_static_dataset,
)
from backend.experiments.svm_hog import (
    HOG_SVM_META_PATH,
    HOG_SVM_MODEL_PATH,
    HOGConfig,
    predict_hog_svm,
    save_hog_svm,
    train_hog_svm,
)
from backend.run_svm_vs_2dcnn_evaluation import load_compact_representations

IMAGE_ROOT = Path("data/processed/ISLAN_orientation_corrected")


def main() -> int:
    t_all = time.perf_counter()

    samples, audit_stats = load_static_islan_samples(DATASET_MANIFEST_FILE)
    class_to_idx, _ = build_class_mapping(samples)
    classes = [cls for cls, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]
    summary = summarize_static_dataset(samples, class_to_idx)

    hog_cfg = HOGConfig()
    cnn_cfg = CNN2DConfig(
        epochs=60,
        batch_size=16,
        early_stopping_patience=12,
        use_augmentation=True,
    )

    print(
        f"Loaded {len(samples)} static ISLAN samples across {len(classes)} classes "
        f"from image root: {IMAGE_ROOT}",
        flush=True,
    )
    print(f"Signer counts: {summary['signer_counts']}", flush=True)

    # Single-pass shared decode using exact training preprocessing
    hog_features, rgb_compact = load_compact_representations(
        samples,
        BASE_DIR,
        hog_cfg,
        cnn_cfg,
        progress_every=50,
        image_root=IMAGE_ROOT,
    )
    y_all = np.asarray([class_to_idx[s.class_label] for s in samples], dtype=np.int32)

    # ------------------------------------------------------------------
    # 1. Train & Save Deployment HOG + SVM (all 350 eligible samples)
    # ------------------------------------------------------------------
    print("\n[1/2] Training deployment HOG + SVM on all 350 eligible samples...", flush=True)
    t_svm = time.perf_counter()
    svm_model, svm_meta = train_hog_svm(
        hog_features,
        y_all,
        classes,
        kernel="rbf",
        C=10.0,
        gamma="scale",
        tune_hyperparameters=False,
        hog_config=hog_cfg,
    )
    svm_train_sec = round(time.perf_counter() - t_svm, 4)

    svm_pred_train, _ = predict_hog_svm(svm_model, hog_features, classes)
    svm_train_acc = round(float(np.mean(svm_pred_train == y_all)), 4)

    svm_meta.update(
        {
            "artifact_role": "live_comparison_deployment_model",
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "dataset_name": "ISLAN_static",
            "image_source": "processed_orientation_corrected",
            "image_root": str(IMAGE_ROOT),
            "padding": "letterbox_square_gray_128_no_autorotate",
            "audit_stats": audit_stats,
            "class_mapping": class_to_idx,
            "signer_counts": summary["signer_counts"],
            "class_counts": summary["class_counts"],
            "train_samples": int(len(samples)),
            "training_duration_sec": svm_train_sec,
            "in_sample_training_accuracy": svm_train_acc,
            "metric_note": (
                "in_sample_training_accuracy is measured on the deployment training data only. "
                "It is NOT Leave-One-Signer-Out (LOSO) unseen-signer test accuracy. "
                "Refer to evaluation_results/ for historical six-fold LOSO metrics."
            ),
        }
    )
    svm_path, svm_meta_path = save_hog_svm(
        svm_model,
        svm_meta,
        model_path=HOG_SVM_MODEL_PATH,
        meta_path=HOG_SVM_META_PATH,
    )
    print(
        f"Saved HOG + SVM to {svm_path} ({svm_path.stat().st_size / 1024:.1f} KB) | "
        f"train_time={svm_train_sec}s | in_sample_train_acc={svm_train_acc:.4f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 2. Train & Save Deployment 2D-CNN (290 train, 60 full-coverage val)
    # ------------------------------------------------------------------
    all_indices = list(range(len(samples)))
    train_idx, val_idx, val_info = inspect_inner_val_split(
        samples,
        all_indices,
        required_classes=classes,
        require_full_coverage=True,
    )
    train_idx_arr = np.asarray(train_idx, dtype=np.int32)
    val_idx_arr = np.asarray(val_idx, dtype=np.int32)

    print(
        f"\n[2/2] Training deployment 2D-CNN: train={len(train_idx)} samples, "
        f"val={len(val_idx)} samples ({val_info['chosen_signer']}, full coverage "
        f"{val_info['covered_class_count']}/{val_info['expected_class_count']})...",
        flush=True,
    )
    ckpt_path = CNN2D_MODEL_PATH.parent / "_tmp_cnn2d_best.keras"
    t_cnn = time.perf_counter()
    cnn_model, cnn_meta = train_cnn2d(
        rgb_compact[train_idx_arr],
        y_all[train_idx_arr],
        classes,
        X_val=rgb_compact[val_idx_arr],
        y_val=y_all[val_idx_arr],
        checkpoint_path=ckpt_path,
        config=cnn_cfg,
    )
    cnn_train_sec = round(time.perf_counter() - t_cnn, 4)

    # Clean up temporary checkpoint file after restoring best weights in memory
    if ckpt_path.exists():
        try:
            ckpt_path.unlink()
        except OSError:
            pass

    cnn_pred_train, _ = predict_cnn2d(cnn_model, rgb_compact[train_idx_arr], config=cnn_cfg)
    cnn_pred_val, _ = predict_cnn2d(cnn_model, rgb_compact[val_idx_arr], config=cnn_cfg)
    cnn_train_acc = round(float(np.mean(cnn_pred_train == y_all[train_idx_arr])), 4)
    cnn_val_acc = round(float(np.mean(cnn_pred_val == y_all[val_idx_arr])), 4)

    cnn_meta.update(
        {
            "artifact_role": "live_comparison_deployment_model",
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "dataset_name": "ISLAN_static",
            "image_source": "processed_orientation_corrected",
            "image_root": str(IMAGE_ROOT),
            "padding": "letterbox_square_gray_128_no_autorotate",
            "normalization": "float32 [0.0, 1.0]",
            "audit_stats": audit_stats,
            "class_mapping": class_to_idx,
            "signer_counts": summary["signer_counts"],
            "class_counts": summary["class_counts"],
            "total_eligible_samples": int(len(samples)),
            "train_samples": int(len(train_idx)),
            "val_samples": int(len(val_idx)),
            "validation_info": val_info,
            "training_duration_sec": cnn_train_sec,
            "in_sample_training_accuracy": cnn_train_acc,
            "deployment_validation_accuracy": cnn_val_acc,
            "metric_note": (
                "in_sample_training_accuracy and deployment_validation_accuracy are from the "
                "deployment fit used for live inference only (early stopping on signer_1). "
                "They are NOT six-fold Leave-One-Signer-Out (LOSO) test accuracy. "
                "Refer to evaluation_results/ for historical six-fold LOSO metrics."
            ),
        }
    )
    cnn_path, cnn_meta_path = save_cnn2d(
        cnn_model,
        cnn_meta,
        model_path=CNN2D_MODEL_PATH,
        meta_path=CNN2D_META_PATH,
    )
    print(
        f"Saved 2D-CNN to {cnn_path} ({cnn_path.stat().st_size / 1024:.1f} KB) | "
        f"train_time={cnn_train_sec}s | epochs={cnn_meta['epochs_completed']} "
        f"(best={cnn_meta['best_epoch']}) | train_acc={cnn_train_acc:.4f} | val_acc={cnn_val_acc:.4f}",
        flush=True,
    )

    total_sec = round(time.perf_counter() - t_all, 2)
    print(f"\nDONE in {total_sec}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
