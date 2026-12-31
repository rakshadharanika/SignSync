"""Safe, reproducible LOSO evaluation runner for ISLAN Static HOG+SVM vs 2D-CNN.

IMPORTANT SAFETY DEFAULT:
- Running this script WITHOUT `--run-training` performs ONLY read-only
  configuration, manifest, path, fold-eligibility, and disk-space validation.
  It performs NO preprocessing, NO feature extraction, NO training, and writes
  NO files.
- Training starts ONLY when `--run-training` is explicitly passed.

Reuses all existing experiment modules (no duplicate pipeline or evaluator):
- `backend.experiments.static_dataset` (manifest filter, 60-class map, LOSO folds)
- `backend.experiments.svm_hog` (OpenCV HOG + StandardScaler + SVC)
- `backend.experiments.cnn2d_model` (lightweight Keras 2D-CNN, train-only aug)
- `backend.experiments.evaluator` (shared metrics, multi-fold aggregation, JSON/CSV)

Example usage (Windows 11, .venv):
    # Safe read-only validation (default):
    python -B -m backend.run_svm_vs_2dcnn_evaluation

    # Explicit training execution (run only when ready):
    python -B -m backend.run_svm_vs_2dcnn_evaluation --run-training
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from backend.config import BASE_DIR, DATASET_MANIFEST_FILE, MODELS_DIR, RANDOM_SEED
from backend.experiments.cnn2d_model import (
    CNN2DConfig,
    is_tensorflow_available,
    save_cnn2d,
    train_cnn2d,
)
from backend.experiments.evaluator import (
    COMPARISON_CSV_PATH,
    COMPARISON_JSON_PATH,
    build_model_result_record,
    compute_evaluation_metrics,
    save_comparison_results,
)
from backend.experiments.static_dataset import (
    EXPERIMENT_RESULTS_DIR,
    FOLDS_FILE,
    FoldAssignment,
    StaticSample,
    build_class_mapping,
    build_loso_folds,
    inspect_inner_val_split,
    load_static_islan_samples,
    save_fold_assignments,
    summarize_static_dataset,
)
from backend.experiments.svm_hog import (
    HOGConfig,
    extract_hog_features,
    predict_hog_svm,
    save_hog_svm,
    train_hog_svm,
)

MIN_DISK_FREE_MB = 200.0
DEFAULT_MODELS_DIR = MODELS_DIR / "experiments" / "loso_runs"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments with safe mode enabled by default."""
    parser = argparse.ArgumentParser(
        description=(
            "ISLAN Static Sign Comparison Runner: HOG + SVM vs Lightweight 2D-CNN. "
            "Runs read-only validation by default unless --run-training is explicitly passed."
        )
    )
    parser.add_argument(
        "--run-training",
        action="store_true",
        default=False,
        help="Explicitly authorize preprocessing, model training, and saving real results.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DATASET_MANIFEST_FILE,
        help="Path to dataset_manifest.csv (default: data/interim/dataset_manifest.csv).",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=None,
        help=(
            "Optional root for processed ISLAN images. When supplied, manifest paths "
            "under data/raw/ISLAN are mapped beneath this directory."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=EXPERIMENT_RESULTS_DIR,
        help="Directory for comparison JSON/CSV/folds outputs.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Directory where per-fold trained models would be saved.",
    )
    parser.add_argument(
        "--folds",
        nargs="+",
        type=int,
        default=None,
        help="Optional subset of LOSO fold IDs to evaluate (e.g. --folds 0 1).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=60,
        help="Max epochs for 2D-CNN per fold (default: 60, early stopping patience=12).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="CPU-friendly batch size for 2D-CNN (default: 16).",
    )
    parser.add_argument(
        "--svm-kernel",
        choices=["linear", "rbf", "poly", "sigmoid"],
        default="rbf",
        help="SVM kernel (default: rbf).",
    )
    parser.add_argument(
        "--svm-c",
        type=float,
        default=10.0,
        help="SVM regularization parameter C (default: 10.0).",
    )
    parser.add_argument(
        "--tune-svm",
        action="store_true",
        default=False,
        help="Tune SVM hyperparameters using inner GroupKFold on training signers only.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help=f"Random seed for reproducibility (default: {RANDOM_SEED}).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Allow overwriting existing comparison result files.",
    )
    parser.add_argument(
        "--save-fold-models",
        action="store_true",
        default=False,
        help="Persist trained model files for every fold (uses extra disk space).",
    )
    return parser.parse_args(argv)


def _validate_config(args: argparse.Namespace) -> None:
    """Fail loudly with clear messages on invalid runner configuration."""
    if args.epochs < 1 or args.epochs > 300:
        raise ValueError(f"--epochs must be between 1 and 300, got {args.epochs}.")
    if args.batch_size < 1 or args.batch_size > 128:
        raise ValueError(f"--batch-size must be between 1 and 128, got {args.batch_size}.")
    if args.svm_c <= 0:
        raise ValueError(f"--svm-c must be positive, got {args.svm_c}.")

    raw_dir = (BASE_DIR / "data" / "raw").resolve()
    for label, target in (("output-dir", args.output_dir), ("models-dir", args.models_dir)):
        try:
            target.resolve().relative_to(raw_dir)
        except ValueError:
            continue
        raise ValueError(f"Safety refusal: --{label} ('{target}') must NOT be inside data/raw/.")


def check_existing_results(output_dir: Path) -> List[Path]:
    """Return any existing comparison result files that would be overwritten."""
    candidates = [
        output_dir / COMPARISON_JSON_PATH.name,
        output_dir / COMPARISON_CSV_PATH.name,
        output_dir / FOLDS_FILE.name,
        output_dir / "experiment_config.json",
    ]
    return [p for p in candidates if p.exists()]


def get_free_disk_mb(target_path: Path) -> Optional[float]:
    """Safely estimate free disk space in MB for the drive hosting `target_path`."""
    probe = target_path.resolve()
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        usage = shutil.disk_usage(probe)
        return round(usage.free / (1024 * 1024), 2)
    except OSError:
        return None


def evaluate_fold_eligibility(
    samples: Sequence[StaticSample],
    fold: FoldAssignment,
    class_to_idx: Dict[str, int],
) -> Tuple[bool, List[str]]:
    """Verify whether a LOSO fold is eligible to train and evaluate both models.

    Checks:
    - Non-empty train and test splits
    - Zero index, signer, and SHA-256 leakage
    - At least 2 distinct classes in training split
    - Inner train/val signer split possible for 2D-CNN early stopping
    """
    reasons: List[str] = []
    if not fold.train_indices:
        reasons.append("Empty training split.")
    if not fold.test_indices:
        reasons.append("Empty test split.")
    if set(fold.train_indices) & set(fold.test_indices):
        reasons.append("Index overlap detected between train and test.")

    tr_signers = {samples[i].signer_id for i in fold.train_indices}
    te_signers = {samples[i].signer_id for i in fold.test_indices}
    if tr_signers & te_signers:
        reasons.append(f"Signer leakage detected: {sorted(tr_signers & te_signers)}.")

    tr_hashes = {samples[i].sha256_hash for i in fold.train_indices if samples[i].sha256_hash}
    te_hashes = {samples[i].sha256_hash for i in fold.test_indices if samples[i].sha256_hash}
    if tr_hashes & te_hashes:
        reasons.append(f"Duplicate SHA-256 leakage: {len(tr_hashes & te_hashes)} matching hashes.")

    tr_classes = {samples[i].class_label for i in fold.train_indices}
    if len(tr_classes) < 2:
        reasons.append(f"Training split has fewer than 2 classes ({len(tr_classes)}).")

    if len(tr_signers) < 2:
        reasons.append(
            f"Training split has fewer than 2 signers ({len(tr_signers)}); cannot build inner validation split."
        )

    # Verify paths map 1-to-1 with class_to_idx
    unknown_labels = [
        samples[i].class_label
        for i in (*fold.train_indices, *fold.test_indices)
        if samples[i].class_label not in class_to_idx
    ]
    if unknown_labels:
        reasons.append(f"Unmapped class labels found: {sorted(set(unknown_labels))[:5]}.")

    return (len(reasons) == 0), reasons


def build_experiment_config(args: argparse.Namespace) -> Dict[str, Any]:
    """Assemble transparent experiment metadata recorded alongside results."""
    hog_cfg = HOGConfig()
    cnn_cfg = CNN2DConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        use_augmentation=True,
    )
    return {
        "experiment": "svm_vs_2dcnn_islan_static",
        "scope": "Isolated static ISLAN image comparison only (HOG+SVM vs Lightweight 2D-CNN).",
        "excluded_models": ["mlp", "cnn1d"],
        "representation_note": (
            "SVM uses hand-crafted HOG features from grayscale images; 2D-CNN uses raw RGB "
            "pixels. Both are evaluated on the exact same underlying image files and LOSO folds."
        ),
        "random_seed": int(args.seed),
        "hog_config": asdict(hog_cfg),
        "image_loading_strategy": (
            "single_pass_shared_decode_with_jpeg_reduced_4x_and_letterbox_square_padding "
            "(decodes each image once; uses cv2.IMREAD_REDUCED_COLOR_4 for JPEGs with min side >= 1024 px; "
            "pads to square preserving aspect ratio with NO auto-rotation before resizing to 64x64 HOG / 96x96x3 RGB)"
        ),
        "validation_selection_strategy": (
            "full_coverage_signer_excluding_test "
            "(prefers sorted training signers covering all 60 classes; never selects test signer; "
            "never selects signer_6 when a full-coverage signer exists)"
        ),
        "svm_config": {
            "kernel": args.svm_kernel,
            "C": float(args.svm_c),
            "gamma": "scale",
            "class_weight": "balanced",
            "scaler": "StandardScaler (fitted on train fold only)",
            "inner_cv_tuning_requested": bool(args.tune_svm),
        },
        "cnn2d_config": asdict(cnn_cfg),
        "augmentation_note": (
            "Training-only augmentation (rotation, zoom, translation, contrast). "
            "Horizontal flip is DISABLED. Validation and test images are NEVER augmented."
        ),
        "manifest_path": str(args.manifest),
        "image_root": (
            str(args.image_root) if getattr(args, "image_root", None) is not None else None
        ),
        "image_source": (
            "processed_orientation_corrected"
            if getattr(args, "image_root", None) is not None
            else "original_raw_dataset"
        ),
        "output_dir": str(args.output_dir),
        "models_dir": str(args.models_dir),
        "save_fold_models": bool(args.save_fold_models),
        "requested_folds": list(args.folds) if args.folds is not None else "all",
    }


def resolve_sample_image_path(
    sample: StaticSample,
    project_root: Path = BASE_DIR,
    image_root: Optional[Path] = None,
) -> Path:
    """Resolve a manifest sample to raw or processed ISLAN image storage."""
    relative_path = Path(sample.relative_path)

    if image_root is None:
        return project_root / relative_path

    raw_prefix = Path("data/raw/ISLAN")
    try:
        dataset_relative_path = relative_path.relative_to(raw_prefix)
    except ValueError as exc:
        raise ValueError(
            f"Processed image mapping expects a manifest path beneath "
            f"'{raw_prefix}', got: {sample.relative_path}"
        ) from exc

    resolved_root = image_root if image_root.is_absolute() else project_root / image_root
    return resolved_root / dataset_relative_path


def validate_readiness(
    args: argparse.Namespace,
    *,
    project_root: Path = BASE_DIR,
    check_files_exist: bool = True,
) -> Dict[str, Any]:
    """Perform read-only readiness validation (NO image decoding, NO training, NO writes)."""
    _validate_config(args)

    samples, audit_stats = load_static_islan_samples(args.manifest)
    class_to_idx, idx_to_class = build_class_mapping(samples)
    summary = summarize_static_dataset(samples, class_to_idx)
    folds, fold_warnings = build_loso_folds(samples, class_to_idx)

    if args.folds is not None:
        valid_ids = {f.fold_id for f in folds}
        invalid_ids = [fid for fid in args.folds if fid not in valid_ids]
        if invalid_ids:
            raise ValueError(
                f"Invalid fold ID(s) requested: {invalid_ids}. Available fold IDs: {sorted(valid_ids)}."
            )
        selected_folds = [f for f in folds if f.fold_id in set(args.folds)]
    else:
        selected_folds = list(folds)

    missing_files: List[str] = []
    if check_files_exist:
        for sample in samples:
            full_path = resolve_sample_image_path(
                sample,
                project_root,
                getattr(args, "image_root", None),
            )
            if not full_path.exists():
                missing_files.append(sample.relative_path)

    fold_reports: List[Dict[str, Any]] = []
    eligible_count = 0
    for fold in selected_folds:
        ok, reasons = evaluate_fold_eligibility(samples, fold, class_to_idx)
        val_info: Optional[Dict[str, Any]] = None
        if ok:
            eligible_count += 1
            _, _, val_info = inspect_inner_val_split(
                samples,
                fold.train_indices,
                required_classes=sorted(class_to_idx.keys()),
            )
            if not val_info["is_full_coverage"]:
                fold_warnings.append(
                    f"Fold {fold.fold_id} ({fold.fold_name}): no full-coverage inner validation signer; "
                    f"selected {val_info['chosen_signer']} ({val_info['covered_class_count']}/"
                    f"{val_info['expected_class_count']} classes)."
                )
        fold_reports.append(
            {
                "fold_id": fold.fold_id,
                "fold_name": fold.fold_name,
                "held_out_signer": fold.held_out_signer,
                "train_samples": len(fold.train_indices),
                "test_samples": len(fold.test_indices),
                "missing_test_classes": fold.missing_test_classes,
                "missing_train_classes": fold.missing_train_classes,
                "eligible": ok,
                "ineligible_reasons": reasons,
                "is_signer_independent": fold.is_signer_independent,
                "inner_val_signer": val_info["chosen_signer"] if val_info else None,
                "inner_val_coverage": (
                    f"{val_info['covered_class_count']}/{val_info['expected_class_count']}"
                    if val_info
                    else None
                ),
                "inner_val_full_coverage": val_info["is_full_coverage"] if val_info else False,
            }
        )

    existing_results = check_existing_results(args.output_dir)
    free_mb = get_free_disk_mb(args.output_dir)
    disk_warning = None
    if free_mb is not None and free_mb < MIN_DISK_FREE_MB:
        disk_warning = f"Low disk space ({free_mb} MB free; recommend >= {MIN_DISK_FREE_MB} MB)."

    errors: List[str] = []
    if missing_files:
        errors.append(
            f"{len(missing_files)} referenced image file(s) missing on disk (first: {missing_files[0]})."
        )
    if eligible_count == 0:
        errors.append("No eligible LOSO folds available for training.")
    if existing_results and args.run_training and not args.overwrite:
        names = ", ".join(p.name for p in existing_results)
        errors.append(
            f"Existing result file(s) found ({names}). Pass --overwrite explicitly to replace them."
        )

    return {
        "ready": len(errors) == 0,
        "errors": errors,
        "config": build_experiment_config(args),
        "audit_stats": audit_stats,
        "summary": summary,
        "class_to_idx": class_to_idx,
        "idx_to_class": idx_to_class,
        "samples": samples,
        "selected_folds": selected_folds,
        "fold_reports": fold_reports,
        "fold_warnings": fold_warnings,
        "missing_files_count": len(missing_files),
        "existing_results": [str(p) for p in existing_results],
        "free_disk_mb": free_mb,
        "disk_warning": disk_warning,
        "tensorflow_available": is_tensorflow_available(),
    }


def _choose_cv2_imread_flag(path: Path) -> int:
    """Choose a memory-safe OpenCV imread flag without shrinking small images.

    For large JPEGs (e.g., ISLAN 4608x3456 photos), `IMREAD_REDUCED_COLOR_4` decodes
    directly to ~1152x864 via libjpeg DCT scaling — ~16x less uncompressed RAM per image
    while remaining >12x larger than 96x96 (CNN) and >18x larger than 64x64 (HOG).
    """
    import cv2  # type: ignore

    if path.suffix.lower() not in {".jpg", ".jpeg"}:
        return cv2.IMREAD_COLOR

    try:
        from PIL import Image  # type: ignore

        with Image.open(path) as img:
            width, height = img.size
        if min(width, height) >= 1024:
            return cv2.IMREAD_REDUCED_COLOR_4
    except Exception:
        pass
    return cv2.IMREAD_COLOR


def letterbox_pad_to_square(
    bgr: np.ndarray,
    pad_value: Tuple[int, int, int] = (128, 128, 128),
) -> np.ndarray:
    """Pad shorter side with neutral gray to preserve aspect ratio (NO auto-rotation)."""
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


def _load_single_hog_and_rgb(
    path: Path,
    hog_cfg: HOGConfig,
    cnn_width: int,
    cnn_height: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Decode ONE image once, letterbox-pad to square, and extract both HOG + RGB arrays.

    Avoids decoding every 16 MP ISLAN JPEG twice, prevents stretching portrait/landscape
    hand shapes, and does NOT auto-rotate images.
    """
    import cv2  # type: ignore

    flag = _choose_cv2_imread_flag(path)
    bgr = cv2.imread(str(path), flag)
    if bgr is None or bgr.size == 0:
        raise ValueError(f"Failed to read image: {path}")

    try:
        squared = letterbox_pad_to_square(bgr)
        hog_vec = extract_hog_features(squared, config=hog_cfg)
        resized = cv2.resize(squared, (cnn_width, cnn_height), interpolation=cv2.INTER_AREA)
        rgb_thumb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    finally:
        del bgr

    if not np.isfinite(hog_vec).all():
        raise ValueError(f"Non-finite HOG features extracted from image: {path}")
    return hog_vec, rgb_thumb


def load_compact_representations(
    samples: Sequence[StaticSample],
    project_root: Path,
    hog_cfg: HOGConfig,
    cnn_cfg: CNN2DConfig,
    *,
    progress_every: int = 25,
    image_root: Optional[Path] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load pre-allocated compact HOG and RGB arrays in a single pass with progress output.

    Memory footprint for 350 ISLAN images:
    - HOG float32 (350 x 1764):  ~2.47 MB
    - RGB uint8   (350 x 96x96x3): ~9.68 MB
    Total steady-state RAM: ~12.15 MB (no duplicate Python lists or np.stack copies).
    """
    n_samples = len(samples)
    if n_samples == 0:
        raise ValueError("Cannot load representations from an empty sample list.")

    hog_dim = hog_cfg.descriptor_length()
    hog_features = np.empty((n_samples, hog_dim), dtype=np.float32)
    rgb_compact = np.empty(
        (n_samples, cnn_cfg.image_height, cnn_cfg.image_width, cnn_cfg.channels),
        dtype=np.uint8,
    )

    t_start = time.perf_counter()
    print(
        f"Loading compact HOG ({hog_cfg.image_width}x{hog_cfg.image_height}) + "
        f"RGB ({cnn_cfg.image_width}x{cnn_cfg.image_height}x{cnn_cfg.channels}) "
        f"for {n_samples} images (single-pass shared decode)...",
        flush=True,
    )
    for idx, sample in enumerate(samples):
        img_path = resolve_sample_image_path(sample, project_root, image_root)
        hog_vec, rgb_thumb = _load_single_hog_and_rgb(
            img_path, hog_cfg, cnn_cfg.image_width, cnn_cfg.image_height
        )
        hog_features[idx] = hog_vec
        rgb_compact[idx] = rgb_thumb

        done = idx + 1
        if done == 1 or done % progress_every == 0 or done == n_samples:
            elapsed = time.perf_counter() - t_start
            print(f"  [{done:>3}/{n_samples}] decoded ({elapsed:.1f}s elapsed)", flush=True)

    return hog_features, rgb_compact


def _make_skipped_record(
    *,
    model_id: str,
    model_name: str,
    class_mapping: Dict[str, int],
    fold: FoldAssignment,
    reasons: Sequence[str],
) -> Dict[str, Any]:
    return {
        "record_type": "fold",
        "status": "skipped",
        "model_id": model_id,
        "model_name": model_name,
        "dataset_name": "ISLAN_static",
        "class_mapping": dict(class_mapping),
        "evaluation_fold": fold.fold_name,
        "train_samples": len(fold.train_indices),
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
        "warnings_and_limitations": list(reasons),
    }


def run_evaluation(
    args: argparse.Namespace,
    *,
    project_root: Path = BASE_DIR,
) -> Dict[str, Any]:
    """Execute real LOSO training & evaluation ONLY when `--run-training` is explicitly set."""
    if not args.run_training:
        raise RuntimeError(
            "Safety refusal: run_evaluation() cannot start without --run-training."
        )

    readiness = validate_readiness(args, project_root=project_root, check_files_exist=True)
    if not readiness["ready"]:
        raise RuntimeError(
            "Pre-training validation failed: " + " | ".join(readiness["errors"])
        )

    samples: List[StaticSample] = readiness["samples"]
    class_to_idx: Dict[str, int] = readiness["class_to_idx"]
    classes = [cls for cls, _ in sorted(class_to_idx.items(), key=lambda kv: kv[1])]
    selected_folds: List[FoldAssignment] = readiness["selected_folds"]
    fold_warnings: List[str] = list(readiness["fold_warnings"])

    hog_cfg = HOGConfig()
    cnn_cfg = CNN2DConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        use_augmentation=True,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    folds_out = args.output_dir / FOLDS_FILE.name
    save_fold_assignments(
        selected_folds,
        class_to_idx,
        readiness["audit_stats"],
        fold_warnings,
        output_path=folds_out,
    )

    config_out = args.output_dir / "experiment_config.json"
    config_payload = {
        **readiness["config"],
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    config_out.write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    # Single-pass shared decode into pre-allocated compact arrays (~2.5 MB HOG + ~9.7 MB RGB uint8)
    hog_features, rgb_compact = load_compact_representations(
        samples,
        project_root,
        hog_cfg,
        cnn_cfg,
        progress_every=25,
        image_root=getattr(args, "image_root", None),
    )
    y_all = np.array([class_to_idx[s.class_label] for s in samples], dtype=np.int32)
    groups_all = np.array([s.signer_id for s in samples], dtype=object)

    all_records: List[Dict[str, Any]] = []
    json_out = args.output_dir / COMPARISON_JSON_PATH.name
    csv_out = args.output_dir / COMPARISON_CSV_PATH.name

    for fold in selected_folds:
        eligible, reasons = evaluate_fold_eligibility(samples, fold, class_to_idx)
        print(f"\n=== Fold {fold.fold_id}: {fold.fold_name} (eligible={eligible}) ===")
        if not eligible:
            print(f"  SKIPPED: {'; '.join(reasons)}")
            all_records.append(
                _make_skipped_record(
                    model_id="hog_svm",
                    model_name="SVM (HOG Features)",
                    class_mapping=class_to_idx,
                    fold=fold,
                    reasons=reasons,
                )
            )
            all_records.append(
                _make_skipped_record(
                    model_id="cnn2d",
                    model_name="2D-CNN (Static RGB Images)",
                    class_mapping=class_to_idx,
                    fold=fold,
                    reasons=reasons,
                )
            )
            continue

        tr_idx = np.asarray(fold.train_indices, dtype=np.int32)
        te_idx = np.asarray(fold.test_indices, dtype=np.int32)
        fold_notes: List[str] = []
        if fold.missing_test_classes:
            fold_notes.append(
                f"{len(fold.missing_test_classes)} class(es) absent from test set: "
                + ", ".join(fold.missing_test_classes[:12])
            )

        # ---- Model 1: HOG + SVM ----
        print(f"  [SVM] Training on {len(tr_idx)} samples, testing on {len(te_idx)}...")
        t0 = time.perf_counter()
        svm_model, svm_meta = train_hog_svm(
            hog_features[tr_idx],
            y_all[tr_idx],
            classes,
            kernel=args.svm_kernel,
            C=args.svm_c,
            train_groups=groups_all[tr_idx] if args.tune_svm else None,
            tune_hyperparameters=args.tune_svm,
            hog_config=hog_cfg,
        )
        svm_train_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        svm_pred, _ = predict_hog_svm(svm_model, hog_features[te_idx], classes)
        svm_pred_sec = time.perf_counter() - t1

        svm_metrics = compute_evaluation_metrics(
            y_all[te_idx],
            svm_pred,
            classes,
            training_time_sec=svm_train_sec,
            prediction_time_sec=svm_pred_sec,
        )
        if args.save_fold_models:
            save_hog_svm(
                svm_model,
                svm_meta,
                model_path=args.models_dir / f"hog_svm_{fold.fold_name}.joblib",
                meta_path=args.models_dir / f"hog_svm_{fold.fold_name}_meta.json",
            )
        all_records.append(
            build_model_result_record(
                model_name="SVM (HOG Features)",
                model_id="hog_svm",
                dataset_name="ISLAN_static",
                class_mapping=class_to_idx,
                evaluation_fold=fold.fold_name,
                train_samples=len(tr_idx),
                test_samples=len(te_idx),
                metrics=svm_metrics,
                confusion_matrix_location=str(json_out),
                warnings_and_limitations=fold_notes,
            )
        )
        del svm_model

        # ---- Model 2: Lightweight 2D-CNN ----
        if not readiness["tensorflow_available"]:
            skip_msg = ["TensorFlow is not installed in the active environment."]
            print(f"  [2D-CNN] SKIPPED: {skip_msg[0]}")
            all_records.append(
                _make_skipped_record(
                    model_id="cnn2d",
                    model_name="2D-CNN (Static RGB Images)",
                    class_mapping=class_to_idx,
                    fold=fold,
                    reasons=skip_msg,
                )
            )
        else:
            from backend.experiments.cnn2d_model import predict_cnn2d

            in_tr, in_val, val_info = inspect_inner_val_split(
                samples,
                fold.train_indices,
                required_classes=classes,
            )
            val_signer = val_info["chosen_signer"]
            print(
                f"  [2D-CNN] Inner train={len(in_tr)}, inner val={len(in_val)} "
                f"({val_signer}, coverage {val_info['covered_class_count']}/{val_info['expected_class_count']}), "
                f"test={len(te_idx)} ({fold.held_out_signer})..."
            )
            ckpt_path = (
                args.models_dir / f"cnn2d_{fold.fold_name}_best.keras"
                if args.save_fold_models
                else None
            )
            t2 = time.perf_counter()
            cnn_model, cnn_meta = train_cnn2d(
                rgb_compact[in_tr],
                y_all[in_tr],
                classes,
                X_val=rgb_compact[in_val],
                y_val=y_all[in_val],
                checkpoint_path=ckpt_path,
                config=cnn_cfg,
            )
            cnn_train_sec = time.perf_counter() - t2

            t3 = time.perf_counter()
            cnn_pred, _ = predict_cnn2d(cnn_model, rgb_compact[te_idx], config=cnn_cfg)
            cnn_pred_sec = time.perf_counter() - t3

            cnn_metrics = compute_evaluation_metrics(
                y_all[te_idx],
                cnn_pred,
                classes,
                training_time_sec=cnn_train_sec,
                prediction_time_sec=cnn_pred_sec,
            )
            if args.save_fold_models:
                save_cnn2d(
                    cnn_model,
                    cnn_meta,
                    model_path=args.models_dir / f"cnn2d_{fold.fold_name}.keras",
                    meta_path=args.models_dir / f"cnn2d_{fold.fold_name}_meta.json",
                )
            cnn_notes = list(fold_notes) + [
                f"Inner validation signer for early stopping: {val_signer} "
                f"({val_info['covered_class_count']}/{val_info['expected_class_count']} classes; "
                "test signer untouched)."
            ]
            if not val_info["is_full_coverage"]:
                cnn_notes.append(
                    f"Inner validation signer '{val_signer}' missing {len(val_info['missing_classes'])} class(es)."
                )
            all_records.append(
                build_model_result_record(
                    model_name="2D-CNN (Static RGB Images)",
                    model_id="cnn2d",
                    dataset_name="ISLAN_static",
                    class_mapping=class_to_idx,
                    evaluation_fold=fold.fold_name,
                    train_samples=len(tr_idx),
                    test_samples=len(te_idx),
                    metrics=cnn_metrics,
                    confusion_matrix_location=str(json_out),
                    warnings_and_limitations=cnn_notes,
                    validation_info=val_info,
                    training_history=cnn_meta.get("training_history"),
                )
            )
            del cnn_model
            import tensorflow as tf  # type: ignore

            tf.keras.backend.clear_session()

        gc.collect()

    save_comparison_results(
        all_records,
        json_path=json_out,
        csv_path=csv_out,
        dataset_name="ISLAN_static",
        evaluation_strategy="leave_one_signer_out",
        class_mapping=class_to_idx,
        warnings=fold_warnings,
    )
    print(f"\nSaved comparison results to: {json_out} and {csv_out}")
    return {"json_path": str(json_out), "csv_path": str(csv_out), "records_count": len(all_records)}


def _print_readiness_report(report: Dict[str, Any]) -> None:
    s = report["summary"]
    a = report["audit_stats"]
    print("=== SignSpeak SVM (HOG) vs 2D-CNN Pre-Training Validation (SAFE MODE) ===")
    print(f"Manifest:             {report['config']['manifest_path']}")
    print(f"Included static imgs: {s['total_samples']} | Classes: {s['num_classes']}")
    print(
        f"  Single-Handed: {len(s['alphabet_single_classes'])} | "
        f"Double-Handed: {len(s['alphabet_double_classes'])} | "
        f"Numbers: {len(s['number_classes'])} ({s['number_classes']})"
    )
    print(
        f"Excluded -> Videos: {a['excluded_videos']} | Duplicates: {a['excluded_duplicates']} | "
        f"Uncertain: {a['excluded_uncertain']} | Other datasets: {a['excluded_other_datasets']}"
    )
    print(f"Missing files:        {report['missing_files_count']}")
    print(f"TensorFlow available: {report['tensorflow_available']}")
    print(f"Free disk space:      {report['free_disk_mb']} MB" if report["free_disk_mb"] is not None else "Free disk space:      unknown")
    print(f"Existing results:     {len(report['existing_results'])}")
    print("\nExperiment Configuration:")
    print(json.dumps(report["config"], indent=2))
    print("\nLOSO Fold Eligibility:")
    for f in report["fold_reports"]:
        status = "ELIGIBLE" if f["eligible"] else f"INELIGIBLE ({'; '.join(f['ineligible_reasons'])})"
        missing = f" | missing test classes: {len(f['missing_test_classes'])}" if f["missing_test_classes"] else ""
        val_note = (
            f" | val={f['inner_val_signer']} ({f['inner_val_coverage']})"
            if f.get("inner_val_signer")
            else ""
        )
        print(
            f"  Fold {f['fold_id']} ({f['fold_name']}): train={f['train_samples']}, "
            f"test={f['test_samples']}{val_note} -> {status}{missing}"
        )
    if report["fold_warnings"]:
        print("\nWarnings:")
        for w in report["fold_warnings"]:
            print(f"  - {w}")
    if report["disk_warning"]:
        print(f"  - {report['disk_warning']}")
    if report["errors"]:
        print("\nValidation Errors:")
        for e in report["errors"]:
            print(f"  [ERROR] {e}")
    print(
        "\nSAFE MODE: No preprocessing, feature extraction, training, or result files "
        "were created. Re-run with --run-training ONLY when you are ready to start."
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        args = parse_args(argv)
        if not args.run_training:
            report = validate_readiness(args, check_files_exist=True)
            _print_readiness_report(report)
            return 0 if report["ready"] else 1

        run_evaluation(args)
        return 0
    except Exception as exc:
        print(f"[ERROR] {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
