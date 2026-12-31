"""Unified, leak-free training and evaluation pipeline for SVM, MLP, and 1D-CNN.

Supports three explicit dataset modes:
- `combined` (default): Uses all preprocessed samples (ISLAN + INCLUDE).
  REAL video sequences are preserved for every video sample (e.g., ISLAN J/Z and
  INCLUDE words); image-only samples use replicated fixed windows for the
  1D-CNN so all three models share the exact same train/test split.
- `static_only`: Trains/evaluates strictly on static image samples.
- `dynamic_only`: Trains/evaluates strictly on REAL video sequence samples
  (`is_real_sequence == True`) for pure temporal benchmarking.

Guarantees:
- Shared train/test split indices across SVM, MLP, and 1D-CNN.
- Uses GroupShuffleSplit when signer_id/session_id groups have >=3 unique groups.
- Computes REAL held-out metrics only; never fabricates scores.
- Optional `models_dir` lets tests isolate outputs away from project `models/`.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from backend.config import (
    METRICS_FILE,
    MODEL_IDS,
    PROCESSED_METADATA_FILE,
    PROCESSED_SEQUENCE_FILE,
    PROCESSED_STATIC_FILE,
    RANDOM_SEED,
    SEQUENCE_LENGTH,
    ensure_directories,
)
from backend.ml.cnn1d_model import (
    CNN1D_META_PATH,
    CNN1D_MODEL_PATH,
    is_tensorflow_available,
    train_cnn1d,
)
from backend.ml.mlp_model import MLP_META_PATH, MLP_MODEL_PATH, train_mlp
from backend.ml.preprocessing_utils import static_vector_to_sequence
from backend.ml.svm_model import SVM_META_PATH, SVM_MODEL_PATH, train_svm

VALID_DATASET_MODES = ("combined", "static_only", "dynamic_only")


def _compute_real_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: List[str],
    training_time_sec: float,
    avg_predict_time_ms: float,
    model_path: Path,
) -> Dict[str, Any]:
    """Compute genuine scikit-learn evaluation metrics."""
    from sklearn.metrics import (  # type: ignore
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    label_indices = list(range(len(classes)))
    acc = float(accuracy_score(y_true, y_pred))
    prec_macro = float(
        precision_score(y_true, y_pred, labels=label_indices, average="macro", zero_division=0)
    )
    rec_macro = float(
        recall_score(y_true, y_pred, labels=label_indices, average="macro", zero_division=0)
    )
    f1_macro = float(
        f1_score(y_true, y_pred, labels=label_indices, average="macro", zero_division=0)
    )
    prec_weighted = float(
        precision_score(y_true, y_pred, labels=label_indices, average="weighted", zero_division=0)
    )
    rec_weighted = float(
        recall_score(y_true, y_pred, labels=label_indices, average="weighted", zero_division=0)
    )
    f1_weighted = float(
        f1_score(y_true, y_pred, labels=label_indices, average="weighted", zero_division=0)
    )
    cm = confusion_matrix(y_true, y_pred, labels=label_indices).tolist()

    size_bytes = model_path.stat().st_size if model_path.exists() else 0

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec_weighted, 4),
        "recall": round(rec_weighted, 4),
        "f1_score": round(f1_weighted, 4),
        "precision_macro": round(prec_macro, 4),
        "recall_macro": round(rec_macro, 4),
        "f1_macro": round(f1_macro, 4),
        "confusion_matrix": cm,
        "labels": classes,
        "test_samples": int(len(y_true)),
        "training_time_seconds": round(training_time_sec, 3),
        "prediction_time_ms": round(avg_predict_time_ms, 4),
        "model_size_kb": round(size_bytes / 1024, 2),
        "model_size_bytes": int(size_bytes),
    }


def _merge_groups_with_duplicates(
    n_samples: int,
    groups: Optional[np.ndarray],
    duplicate_groups: Optional[np.ndarray],
    sha256_hashes: Optional[np.ndarray],
) -> np.ndarray:
    """Build atomic split groups using union-find so exact duplicates NEVER split.

    Guarantees:
    - Any two samples sharing the same `sha256_hash` or non-empty `duplicate_group_id`
      are placed into the exact same group.
    - Any two samples sharing a `signer:` or `session:` group ID stay together.
    """
    parent = list(range(n_samples))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    def union_by_key(values: Optional[np.ndarray], ignore_empty: bool = True) -> None:
        if values is None or len(values) != n_samples:
            return
        seen: Dict[str, int] = {}
        for i, val in enumerate(values):
            key = str(val).strip()
            if ignore_empty and (not key or key.lower() == "none"):
                continue
            if key in seen:
                union(seen[key], i)
            else:
                seen[key] = i

    union_by_key(groups, ignore_empty=True)
    union_by_key(duplicate_groups, ignore_empty=True)
    union_by_key(sha256_hashes, ignore_empty=True)

    return np.array([f"grp_{find(i)}" for i in range(n_samples)], dtype=object)


def _verify_no_leakage(
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    atomic_groups: np.ndarray,
    sha256_hashes: Optional[np.ndarray] = None,
) -> None:
    """Hard assertion guaranteeing zero group or exact-hash leakage across train/test."""
    train_set = set(train_idx.tolist())
    test_set = set(test_idx.tolist())
    if train_set & test_set:
        raise RuntimeError("Data leakage detected: overlapping sample indices in train and test.")

    train_groups = {str(atomic_groups[i]) for i in train_idx}
    test_groups = {str(atomic_groups[i]) for i in test_idx}
    if train_groups & test_groups:
        raise RuntimeError(
            f"Data leakage detected: {len(train_groups & test_groups)} group(s) appear in both train and test."
        )

    if sha256_hashes is not None and len(sha256_hashes) == len(atomic_groups):
        tr_hashes = {str(sha256_hashes[i]).strip() for i in train_idx if str(sha256_hashes[i]).strip()}
        te_hashes = {str(sha256_hashes[i]).strip() for i in test_idx if str(sha256_hashes[i]).strip()}
        if tr_hashes & te_hashes:
            raise RuntimeError(
                f"Duplicate leakage detected: {len(tr_hashes & te_hashes)} identical SHA-256 file(s) "
                "appear in both train and test."
            )


def _create_split_indices(
    y: np.ndarray,
    groups: Optional[np.ndarray],
    test_size: float = 0.2,
    *,
    signer_ids: Optional[np.ndarray] = None,
    duplicate_groups: Optional[np.ndarray] = None,
    sha256_hashes: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, str, str, bool]:
    """Create leak-free train/test split indices.

    Returns:
        (train_idx, test_idx, split_strategy, split_note, is_signer_independent)

    Safety guarantees:
    - Exact duplicates (`sha256_hashes` / `duplicate_groups`) are NEVER split across train/test.
    - Never silently falls back to random splitting when signer identity is missing.
    - Only sets `is_signer_independent=True` when ALL samples have known signer IDs
      and >= 3 distinct signers are present.
    - Raises a clear ValueError when there is insufficient data for a reliable split.
    """
    from sklearn.model_selection import GroupShuffleSplit  # type: ignore

    n_samples = len(y)
    if n_samples < 4:
        raise ValueError(
            f"Insufficient data for a reliable train/test split: got {n_samples} sample(s), need >= 4."
        )

    unique_classes = np.unique(y)
    if len(unique_classes) < 2:
        raise ValueError(
            f"Insufficient classes for training/evaluation: found {len(unique_classes)}, need >= 2."
        )

    # Determine whether signer identities are genuinely known for ALL samples
    if signer_ids is not None and len(signer_ids) == n_samples:
        cleaned_signers = [str(s).strip().lower() for s in signer_ids]
        unknown_count = sum(1 for s in cleaned_signers if not s or s == "unknown")
        known_signers = {s for s in cleaned_signers if s and s != "unknown"}
    elif groups is not None and len(groups) == n_samples:
        cleaned_groups = [str(g).strip() for g in groups]
        unknown_count = sum(1 for g in cleaned_groups if not g.startswith(("signer:", "session:")))
        known_signers = {g for g in cleaned_groups if g.startswith(("signer:", "session:"))}
    else:
        unknown_count = n_samples
        known_signers = set()

    all_signers_known = unknown_count == 0 and len(known_signers) >= 1

    # Merge groups so duplicates AND same-signer recordings always stay atomic
    atomic_groups = _merge_groups_with_duplicates(
        n_samples=n_samples,
        groups=groups,
        duplicate_groups=duplicate_groups,
        sha256_hashes=sha256_hashes,
    )
    unique_atomic = np.unique(atomic_groups)
    if len(unique_atomic) < 2:
        raise ValueError(
            "Insufficient independent groups for train/test splitting: all samples belong to "
            f"only {len(unique_atomic)} group(s) after grouping by signer/duplicates."
        )

    all_indices = np.arange(n_samples)

    # Case 1: ALL signers are known AND >= 3 distinct signers exist -> genuine signer-independent split
    if all_signers_known and len(known_signers) >= 3:
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=RANDOM_SEED)
        train_idx, test_idx = next(gss.split(all_indices, y, atomic_groups))
        if len(np.unique(y[train_idx])) < 2:
            raise ValueError(
                "Signer-independent split left fewer than 2 classes in the training set. "
                "More signers/samples per class are required."
            )
        _verify_no_leakage(train_idx, test_idx, atomic_groups, sha256_hashes)
        return (
            train_idx,
            test_idx,
            "group_signer_independent",
            (
                f"Genuine signer-independent split using GroupShuffleSplit across "
                f"{len(known_signers)} known signers (zero signer or duplicate leakage)."
            ),
            True,
        )

    # Case 2: Some/all signers unknown or < 3 known signers.
    # NEVER silently claim signer-independence and NEVER fall back to random splitting
    # that could break duplicate/recording groups!
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=RANDOM_SEED)
    train_idx, test_idx = next(gss.split(all_indices, y, atomic_groups))
    if len(np.unique(y[train_idx])) < 2:
        raise ValueError(
            "Group-safe split left fewer than 2 classes in the training set. "
            "Insufficient data for a reliable evaluation split."
        )
    _verify_no_leakage(train_idx, test_idx, atomic_groups, sha256_hashes)

    if not all_signers_known:
        note = (
            f"NOT signer-independent: {unknown_count}/{n_samples} sample(s) have unknown signer_id. "
            "Grouped by recording/duplicate group via GroupShuffleSplit so identical files and "
            "frames from the same recording never leak across train and test."
        )
        return train_idx, test_idx, "recording_grouped_unknown_signer", note, False

    note = (
        f"NOT fully signer-independent: only {len(known_signers)} unique known signer(s) "
        "(need >= 3 for a reliable held-out signer split). Grouped by signer/duplicate via "
        "GroupShuffleSplit with zero duplicate leakage."
    )
    return train_idx, test_idx, "group_insufficient_signers", note, False


def _measure_single_predict_time(fn: Callable[[], Any], repeats: int = 10) -> float:
    """Measure average inference latency per call in milliseconds."""
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return elapsed_ms / max(1, repeats)


def load_evaluation_report(metrics_path: Path = METRICS_FILE) -> Dict[str, Any]:
    """Load saved evaluation metrics JSON or return honest pending status."""
    if not metrics_path.exists():
        return {
            "status": "pending_training",
            "best_model": None,
            "best_model_reason": "No models have been trained yet.",
            "models": {},
            "split_strategy": None,
            "split_note": None,
            "dataset_mode": None,
            "dataset_info": None,
            "updated_at": None,
        }
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def _load_aligned_arrays(
    static_file: Path,
    sequence_file: Path,
    proc_meta: Dict[str, Any],
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Optional[np.ndarray],
    np.ndarray,
    np.ndarray,
    Optional[np.ndarray],
    Optional[np.ndarray],
    Optional[np.ndarray],
]:
    """Load aligned arrays including optional signer_ids, duplicate_groups, sha256_hashes."""
    has_static = static_file.exists()
    has_seq = sequence_file.exists()
    if not has_static and not has_seq:
        raise FileNotFoundError(
            "No processed dataset found in data/processed/. "
            "Run dataset preprocessing first (see DATASET_GUIDE.md)."
        )

    seq_len = int(proc_meta.get("sequence_length", SEQUENCE_LENGTH))

    if has_seq and not has_static:
        seq_data = np.load(sequence_file, allow_pickle=True)
        X_seq_all = seq_data["X"].astype(np.float32)
        y_all = seq_data["y"].astype(np.int32)
        classes = [str(c) for c in seq_data["classes"].tolist()]
        y_labels = (
            seq_data["y_labels"]
            if "y_labels" in seq_data.files
            else np.array([classes[i] for i in y_all], dtype=object)
        )
        groups_all = seq_data["groups"] if "groups" in seq_data.files else None
        signer_ids = seq_data["signer_ids"] if "signer_ids" in seq_data.files else None
        dup_groups = seq_data["duplicate_groups"] if "duplicate_groups" in seq_data.files else None
        sha256_hashes = seq_data["sha256_hashes"] if "sha256_hashes" in seq_data.files else None
        sources_all = (
            seq_data["sources"]
            if "sources" in seq_data.files
            else np.array(["custom"] * len(y_all), dtype=object)
        )
        is_real_seq = (
            seq_data["is_real_sequence"].astype(bool)
            if "is_real_sequence" in seq_data.files
            else np.ones(len(y_all), dtype=bool)
        )
        mid = X_seq_all.shape[1] // 2
        X_static_all = X_seq_all[:, mid, :]
        return (
            X_static_all,
            X_seq_all,
            y_all,
            y_labels,
            groups_all,
            sources_all,
            is_real_seq,
            signer_ids,
            dup_groups,
            sha256_hashes,
        )

    static_data = np.load(static_file, allow_pickle=True)
    X_static_all = static_data["X"].astype(np.float32)
    y_all = static_data["y"].astype(np.int32)
    classes = [str(c) for c in static_data["classes"].tolist()]
    y_labels = (
        static_data["y_labels"]
        if "y_labels" in static_data.files
        else np.array([classes[i] for i in y_all], dtype=object)
    )
    groups_all = static_data["groups"] if "groups" in static_data.files else None
    signer_ids = static_data["signer_ids"] if "signer_ids" in static_data.files else None
    dup_groups = static_data["duplicate_groups"] if "duplicate_groups" in static_data.files else None
    sha256_hashes = static_data["sha256_hashes"] if "sha256_hashes" in static_data.files else None
    sources_all = (
        static_data["sources"]
        if "sources" in static_data.files
        else np.array(["custom"] * len(y_all), dtype=object)
    )
    is_real_seq = (
        static_data["is_real_sequence"].astype(bool)
        if "is_real_sequence" in static_data.files
        else np.zeros(len(y_all), dtype=bool)
    )

    if has_seq:
        seq_data = np.load(sequence_file, allow_pickle=True)
        if len(seq_data["y"]) == len(y_all):
            X_seq_all = seq_data["X"].astype(np.float32)
            if "is_real_sequence" in seq_data.files:
                is_real_seq = seq_data["is_real_sequence"].astype(bool)
            if signer_ids is None and "signer_ids" in seq_data.files:
                signer_ids = seq_data["signer_ids"]
            if dup_groups is None and "duplicate_groups" in seq_data.files:
                dup_groups = seq_data["duplicate_groups"]
            if sha256_hashes is None and "sha256_hashes" in seq_data.files:
                sha256_hashes = seq_data["sha256_hashes"]
            return (
                X_static_all,
                X_seq_all,
                y_all,
                y_labels,
                groups_all,
                sources_all,
                is_real_seq,
                signer_ids,
                dup_groups,
                sha256_hashes,
            )

    # Backwards-compatibility fallback when older static-only .npz exists
    X_seq_all = np.stack(
        [static_vector_to_sequence(v, seq_len) for v in X_static_all],
        axis=0,
    ).astype(np.float32)
    return (
        X_static_all,
        X_seq_all,
        y_all,
        y_labels,
        groups_all,
        sources_all,
        is_real_seq,
        signer_ids,
        dup_groups,
        sha256_hashes,
    )


def _determine_sequence_source_tag(is_real_seq: np.ndarray) -> str:
    real_count = int(np.sum(is_real_seq))
    total = int(len(is_real_seq))
    if real_count == 0:
        return "static_replicated_window"
    if real_count == total:
        return "video_sequences"
    return "mixed_real_and_static_replicated"


def train_and_evaluate_models(
    selected_models: Optional[List[str]] = None,
    static_file: Path = PROCESSED_STATIC_FILE,
    sequence_file: Path = PROCESSED_SEQUENCE_FILE,
    metadata_file: Path = PROCESSED_METADATA_FILE,
    metrics_path: Path = METRICS_FILE,
    models_dir: Optional[Path] = None,
    dataset_mode: str = "combined",
    sources_filter: Optional[List[str]] = None,
    cnn_epochs: int = 35,
    test_size: float = 0.2,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """Train requested models on the shared processed ISL dataset split."""
    ensure_directories()

    mode = dataset_mode.strip().lower()
    if mode not in VALID_DATASET_MODES:
        raise ValueError(
            f"Invalid dataset_mode '{dataset_mode}'. Choose from: {VALID_DATASET_MODES}"
        )

    if models_dir is not None:
        models_dir.mkdir(parents=True, exist_ok=True)
        svm_m_path = models_dir / "svm_model.joblib"
        svm_meta_path = models_dir / "svm_metadata.json"
        mlp_m_path = models_dir / "mlp_model.joblib"
        mlp_meta_path = models_dir / "mlp_metadata.json"
        cnn_m_path = models_dir / "cnn1d_model.keras"
        cnn_meta_path = models_dir / "cnn1d_metadata.json"
    else:
        svm_m_path, svm_meta_path = SVM_MODEL_PATH, SVM_META_PATH
        mlp_m_path, mlp_meta_path = MLP_MODEL_PATH, MLP_META_PATH
        cnn_m_path, cnn_meta_path = CNN1D_MODEL_PATH, CNN1D_META_PATH

    requested = [m.lower() for m in (selected_models or list(MODEL_IDS))]
    valid_requested = [m for m in requested if m in MODEL_IDS]
    if not valid_requested:
        raise ValueError(f"No valid model IDs specified. Choose from: {MODEL_IDS}")

    proc_meta = (
        json.loads(metadata_file.read_text(encoding="utf-8"))
        if metadata_file.exists()
        else {}
    )

    (
        X_static_all,
        X_seq_all,
        _y_orig,
        y_labels_all,
        groups_all,
        sources_all,
        is_real_seq,
        signer_ids_all,
        dup_groups_all,
        sha256_all,
    ) = _load_aligned_arrays(static_file, sequence_file, proc_meta)

    # Apply optional source filter (e.g., only ISLAN or only INCLUDE)
    mask = np.ones(len(y_labels_all), dtype=bool)
    if sources_filter:
        allowed_src = {s.strip().lower() for s in sources_filter if s.strip()}
        mask &= np.array([str(s).lower() in allowed_src for s in sources_all], dtype=bool)

    if mode == "static_only":
        mask &= ~is_real_seq
    elif mode == "dynamic_only":
        mask &= is_real_seq

    if int(np.sum(mask)) < 4:
        raise ValueError(
            f"Not enough samples matching mode='{mode}' (found {int(np.sum(mask))}, need >=4)."
        )

    X_static_all = X_static_all[mask]
    X_seq_all = X_seq_all[mask]
    y_labels_all = y_labels_all[mask]
    sources_all = sources_all[mask]
    is_real_seq = is_real_seq[mask]
    groups_sel = groups_all[mask] if groups_all is not None else None
    signer_ids_sel = signer_ids_all[mask] if signer_ids_all is not None else None
    dup_groups_sel = dup_groups_all[mask] if dup_groups_all is not None else None
    sha256_sel = sha256_all[mask] if sha256_all is not None else None

    # Re-index classes cleanly after any filtering
    classes = sorted({str(lbl) for lbl in y_labels_all.tolist()})
    if len(classes) < 2:
        raise ValueError(
            f"Need at least 2 distinct sign classes to train (found {classes})."
        )
    lbl_to_idx = {lbl: i for i, lbl in enumerate(classes)}
    y_all = np.array([lbl_to_idx[str(lbl)] for lbl in y_labels_all], dtype=np.int32)

    sequence_source = _determine_sequence_source_tag(is_real_seq)
    real_video_count = int(np.sum(is_real_seq))
    static_image_count = int(len(is_real_seq) - real_video_count)
    active_sources = sorted({str(s) for s in sources_all.tolist()})

    train_idx, test_idx, split_strategy, split_note, is_signer_independent = _create_split_indices(
        y_all,
        groups_sel,
        test_size=test_size,
        signer_ids=signer_ids_sel,
        duplicate_groups=dup_groups_sel,
        sha256_hashes=sha256_sel,
    )

    X_static_train, X_static_test = X_static_all[train_idx], X_static_all[test_idx]
    X_seq_train, X_seq_test = X_seq_all[train_idx], X_seq_all[test_idx]
    y_train, y_test = y_all[train_idx], y_all[test_idx]

    existing_report = load_evaluation_report(metrics_path)
    models_report: Dict[str, Any] = dict(existing_report.get("models") or {})

    total_steps = len(valid_requested)
    for step_idx, model_id in enumerate(valid_requested, start=1):
        base_pct = ((step_idx - 1) / total_steps) * 100.0
        if progress_callback:
            progress_callback(round(base_pct, 1), f"Training {model_id.upper()} ({mode})...")

        if model_id == "svm":
            t0 = time.perf_counter()
            model, meta = train_svm(
                X_static_train,
                y_train,
                classes,
                model_path=svm_m_path,
                meta_path=svm_meta_path,
            )
            train_time = time.perf_counter() - t0
            y_pred = model.predict(X_static_test)
            sample = X_static_test[0:1]
            pred_ms = _measure_single_predict_time(lambda: model.predict_proba(sample))
            metrics = _compute_real_metrics(
                y_test, y_pred, classes, train_time, pred_ms, svm_m_path
            )
            models_report["svm"] = {
                "status": "trained",
                "model_id": "svm",
                "model_name": meta["model_name"],
                "framework": meta["framework"],
                "input_type": meta["input_type"],
                "dataset_mode": mode,
                "metrics": metrics,
                "trained_at": datetime.now(timezone.utc).isoformat(),
            }

        elif model_id == "mlp":
            t0 = time.perf_counter()
            model, meta = train_mlp(
                X_static_train,
                y_train,
                classes,
                model_path=mlp_m_path,
                meta_path=mlp_meta_path,
            )
            train_time = time.perf_counter() - t0
            y_pred = model.predict(X_static_test)
            sample = X_static_test[0:1]
            pred_ms = _measure_single_predict_time(lambda: model.predict_proba(sample))
            metrics = _compute_real_metrics(
                y_test, y_pred, classes, train_time, pred_ms, mlp_m_path
            )
            models_report["mlp"] = {
                "status": "trained",
                "model_id": "mlp",
                "model_name": meta["model_name"],
                "framework": meta["framework"],
                "input_type": meta["input_type"],
                "dataset_mode": mode,
                "metrics": metrics,
                "trained_at": datetime.now(timezone.utc).isoformat(),
            }

        elif model_id == "cnn1d":
            if not is_tensorflow_available():
                models_report["cnn1d"] = {
                    "status": "dependency_missing",
                    "model_id": "cnn1d",
                    "model_name": "1D-CNN Sequence Network",
                    "framework": "tensorflow/keras",
                    "input_type": "sequence_landmarks",
                    "dataset_mode": mode,
                    "sequence_data_source": sequence_source,
                    "error": (
                        "TensorFlow is not installed. Run: "
                        'pip install "tensorflow-cpu>=2.16.1,<2.18.0"'
                    ),
                    "metrics": None,
                }
            else:
                t0 = time.perf_counter()
                model, meta = train_cnn1d(
                    X_seq_train,
                    y_train,
                    classes,
                    sequence_data_source=sequence_source,
                    epochs=cnn_epochs,
                    X_val=X_seq_test,
                    y_val=y_test,
                    model_path=cnn_m_path,
                    meta_path=cnn_meta_path,
                )
                train_time = time.perf_counter() - t0
                probs = model.predict(X_seq_test, verbose=0)
                y_pred = np.argmax(probs, axis=1)
                sample = X_seq_test[0:1]
                pred_ms = _measure_single_predict_time(
                    lambda: model.predict(sample, verbose=0), repeats=5
                )
                metrics = _compute_real_metrics(
                    y_test, y_pred, classes, train_time, pred_ms, cnn_m_path
                )
                metrics["sequence_data_source"] = sequence_source
                metrics["total_parameters"] = meta.get("total_parameters")
                metrics["epochs_completed"] = meta.get("epochs_completed")
                models_report["cnn1d"] = {
                    "status": "trained",
                    "model_id": "cnn1d",
                    "model_name": meta["model_name"],
                    "framework": meta["framework"],
                    "input_type": meta["input_type"],
                    "dataset_mode": mode,
                    "sequence_data_source": sequence_source,
                    "metrics": metrics,
                    "trained_at": datetime.now(timezone.utc).isoformat(),
                }

        if progress_callback:
            done_pct = (step_idx / total_steps) * 100.0
            progress_callback(round(done_pct, 1), f"Finished {model_id.upper()}.")

    trained_candidates = [
        (mid, info)
        for mid, info in models_report.items()
        if info.get("status") == "trained" and info.get("metrics")
    ]
    best_model = None
    best_reason = "No models completed training successfully."
    if trained_candidates:
        trained_candidates.sort(
            key=lambda item: (
                item[1]["metrics"]["f1_score"],
                item[1]["metrics"]["accuracy"],
                -item[1]["metrics"]["prediction_time_ms"],
            ),
            reverse=True,
        )
        best_id, best_info = trained_candidates[0]
        bm = best_info["metrics"]
        best_model = best_id
        best_reason = (
            f"{best_info['model_name']} achieved the highest weighted F1-score "
            f"({bm['f1_score'] * 100:.2f}%) and accuracy ({bm['accuracy'] * 100:.2f}%) "
            f"on {bm['test_samples']} held-out test sample(s)."
        )

    report: Dict[str, Any] = {
        "status": "completed" if trained_candidates else "partial_or_failed",
        "best_model": best_model,
        "best_model_reason": best_reason,
        "dataset_mode": mode,
        "split_strategy": split_strategy,
        "split_note": split_note,
        "is_signer_independent": is_signer_independent,
        "scope_note": "Isolated sign recognition only (no continuous sentence translation).",
        "sequence_data_source": sequence_source,
        "real_video_sequences": real_video_count,
        "static_image_samples": static_image_count,
        "sources": active_sources,
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
        "total_samples": int(len(y_all)),
        "num_classes": len(classes),
        "classes": classes,
        "dataset_info": {
            "dataset_name": " + ".join(active_sources)
            if active_sources
            else proc_meta.get("dataset_name", "Processed ISL Dataset"),
            "has_real_sequences": real_video_count > 0,
            "has_mixed_modalities": real_video_count > 0 and static_image_count > 0,
            "processed_at": proc_meta.get("processed_at"),
        },
        "models": models_report,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }

    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
