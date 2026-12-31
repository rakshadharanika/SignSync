"""Common evaluation metrics and JSON/CSV result storage for SVM vs 2D-CNN comparison.

Supports multi-fold Leave-One-Signer-Out (LOSO) result aggregation while preserving
every individual fold record. Never fabricates metrics, never treats unavailable or
unsupported folds as zero scores, never combines incompatible confusion matrices,
and never declares a winner before genuine evaluation exists.
"""

from __future__ import annotations

import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from backend.experiments.static_dataset import EXPERIMENT_RESULTS_DIR

COMPARISON_JSON_PATH = EXPERIMENT_RESULTS_DIR / "comparison_results.json"
COMPARISON_CSV_PATH = EXPERIMENT_RESULTS_DIR / "comparison_results.csv"

AGGREGATED_FOLD_ID = "LOSO_all_folds"
UNAVAILABLE_STATUSES = {"skipped", "unsupported", "unavailable", "failed", "not_available"}
CORE_METRIC_KEYS = (
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1_score",
    "weighted_f1_score",
)
TIMING_METRIC_KEYS = (
    "training_duration_sec",
    "prediction_duration_sec",
)

CSV_FIELDNAMES = [
    "record_type",
    "model_name",
    "dataset_name",
    "evaluation_fold",
    "evaluated_folds",
    "skipped_folds",
    "total_classes",
    "supported_test_classes",
    "train_samples",
    "test_samples",
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1_score",
    "weighted_f1_score",
    "training_duration_sec",
    "prediction_duration_sec",
    "confusion_matrix_aggregated",
    "confusion_matrix_location",
    "warnings_and_limitations",
]


def compute_evaluation_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    classes: Sequence[str],
    *,
    training_time_sec: float,
    prediction_time_sec: float,
) -> Dict[str, Any]:
    """Compute genuine held-out classification metrics without penalizing absent classes.

    Key scientific rule:
    - Macro precision, recall, and F1 average ONLY over classes with actual ground-truth
      test support (`support > 0`) in this fold. Classes completely absent from the test
      fold (e.g., numbers 1–10 in `LOSO_signer_6`) are NOT counted as 0.0.
    - Classes WITH positive test support (`support > 0`) that receive zero correct
      predictions STILL receive their genuine 0.0 score.
    - Weighted metrics use actual test support (`support > 0`).
    - The confusion matrix keeps the FULL `(len(classes) × len(classes))` shape and
      consistent label ordering so compatible fold matrices can be summed cleanly.
    """
    from sklearn.metrics import (  # type: ignore
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_recall_fscore_support,
        precision_score,
        recall_score,
    )

    y_t = np.asarray(y_true, dtype=np.int32)
    y_p = np.asarray(y_pred, dtype=np.int32)
    if len(y_t) == 0 or len(y_t) != len(y_p):
        raise ValueError("y_true and y_pred must be non-empty and identical in length.")
    if len(classes) < 2:
        raise ValueError(f"Expected at least 2 classes, got {len(classes)}.")

    all_label_indices = list(range(len(classes)))
    supported_indices = [idx for idx in all_label_indices if int(np.sum(y_t == idx)) > 0]
    absent_indices = [idx for idx in all_label_indices if idx not in supported_indices]
    supported_classes = [str(classes[idx]) for idx in supported_indices]
    absent_classes = [str(classes[idx]) for idx in absent_indices]

    acc = float(accuracy_score(y_t, y_p))
    prec_macro = float(
        precision_score(y_t, y_p, labels=supported_indices, average="macro", zero_division=0)
    )
    rec_macro = float(
        recall_score(y_t, y_p, labels=supported_indices, average="macro", zero_division=0)
    )
    f1_macro = float(
        f1_score(y_t, y_p, labels=supported_indices, average="macro", zero_division=0)
    )
    prec_weighted = float(
        precision_score(y_t, y_p, labels=supported_indices, average="weighted", zero_division=0)
    )
    rec_weighted = float(
        recall_score(y_t, y_p, labels=supported_indices, average="weighted", zero_division=0)
    )
    f1_weighted = float(
        f1_score(y_t, y_p, labels=supported_indices, average="weighted", zero_division=0)
    )
    # Full confusion matrix keeps consistent (C x C) shape and label ordering across folds
    cm = confusion_matrix(y_t, y_p, labels=all_label_indices).tolist()

    pc_p, pc_r, pc_f1, pc_sup = precision_recall_fscore_support(
        y_t, y_p, labels=all_label_indices, zero_division=0
    )
    per_class: List[Dict[str, Any]] = []
    for idx, cls_name in enumerate(classes):
        sup = int(pc_sup[idx])
        per_class.append(
            {
                "class_label": str(cls_name),
                "precision": round(float(pc_p[idx]), 4),
                "recall": round(float(pc_r[idx]), 4),
                "f1_score": round(float(pc_f1[idx]), 4),
                "support": sup,
                "present_in_test": sup > 0,
            }
        )

    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(prec_macro, 4),
        "macro_recall": round(rec_macro, 4),
        "macro_f1_score": round(f1_macro, 4),
        "weighted_precision": round(prec_weighted, 4),
        "weighted_recall": round(rec_weighted, 4),
        "weighted_f1_score": round(f1_weighted, 4),
        "macro_metric_scope": "supported_test_classes_only",
        "total_classes": int(len(classes)),
        "supported_test_classes": int(len(supported_indices)),
        "supported_classes": supported_classes,
        "absent_test_classes": absent_classes,
        "training_duration_sec": round(float(training_time_sec), 4),
        "prediction_duration_sec": round(float(prediction_time_sec), 6),
        "confusion_matrix": cm,
        "labels": [str(c) for c in classes],
        "per_class": per_class,
        "test_samples": int(len(y_t)),
    }


def _is_valid_number(value: Any) -> bool:
    if value is None or isinstance(value, bool):
        return False
    try:
        num = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(num)


def _is_fold_evaluated(record: Dict[str, Any]) -> bool:
    """Return True only when a fold record represents a real evaluated fold.

    Unsupported, skipped, unavailable, or zero-test-sample folds are NEVER
    treated as zero scores.
    """
    status = str(record.get("status", "evaluated")).strip().lower()
    if status in UNAVAILABLE_STATUSES:
        return False

    test_samples = record.get("test_samples")
    if not _is_valid_number(test_samples) or int(test_samples) <= 0:
        return False

    for key in CORE_METRIC_KEYS:
        if not _is_valid_number(record.get(key)):
            return False

    return True


def _are_confusion_matrices_compatible(
    valid_folds: Sequence[Dict[str, Any]],
) -> Tuple[bool, List[str]]:
    """Check whether all evaluated folds share identical label ordering and matrix shape."""
    if not valid_folds:
        return False, []

    ref_labels = [str(lbl) for lbl in (valid_folds[0].get("labels") or [])]
    if not ref_labels:
        return False, []

    expected_n = len(ref_labels)
    for fold in valid_folds:
        labels = [str(lbl) for lbl in (fold.get("labels") or [])]
        if labels != ref_labels:
            return False, []
        cm = fold.get("confusion_matrix")
        if not isinstance(cm, list) or len(cm) != expected_n:
            return False, []
        if any(not isinstance(row, list) or len(row) != expected_n for row in cm):
            return False, []

    return True, ref_labels


def _aggregate_per_class_metrics(
    valid_folds: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Aggregate per-class metrics across only the folds where each class had support > 0.

    Prevents missing classes in a fold (e.g., numbers 1–10 absent from signer_6)
    from being unfairly averaged as 0.0.
    """
    buckets: Dict[str, List[Dict[str, Any]]] = {}
    for fold in valid_folds:
        for item in fold.get("per_class") or []:
            label = str(item.get("class_label", "")).strip()
            support = int(item.get("support", 0))
            if not label or support <= 0:
                continue
            buckets.setdefault(label, []).append(item)

    total_eval_folds = len(valid_folds)
    aggregated: List[Dict[str, Any]] = []
    missing_warnings: List[str] = []

    for label in sorted(buckets.keys()):
        entries = buckets[label]
        folds_eval = len(entries)
        mean_p = float(np.mean([float(e["precision"]) for e in entries]))
        mean_r = float(np.mean([float(e["recall"]) for e in entries]))
        mean_f1 = float(np.mean([float(e["f1_score"]) for e in entries]))
        total_sup = int(sum(int(e["support"]) for e in entries))
        aggregated.append(
            {
                "class_label": label,
                "precision": round(mean_p, 4),
                "recall": round(mean_r, 4),
                "f1_score": round(mean_f1, 4),
                "support": total_sup,
                "folds_evaluated": folds_eval,
            }
        )
        if total_eval_folds > 1 and folds_eval < total_eval_folds:
            missing_warnings.append(label)

    warnings: List[str] = []
    if missing_warnings:
        preview = ", ".join(missing_warnings[:12])
        warnings.append(
            f"{len(missing_warnings)} class(es) were absent from one or more evaluated folds "
            f"({preview}); per-class metrics average only folds with support > 0."
        )
    return aggregated, warnings


def build_model_result_record(
    *,
    model_name: str,
    model_id: str,
    dataset_name: str,
    class_mapping: Dict[str, int],
    evaluation_fold: str,
    train_samples: int,
    test_samples: int,
    metrics: Dict[str, Any],
    confusion_matrix_location: str = "",
    warnings_and_limitations: Optional[Sequence[str]] = None,
    status: str = "evaluated",
    validation_info: Optional[Dict[str, Any]] = None,
    training_history: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble one standardized fold comparison result record."""
    record: Dict[str, Any] = {
        "record_type": "fold",
        "status": status,
        "model_id": model_id,
        "model_name": model_name,
        "dataset_name": dataset_name,
        "class_mapping": dict(class_mapping),
        "evaluation_fold": evaluation_fold,
        "total_classes": int(metrics.get("total_classes", len(class_mapping))),
        "supported_test_classes": int(metrics.get("supported_test_classes", len(metrics.get("labels", [])))),
        "supported_classes": list(metrics.get("supported_classes", [])),
        "absent_test_classes": list(metrics.get("absent_test_classes", [])),
        "macro_metric_scope": str(metrics.get("macro_metric_scope", "supported_test_classes_only")),
        "train_samples": int(train_samples),
        "test_samples": int(test_samples),
        "accuracy": metrics["accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1_score": metrics["macro_f1_score"],
        "weighted_f1_score": metrics["weighted_f1_score"],
        "training_duration_sec": metrics["training_duration_sec"],
        "prediction_duration_sec": metrics["prediction_duration_sec"],
        "confusion_matrix_location": confusion_matrix_location,
        "confusion_matrix": metrics["confusion_matrix"],
        "labels": metrics["labels"],
        "per_class": metrics["per_class"],
        "warnings_and_limitations": list(warnings_and_limitations or []),
    }
    if validation_info is not None:
        record["validation_info"] = dict(validation_info)
    if training_history is not None:
        record["training_history"] = dict(training_history)
    return record


def aggregate_model_folds(
    fold_records: Sequence[Dict[str, Any]],
    *,
    model_id: str,
    dataset_name: str = "ISLAN_static",
    aggregated_fold_name: str = AGGREGATED_FOLD_ID,
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Aggregate all evaluated fold records for one model without discarding folds.

    Returns:
        (summary_record_or_None, warnings)
        Returns None (never a fake zero-score summary) when zero evaluated folds exist.
    """
    valid_folds: List[Dict[str, Any]] = []
    skipped_folds: List[Dict[str, Any]] = []
    for rec in fold_records:
        if _is_fold_evaluated(rec):
            valid_folds.append(rec)
        else:
            skipped_folds.append(rec)

    warnings: List[str] = []
    skipped_names = [
        str(r.get("evaluation_fold") or f"fold_{idx}")
        for idx, r in enumerate(skipped_folds)
    ]
    if skipped_folds:
        warnings.append(
            f"Model '{model_id}': {len(skipped_folds)} unsupported/unavailable fold(s) "
            f"excluded from averaging (not counted as zero): {', '.join(skipped_names)}."
        )

    if not valid_folds:
        warnings.append(
            f"Model '{model_id}' has 0 evaluated folds; no aggregated score was created."
        )
        return None, warnings

    model_name = str(valid_folds[0].get("model_name") or model_id)
    ds_name = str(valid_folds[0].get("dataset_name") or dataset_name)
    is_multi = len(valid_folds) > 1
    eval_fold_label = (
        aggregated_fold_name
        if is_multi
        else str(valid_folds[0].get("evaluation_fold") or aggregated_fold_name)
    )

    # Check class_mapping consistency across evaluated folds
    ref_mapping = dict(valid_folds[0].get("class_mapping") or {})
    mapping_consistent = all(
        dict(r.get("class_mapping") or {}) == ref_mapping for r in valid_folds
    )
    if not mapping_consistent:
        warnings.append(
            f"Model '{model_id}': class_mapping differed across evaluated folds; "
            "verify individual fold records."
        )

    # Aggregate core metrics (mean + std across evaluated folds only)
    mean_metrics: Dict[str, float] = {}
    std_metrics: Dict[str, float] = {}
    for key in CORE_METRIC_KEYS:
        vals = np.array([float(r[key]) for r in valid_folds], dtype=np.float64)
        mean_metrics[key] = round(float(np.mean(vals)), 4)
        std_metrics[key] = round(float(np.std(vals, ddof=0)), 4)

    for key in TIMING_METRIC_KEYS:
        vals = np.array(
            [
                float(r[key]) if _is_valid_number(r.get(key)) else 0.0
                for r in valid_folds
            ],
            dtype=np.float64,
        )
        digits = 6 if key == "prediction_duration_sec" else 4
        mean_metrics[key] = round(float(np.mean(vals)), digits)
        std_metrics[key] = round(float(np.std(vals, ddof=0)), digits)

    total_train_time = round(
        float(
            sum(
                float(r.get("training_duration_sec", 0.0))
                if _is_valid_number(r.get("training_duration_sec"))
                else 0.0
                for r in valid_folds
            )
        ),
        4,
    )
    total_pred_time = round(
        float(
            sum(
                float(r.get("prediction_duration_sec", 0.0))
                if _is_valid_number(r.get("prediction_duration_sec"))
                else 0.0
                for r in valid_folds
            )
        ),
        6,
    )

    total_train_samples = int(sum(int(r.get("train_samples", 0)) for r in valid_folds))
    total_test_samples = int(sum(int(r.get("test_samples", 0)) for r in valid_folds))
    mean_train_samples = round(total_train_samples / len(valid_folds), 2)
    mean_test_samples = round(total_test_samples / len(valid_folds), 2)

    # Strictly aggregate confusion matrices ONLY when class ordering & shapes match
    cm_compatible, cm_labels = _are_confusion_matrices_compatible(valid_folds)
    if cm_compatible:
        summed_cm = np.zeros((len(cm_labels), len(cm_labels)), dtype=np.int64)
        for fold in valid_folds:
            summed_cm += np.asarray(fold["confusion_matrix"], dtype=np.int64)
        cm_out: List[List[int]] = summed_cm.tolist()
        cm_aggregated = is_multi
        cm_note = (
            f"Element-wise sum across {len(valid_folds)} evaluated fold(s) with identical class ordering."
            if is_multi
            else "Single evaluated fold confusion matrix."
        )
    else:
        cm_out = []
        cm_labels = []
        cm_aggregated = False
        cm_note = (
            "Individual fold confusion matrices were NOT combined because class ordering "
            "or matrix dimensions differed across folds. Inspect individual fold records."
        )
        warnings.append(f"Model '{model_id}': {cm_note}")

    per_class_agg, per_class_warnings = _aggregate_per_class_metrics(valid_folds)
    warnings.extend(per_class_warnings)

    # Collect unique warnings from individual folds without duplicating
    combined_warnings: List[str] = []
    for fold in valid_folds:
        for w in fold.get("warnings_and_limitations") or []:
            if w not in combined_warnings:
                combined_warnings.append(w)
    for w in warnings:
        if w not in combined_warnings:
            combined_warnings.append(w)

    total_classes_count = int(
        max(
            [int(r.get("total_classes", len(r.get("class_mapping") or {}))) for r in valid_folds]
            + [len(ref_mapping)]
        )
    )
    supported_per_fold = [
        int(
            r.get(
                "supported_test_classes",
                sum(1 for item in (r.get("per_class") or []) if int(item.get("support", 0)) > 0),
            )
        )
        for r in valid_folds
    ]
    union_supported_classes = sorted(
        {
            str(item.get("class_label"))
            for r in valid_folds
            for item in (r.get("per_class") or [])
            if int(item.get("support", 0)) > 0 and item.get("class_label")
        }
    )

    summary = {
        "record_type": "aggregated_summary" if is_multi else "single_fold",
        "is_aggregated": is_multi,
        "status": "evaluated",
        "model_id": model_id,
        "model_name": model_name,
        "dataset_name": ds_name,
        "class_mapping": ref_mapping if mapping_consistent else {},
        "total_classes": total_classes_count,
        "supported_test_classes": len(union_supported_classes),
        "mean_supported_test_classes_per_fold": round(float(np.mean(supported_per_fold)), 2),
        "min_supported_test_classes_per_fold": int(min(supported_per_fold)),
        "max_supported_test_classes_per_fold": int(max(supported_per_fold)),
        "macro_metric_scope": "supported_test_classes_only",
        "evaluation_fold": eval_fold_label,
        "evaluated_folds": len(valid_folds),
        "skipped_folds": len(skipped_folds),
        "skipped_fold_names": skipped_names,
        "total_folds_supplied": len(fold_records),
        "fold_names": [str(r.get("evaluation_fold")) for r in valid_folds],
        "train_samples": total_train_samples,
        "test_samples": total_test_samples,
        "mean_train_samples": mean_train_samples,
        "mean_test_samples": mean_test_samples,
        "accuracy": mean_metrics["accuracy"],
        "macro_precision": mean_metrics["macro_precision"],
        "macro_recall": mean_metrics["macro_recall"],
        "macro_f1_score": mean_metrics["macro_f1_score"],
        "weighted_f1_score": mean_metrics["weighted_f1_score"],
        "training_duration_sec": mean_metrics["training_duration_sec"],
        "prediction_duration_sec": mean_metrics["prediction_duration_sec"],
        "total_training_duration_sec": total_train_time,
        "total_prediction_duration_sec": total_pred_time,
        "metric_std": std_metrics,
        "confusion_matrix_location": str(valid_folds[0].get("confusion_matrix_location") or ""),
        "confusion_matrix_aggregated": cm_aggregated,
        "confusion_matrix_note": cm_note,
        "confusion_matrix": cm_out,
        "labels": cm_labels,
        "per_class": per_class_agg,
        "warnings_and_limitations": combined_warnings,
    }
    return summary, warnings


def save_comparison_results(
    records: Sequence[Dict[str, Any]],
    *,
    json_path: Path = COMPARISON_JSON_PATH,
    csv_path: Path = COMPARISON_CSV_PATH,
    dataset_name: str = "ISLAN_static",
    evaluation_strategy: str = "leave_one_signer_out",
    class_mapping: Optional[Dict[str, int]] = None,
    warnings: Optional[Sequence[str]] = None,
) -> Tuple[Path, Path]:
    """Save all individual fold records AND aggregated model summaries to JSON and CSV.

    - Never overwrites earlier folds with the last fold.
    - Never treats unsupported/unavailable folds as zero scores.
    - Never fabricates metrics or declares an artificial winner.
    """
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    folds_by_model: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        key = str(rec.get("model_id") or rec.get("model_name") or "unknown").lower()
        folds_by_model.setdefault(key, []).append(rec)

    models_map: Dict[str, Dict[str, Any]] = {}
    summary_records: List[Dict[str, Any]] = []
    evaluated_folds_by_model: Dict[str, int] = {}
    unavailable_models: List[str] = []
    agg_warnings: List[str] = list(warnings or [])

    for model_id, model_folds in folds_by_model.items():
        summary, model_warnings = aggregate_model_folds(
            model_folds,
            model_id=model_id,
            dataset_name=dataset_name,
        )
        for w in model_warnings:
            if w not in agg_warnings:
                agg_warnings.append(w)

        if summary is None:
            evaluated_folds_by_model[model_id] = 0
            unavailable_models.append(model_id)
            continue

        models_map[model_id] = summary
        summary_records.append(summary)
        evaluated_folds_by_model[model_id] = int(summary["evaluated_folds"])

    is_available = len(summary_records) > 0
    payload = {
        "status": "completed" if is_available else "not_available",
        "message": (
            "Comparison results loaded from actual evaluation."
            if is_available
            else "Evaluation not available yet"
        ),
        "experiment": "svm_vs_2dcnn_islan_static",
        "dataset_name": dataset_name,
        "evaluation_strategy": evaluation_strategy,
        "scope_note": "Isolated static sign-language recognition only (ISLAN static images).",
        "class_mapping": class_mapping or {},
        "warnings": agg_warnings,
        "summary_records": summary_records,
        "records": list(records),
        "folds_by_model": folds_by_model,
        "evaluated_folds_by_model": evaluated_folds_by_model,
        "unavailable_models": unavailable_models,
        "models": models_map,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # CSV keeps all individual fold rows AND appends aggregated summary rows for multi-fold models
    csv_rows: List[Dict[str, Any]] = []
    for rec in records:
        row = dict(rec)
        row.setdefault("record_type", "fold")
        row.setdefault("evaluated_folds", 1 if _is_fold_evaluated(rec) else 0)
        row.setdefault("skipped_folds", 0 if _is_fold_evaluated(rec) else 1)
        row.setdefault("confusion_matrix_aggregated", False)
        if isinstance(row.get("warnings_and_limitations"), list):
            row["warnings_and_limitations"] = "; ".join(row["warnings_and_limitations"])
        csv_rows.append(row)

    for summary in summary_records:
        if summary.get("is_aggregated"):
            row = dict(summary)
            if isinstance(row.get("warnings_and_limitations"), list):
                row["warnings_and_limitations"] = "; ".join(row["warnings_and_limitations"])
            csv_rows.append(row)

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        for row in csv_rows:
            writer.writerow(row)

    return json_path, csv_path


def load_comparison_results(json_path: Path = COMPARISON_JSON_PATH) -> Dict[str, Any]:
    """Load saved SVM vs 2D-CNN comparison results, or return honest unavailable status."""
    if not json_path.exists():
        return {
            "status": "not_available",
            "message": "Evaluation not available yet",
            "experiment": "svm_vs_2dcnn_islan_static",
            "dataset_name": "ISLAN_static",
            "evaluation_strategy": "leave_one_signer_out",
            "scope_note": (
                "Static ISLAN image comparison only (HOG + SVM vs Lightweight 2D-CNN). "
                "MLP and INCLUDE 1D-CNN are intentionally excluded."
            ),
            "class_mapping": {},
            "warnings": [],
            "summary_records": [],
            "records": [],
            "folds_by_model": {},
            "evaluated_folds_by_model": {},
            "unavailable_models": [],
            "models": {},
            "updated_at": None,
        }
    return json.loads(json_path.read_text(encoding="utf-8"))
