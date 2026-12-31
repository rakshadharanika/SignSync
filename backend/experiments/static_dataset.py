"""Shared ISLAN static-image dataset loader, class mapping, and leak-free LOSO fold builder.

Guarantees for fair SVM (HOG) vs 2D-CNN comparison:
- Uses the exact same ISLAN static image samples from `data/interim/dataset_manifest.csv`.
- Keeps Single-Handed and Double-Handed alphabets separate (`A_single`, `A_double`, ...).
- Uses numbers `1`–`10` only (never invents number `0`).
- Strictly excludes ALL videos (`J_double`, `Z_single`, and entire `INCLUDE` dataset).
- Strictly excludes exact SHA-256 duplicates (`duplicate_status == "duplicate"`).
- Strictly excludes uncertain/unpaired samples pending manual review.
- Builds identical `class_to_idx` mapping and identical Leave-One-Signer-Out (LOSO)
  folds for both models, verifying zero duplicate and signer leakage per fold.
- Never modifies, resizes, or touches original files inside `data/raw/`.
"""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from backend.config import BASE_DIR, DATASET_MANIFEST_FILE, EVALUATION_DIR

EXPERIMENT_RESULTS_DIR = EVALUATION_DIR / "svm_vs_2dcnn"
FOLDS_FILE = EXPERIMENT_RESULTS_DIR / "folds.json"


@dataclass(frozen=True)
class StaticSample:
    """One verified, unique static ISLAN image record."""

    relative_path: str
    dataset_name: str
    sign_label: str
    class_label: str
    alphabet_type: str
    signer_id: str
    sha256_hash: str
    duplicate_group_id: str
    duplicate_status: str
    split_group_id: str
    label_confidence: str


@dataclass(frozen=True)
class FoldAssignment:
    """Reproducible evaluation fold shared identically by SVM and 2D-CNN."""

    fold_id: int
    fold_name: str
    held_out_signer: str
    train_indices: List[int]
    test_indices: List[int]
    train_paths: List[str]
    test_paths: List[str]
    missing_test_classes: List[str]
    missing_train_classes: List[str]
    is_signer_independent: bool


def load_static_islan_samples(
    manifest_path: Path = DATASET_MANIFEST_FILE,
    *,
    dataset_name: str = "ISLAN",
) -> Tuple[List[StaticSample], Dict[str, Any]]:
    """Load clean, unique static ISLAN image rows from the CSV manifest (read-only).

    Returns:
        (samples, audit_stats)
    """
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Dataset manifest not found at {manifest_path}. "
            "Run: python -B -m backend.scripts.prepare_dataset --write-manifest"
        )

    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    return filter_static_islan_rows(rows, dataset_name=dataset_name)


def filter_static_islan_rows(
    rows: Sequence[Dict[str, str]],
    *,
    dataset_name: str = "ISLAN",
) -> Tuple[List[StaticSample], Dict[str, Any]]:
    """Apply strict static ISLAN comparison filters to manifest rows.

    Excludes:
    - Other datasets (e.g., INCLUDE)
    - Videos (J_double, Z_single, etc.)
    - Exact SHA-256 duplicates
    - Uncertain or unknown-label samples
    - Any fabricated class `0` if not actually present (reported, never invented)
    """
    samples: List[StaticSample] = []
    seen_hashes: set[str] = set()
    stats = {
        "total_manifest_rows": len(rows),
        "included_static_images": 0,
        "excluded_other_datasets": 0,
        "excluded_videos": 0,
        "excluded_duplicates": 0,
        "excluded_uncertain": 0,
    }

    for row in rows:
        ds = str(row.get("dataset_name", "")).strip()
        if ds != dataset_name:
            stats["excluded_other_datasets"] += 1
            continue

        media_type = str(row.get("media_type", "")).strip().lower()
        if media_type != "image":
            stats["excluded_videos"] += 1
            continue

        dup_status = str(row.get("duplicate_status", "")).strip().lower()
        sha_hash = str(row.get("sha256_hash", "")).strip()
        if dup_status == "duplicate" or (sha_hash and sha_hash in seen_hashes):
            stats["excluded_duplicates"] += 1
            continue

        class_label = str(row.get("class_label", "")).strip()
        confidence = str(row.get("label_confidence", "")).strip().lower()
        if not class_label or class_label.lower() == "unknown" or "uncertain" in confidence:
            stats["excluded_uncertain"] += 1
            continue

        if sha_hash:
            seen_hashes.add(sha_hash)

        samples.append(
            StaticSample(
                relative_path=str(row.get("relative_path", "")).strip(),
                dataset_name=ds,
                sign_label=str(row.get("sign_label", "")).strip(),
                class_label=class_label,
                alphabet_type=str(row.get("alphabet_type", "NA")).strip(),
                signer_id=str(row.get("signer_id", "unknown")).strip() or "unknown",
                sha256_hash=sha_hash,
                duplicate_group_id=str(row.get("duplicate_group_id", "")).strip(),
                duplicate_status=dup_status or "unique",
                split_group_id=str(row.get("split_group_id", "")).strip(),
                label_confidence=str(row.get("label_confidence", "")).strip(),
            )
        )
        stats["included_static_images"] += 1

    # Deterministic ordering ensures both models always see identical sample indexing
    samples.sort(key=lambda s: (s.class_label, s.signer_id, s.relative_path))
    return samples, stats


def build_class_mapping(samples: Sequence[StaticSample]) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Build deterministic class-to-index and index-to-class mappings (no fake classes)."""
    classes = sorted({s.class_label for s in samples if s.class_label and s.class_label != "unknown"})
    if len(classes) < 2:
        raise ValueError(f"Need at least 2 distinct static classes, found: {classes}")
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}
    idx_to_class = {idx: cls_name for cls_name, idx in class_to_idx.items()}
    return class_to_idx, idx_to_class


def build_loso_folds(
    samples: Sequence[StaticSample],
    class_to_idx: Dict[str, int],
) -> Tuple[List[FoldAssignment], List[str]]:
    """Build Leave-One-Signer-Out (LOSO) folds with strict zero-leakage assertions.

    - Requires all samples to have known signer IDs and >= 2 unique signers.
    - Refuses to claim signer-independence or silently fall back to random split
      if signer IDs are unknown or insufficient.
    - Explicitly reports classes missing from any fold's test or train set
      (for example, ISLAN `signer_6` has no number images 1–10).
    """
    if not samples:
        raise ValueError("Cannot create folds: sample list is empty.")

    warnings: List[str] = []
    unknown_count = sum(1 for s in samples if s.signer_id.lower() == "unknown" or not s.signer_id)
    if unknown_count > 0:
        raise ValueError(
            f"Cannot build Leave-One-Signer-Out folds: {unknown_count}/{len(samples)} "
            "sample(s) have unknown signer_id. Do not fall back to random splitting for "
            "signer-independent claims."
        )

    unique_signers = sorted({s.signer_id for s in samples})
    if len(unique_signers) < 2:
        raise ValueError(
            f"Need at least 2 distinct known signers for LOSO evaluation, found: {unique_signers}."
        )
    if len(unique_signers) < 3:
        warnings.append(
            f"Only {len(unique_signers)} signers found; recommend >= 3 signers for reliable evaluation."
        )

    all_classes = set(class_to_idx.keys())
    folds: List[FoldAssignment] = []

    for fold_id, held_out_signer in enumerate(unique_signers):
        train_idx = [i for i, s in enumerate(samples) if s.signer_id != held_out_signer]
        test_idx = [i for i, s in enumerate(samples) if s.signer_id == held_out_signer]

        if not train_idx or not test_idx:
            raise ValueError(f"Fold for signer '{held_out_signer}' produced an empty train or test split.")

        # Hard leakage checks: zero index overlap, zero signer overlap, zero SHA-256 overlap
        if set(train_idx) & set(test_idx):
            raise RuntimeError(f"Index leakage in fold {fold_id} ({held_out_signer}).")

        tr_signers = {samples[i].signer_id for i in train_idx}
        te_signers = {samples[i].signer_id for i in test_idx}
        if tr_signers & te_signers:
            raise RuntimeError(f"Signer leakage in fold {fold_id}: {tr_signers & te_signers}.")

        tr_hashes = {samples[i].sha256_hash for i in train_idx if samples[i].sha256_hash}
        te_hashes = {samples[i].sha256_hash for i in test_idx if samples[i].sha256_hash}
        if tr_hashes & te_hashes:
            raise RuntimeError(
                f"Duplicate image leakage in fold {fold_id}: {len(tr_hashes & te_hashes)} matching SHA-256 hash(es)."
            )

        tr_classes = {samples[i].class_label for i in train_idx}
        te_classes = {samples[i].class_label for i in test_idx}
        missing_test = sorted(all_classes - te_classes)
        missing_train = sorted(all_classes - tr_classes)

        if missing_test:
            warnings.append(
                f"Fold {fold_id} ({held_out_signer}): {len(missing_test)} class(es) absent from test set: "
                f"{', '.join(missing_test[:12])}"
            )
        if missing_train:
            warnings.append(
                f"Fold {fold_id} ({held_out_signer}): {len(missing_train)} class(es) absent from train set: "
                f"{', '.join(missing_train[:12])}"
            )

        folds.append(
            FoldAssignment(
                fold_id=fold_id,
                fold_name=f"LOSO_{held_out_signer}",
                held_out_signer=held_out_signer,
                train_indices=train_idx,
                test_indices=test_idx,
                train_paths=[samples[i].relative_path for i in train_idx],
                test_paths=[samples[i].relative_path for i in test_idx],
                missing_test_classes=missing_test,
                missing_train_classes=missing_train,
                is_signer_independent=True,
            )
        )

    # Report per-class signer coverage honestly
    class_signer_counts = {
        cls_name: len({s.signer_id for s in samples if s.class_label == cls_name})
        for cls_name in sorted(all_classes)
    }
    low_coverage = [f"{c} ({cnt} signers)" for c, cnt in class_signer_counts.items() if cnt < len(unique_signers)]
    if low_coverage:
        warnings.append(
            f"Unequal signer coverage across {len(low_coverage)} class(es): {', '.join(low_coverage[:12])}. "
            "Aggregated out-of-fold metrics should include macro averages and per-class support."
        )

    return folds, warnings


def inspect_inner_val_split(
    samples: Sequence[StaticSample],
    train_indices: Sequence[int],
    *,
    val_signer: Optional[str] = None,
    required_classes: Optional[Sequence[str]] = None,
    require_full_coverage: bool = False,
) -> Tuple[List[int], List[int], Dict[str, Any]]:
    """Deterministically select a full-coverage inner validation signer from training data only.

    Rules:
    - NEVER selects a signer outside `train_indices` (so the held-out test signer is untouched).
    - Counts distinct classes per candidate signer inside `train_indices`.
    - Prefers signers covering ALL required classes (e.g., all 60 ISLAN classes: signer_1..5),
      avoiding incomplete signers like `signer_6` (missing numbers 1–10).
    - If multiple full-coverage signers exist, selects deterministically (first sorted full-coverage
      signer, or explicitly requested `val_signer` if valid).
    - If NO candidate signer covers all required classes, reports the limitation explicitly in
      `info` (and raises ValueError if `require_full_coverage=True`).
    """
    train_signers = sorted({samples[i].signer_id for i in train_indices})
    if len(train_signers) < 2:
        raise ValueError(
            "Need at least 2 signers inside the training fold to create an inner validation split."
        )

    expected = (
        sorted(set(required_classes))
        if required_classes is not None
        else sorted({samples[i].class_label for i in train_indices})
    )
    expected_set = set(expected)

    signer_classes: Dict[str, set[str]] = {s: set() for s in train_signers}
    for i in train_indices:
        signer_classes[samples[i].signer_id].add(samples[i].class_label)

    coverage_counts = {s: len(signer_classes[s] & expected_set) for s in train_signers}
    full_coverage_signers = [s for s in train_signers if coverage_counts[s] == len(expected_set)]

    if val_signer is not None:
        if val_signer not in train_signers:
            raise ValueError(
                f"Requested validation signer '{val_signer}' is not inside the training fold "
                f"(available: {train_signers}). Never select the held-out test signer."
            )
        chosen = val_signer
        selection_reason = "explicitly_requested"
    elif full_coverage_signers:
        chosen = full_coverage_signers[0]
        selection_reason = "deterministic_first_full_coverage_signer"
    else:
        if require_full_coverage:
            raise ValueError(
                f"No candidate training signer covers all {len(expected_set)} required classes. "
                f"Per-signer coverage: {coverage_counts}."
            )
        # Deterministic fallback to highest-coverage signer (with explicit warning metadata)
        chosen = max(train_signers, key=lambda s: (coverage_counts[s], s))
        selection_reason = "highest_coverage_incomplete_fallback"

    inner_train = [i for i in train_indices if samples[i].signer_id != chosen]
    inner_val = [i for i in train_indices if samples[i].signer_id == chosen]
    if not inner_train or not inner_val:
        raise ValueError(f"Inner validation split for signer '{chosen}' produced an empty subset.")

    missing_classes = sorted(expected_set - signer_classes[chosen])
    info: Dict[str, Any] = {
        "chosen_signer": chosen,
        "selection_reason": selection_reason,
        "expected_class_count": len(expected_set),
        "covered_class_count": coverage_counts[chosen],
        "missing_classes": missing_classes,
        "is_full_coverage": len(missing_classes) == 0,
        "full_coverage_candidates": full_coverage_signers,
        "candidate_coverage": coverage_counts,
        "inner_train_count": len(inner_train),
        "inner_val_count": len(inner_val),
    }
    return inner_train, inner_val, info


def build_inner_train_val_split(
    samples: Sequence[StaticSample],
    train_indices: Sequence[int],
    val_signer: Optional[str] = None,
    *,
    required_classes: Optional[Sequence[str]] = None,
) -> Tuple[List[int], List[int], str]:
    """Backward-compatible wrapper returning `(inner_train, inner_val, chosen_signer)`.

    Prefers a full-coverage training signer (never `signer_6` when 60-class signers exist,
    and never the held-out test signer).
    """
    inner_train, inner_val, info = inspect_inner_val_split(
        samples,
        train_indices,
        val_signer=val_signer,
        required_classes=required_classes,
    )
    return inner_train, inner_val, info["chosen_signer"]


def save_fold_assignments(
    folds: Sequence[FoldAssignment],
    class_to_idx: Dict[str, int],
    audit_stats: Dict[str, Any],
    warnings: Sequence[str],
    output_path: Path = FOLDS_FILE,
) -> Path:
    """Persist reproducible fold assignments and class mapping to JSON (outside data/raw/)."""
    raw_dir = (BASE_DIR / "data" / "raw").resolve()
    try:
        output_path.resolve().relative_to(raw_dir)
    except ValueError:
        pass
    else:
        raise ValueError(f"Safety refusal: folds file '{output_path}' must NOT be inside data/raw/.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_name": "ISLAN_static",
        "strategy": "leave_one_signer_out",
        "num_classes": len(class_to_idx),
        "class_to_idx": class_to_idx,
        "audit_stats": audit_stats,
        "warnings": list(warnings),
        "folds": [asdict(f) for f in folds],
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def load_fold_assignments(folds_path: Path = FOLDS_FILE) -> Dict[str, Any]:
    """Load saved fold assignments JSON."""
    if not folds_path.exists():
        raise FileNotFoundError(f"Fold assignments file not found: {folds_path}")
    return json.loads(folds_path.read_text(encoding="utf-8"))


def summarize_static_dataset(
    samples: Sequence[StaticSample],
    class_to_idx: Dict[str, int],
) -> Dict[str, Any]:
    """Return compact summary counts by class and signer (read-only metadata only)."""
    class_counts = Counter(s.class_label for s in samples)
    signer_counts = Counter(s.signer_id for s in samples)
    return {
        "total_samples": len(samples),
        "num_classes": len(class_to_idx),
        "classes": sorted(class_to_idx.keys()),
        "class_counts": dict(sorted(class_counts.items())),
        "signer_counts": dict(sorted(signer_counts.items())),
        "alphabet_single_classes": sorted(c for c in class_to_idx if c.endswith("_single")),
        "alphabet_double_classes": sorted(c for c in class_to_idx if c.endswith("_double")),
        "number_classes": sorted((c for c in class_to_idx if c.isdigit()), key=lambda x: int(x)),
    }
