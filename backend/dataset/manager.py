"""Multi-dataset scanner, validator, and manifest-backed folder inspector.

Uses `backend/dataset/manifest.py` so that:
- ISLAN Single-Handed and Double-Handed alphabets remain SEPARATE (`A_single`, `A_double`).
- ISLAN numbers are strictly `1`–`10` (no invented `0`).
- `Signer_1..6`, `Single Handed Alphabets`, `Double Handed Alphabets`, and `Number`
  are NEVER treated as sign classes.
- Exact SHA-256 duplicates are tracked and NOT counted as independent samples.
- ISLAN `J`/`Z` videos are assigned supported labels without moving/renaming originals.
- Uncertain unpaired files are reported honestly and kept out of clean training counts.
- ISLAN and INCLUDE keep separate static and dynamic breakdowns.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from backend.config import (
    BASE_DIR,
    IMAGE_EXTENSIONS,
    PROCESSED_METADATA_FILE,
    PROCESSED_SEQUENCE_FILE,
    PROCESSED_STATIC_FILE,
    RAW_DATA_DIR,
    VIDEO_EXTENSIONS,
    ensure_directories,
)
from backend.dataset.manifest import (
    STRUCTURAL_FOLDER_NAMES,
    build_manifest_records,
    normalize_include_label,
)

# Backwards-compatible aliases
_WRAPPER_FOLDER_NAMES = STRUCTURAL_FOLDER_NAMES
_SUPPORTED_MEDIA_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS


def normalize_sign_label(raw_name: str) -> str:
    """Normalize a class folder name into a clean, consistent sign label.

    Examples:
    - '48. Hello'    -> 'Hello'
    - '01_Thank_You' -> 'Thank You'
    - 'a'            -> 'A'
    - '1'            -> '1'
    """
    name = normalize_include_label(raw_name)
    if len(name) == 1 and name.isalpha():
        return name.upper()
    return name


def _is_valid_image(path: Path) -> Tuple[bool, str | None]:
    """Lightweight image integrity check without exhausting RAM."""
    if path.stat().st_size == 0:
        return False, "Zero-byte file"

    try:
        from PIL import Image  # type: ignore

        with Image.open(path) as img:
            img.verify()
        return True, None
    except ImportError:
        pass
    except Exception as exc:
        return False, str(exc)

    try:
        import cv2  # type: ignore

        img = cv2.imread(str(path))
        if img is None or img.size == 0:
            return False, "OpenCV could not decode image"
        return True, None
    except ImportError:
        with path.open("rb") as f:
            head = f.read(16)
        if head.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n", b"BM", b"RIFF", b"GIF8")):
            return True, None
        return False, "Unrecognized image header (install Pillow or OpenCV for full validation)"
    except Exception as exc:
        return False, str(exc)


def _is_valid_video(path: Path) -> Tuple[bool, str | None]:
    """Lightweight video integrity check."""
    if path.stat().st_size == 0:
        return False, "Zero-byte file"

    try:
        import cv2  # type: ignore

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            cap.release()
            return False, "OpenCV could not open video"
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        if frame_count <= 0:
            return False, "Video reports zero frames"
        return True, None
    except ImportError:
        return True, None
    except Exception as exc:
        return False, str(exc)


def _load_metadata_map_for_folder(folder: Path) -> Dict[str, Dict[str, str]]:
    """Load optional `metadata.csv` mapping relative paths to signer/session IDs."""
    csv_path = folder / "metadata.csv"
    if not csv_path.exists():
        return {}

    mapping: Dict[str, Dict[str, str]] = {}
    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rel = (row.get("filepath") or row.get("filename") or "").strip().replace("\\", "/")
                if rel:
                    mapping[rel] = {
                        "signer_id": (row.get("signer_id") or "").strip(),
                        "session_id": (row.get("session_id") or "").strip(),
                        "label": (row.get("label") or "").strip(),
                    }
    except Exception:
        return {}
    return mapping


def load_all_metadata_csvs(raw_dir: Path = RAW_DATA_DIR) -> Dict[str, Dict[str, str]]:
    """Load `metadata.csv` from `data/raw/` and any immediate dataset subfolder."""
    combined: Dict[str, Dict[str, str]] = {}
    if not raw_dir.exists():
        return combined

    combined.update(_load_metadata_map_for_folder(raw_dir))
    for sub in sorted([p for p in raw_dir.iterdir() if p.is_dir() and not p.name.startswith(".")]):
        sub_map = _load_metadata_map_for_folder(sub)
        for key, val in sub_map.items():
            combined[f"{sub.name}/{key}"] = val
            combined.setdefault(key, val)
    return combined


def discover_media_entries(
    raw_dir: Path = RAW_DATA_DIR,
    *,
    compute_hashes: bool = True,
) -> Dict[str, Any]:
    """Recursively discover media files using corrected label, signer, and dedup rules.

    Never modifies, moves, renames, or deletes any original files.
    """
    if not raw_dir.exists():
        return {
            "entries": [],
            "empty_leaf_dirs": [],
            "sources_found": [],
            "metadata_map": {},
            "summary": {},
        }

    metadata_map = load_all_metadata_csvs(raw_dir)
    records, summary = build_manifest_records(
        raw_dir=raw_dir,
        base_dir=BASE_DIR,
        compute_hashes=compute_hashes,
        metadata_map=metadata_map,
    )

    non_empty_dirs: Set[Path] = set()
    sources_set: Set[str] = set()
    entries: List[Dict[str, Any]] = []

    for rec in records:
        fp: Path = rec["abs_path"]
        non_empty_dirs.add(fp.parent)
        sources_set.add(rec["dataset_name"])
        meta = metadata_map.get(rec["rel_to_raw"]) or metadata_map.get(fp.name) or {}

        entries.append(
            {
                "path": fp,
                "rel_path": rec["rel_to_raw"],
                "relative_path": rec["relative_path"],
                "label": rec["class_label"],
                "sign_label": rec["sign_label"],
                "class_label": rec["class_label"],
                "raw_label": fp.parent.name,
                "source": rec["dataset_name"],
                "dataset_name": rec["dataset_name"],
                "source_folder": rec["source_folder"],
                "category": rec["source_folder"],
                "media_type": rec["media_type"],
                "alphabet_type": rec["alphabet_type"],
                "signer_id": rec["signer_id"],
                "sha256_hash": rec["sha256_hash"],
                "duplicate_group_id": rec["duplicate_group_id"],
                "duplicate_status": rec["duplicate_status"],
                "split_group_id": rec["split_group_id"],
                "label_confidence": rec["label_confidence"],
                "notes": rec["notes"],
                "extension": fp.suffix.lower(),
                "meta": meta,
            }
        )

    # Identify empty leaf directories (class folders with zero media files)
    empty_leaf_dirs: List[str] = []
    for d in sorted(raw_dir.rglob("*")):
        if not d.is_dir():
            continue
        rel = d.relative_to(raw_dir)
        if any(part.startswith(".") for part in rel.parts):
            continue
        child_dirs = [c for c in d.iterdir() if c.is_dir() and not c.name.startswith(".")]
        if not child_dirs and d not in non_empty_dirs:
            empty_leaf_dirs.append(str(rel).replace("\\", "/"))

    return {
        "entries": entries,
        "empty_leaf_dirs": empty_leaf_dirs,
        "sources_found": sorted(sources_set),
        "metadata_map": metadata_map,
        "summary": summary,
    }


def find_dataset_root(raw_dir: Path = RAW_DATA_DIR) -> Path | None:
    """Backwards-compatible helper returning `raw_dir` if media files exist."""
    if not raw_dir.exists():
        return None
    discovered = discover_media_entries(raw_dir, compute_hashes=False)
    if discovered["entries"]:
        return raw_dir
    return None


def scan_raw_dataset(
    raw_dir: Path = RAW_DATA_DIR,
    validate_files: bool = True,
    max_corrupted_report: int = 50,
    compute_hashes: bool = True,
) -> Dict[str, Any]:
    """Scan `data/raw/` safely with deduplication, signer ID, and separate modality counts."""
    ensure_directories()
    discovered = discover_media_entries(raw_dir, compute_hashes=compute_hashes)
    entries = discovered["entries"]
    manifest_summary = discovered.get("summary") or {}

    if not entries:
        return {
            "raw_available": False,
            "raw_dir": str(raw_dir),
            "dataset_root": None,
            "dataset_name": None,
            "sources": [],
            "dataset_breakdown": {},
            "data_type": "none",
            "total_classes": 0,
            "total_samples": 0,
            "raw_media_files_total": 0,
            "duplicate_count": 0,
            "duplicate_groups": 0,
            "uncertain_count": 0,
            "uncertain_files": [],
            "image_count": 0,
            "video_count": 0,
            "classes": [],
            "static_classes": [],
            "dynamic_classes": [],
            "empty_classes": discovered["empty_leaf_dirs"],
            "missing_expected_classes": [],
            "overlapping_labels": [],
            "warnings": [],
            "corrupted_files": [],
            "corrupted_count": 0,
            "has_signer_metadata": False,
            "signer_summary": {},
            "message": (
                "No raw ISL dataset found in data/raw/. Place ISLAN under "
                "data/raw/ISLAN/ and INCLUDE under data/raw/INCLUDE/ (see DATASET_GUIDE.md)."
            ),
        }

    class_stats: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {
            "label": "",
            "sign_label": "",
            "alphabet_type": "NA",
            "count": 0,
            "images": 0,
            "videos": 0,
            "corrupted": 0,
            "duplicates": 0,
            "uncertain": 0,
            "sources": set(),
            "signers": set(),
        }
    )
    source_stats: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {
            "raw_media_files": 0,
            "images": 0,
            "videos": 0,
            "duplicates": 0,
            "uncertain": 0,
            "corrupted": 0,
            "labels": set(),
            "static_labels": set(),
            "dynamic_labels": set(),
            "signers": set(),
        }
    )
    corrupted_files: List[Dict[str, str]] = []
    uncertain_files: List[Dict[str, str]] = []
    corrupted_count = 0
    duplicate_count = 0
    uncertain_count = 0
    total_images = 0
    total_videos = 0
    warnings: List[str] = []
    dup_group_ids: Set[str] = set()
    signer_summary: Dict[str, int] = defaultdict(int)

    for entry in entries:
        file_path: Path = entry["path"]
        label: str = entry["class_label"]
        source: str = entry["source"]
        is_img = entry["media_type"] == "image"
        is_dup = entry["duplicate_status"] == "duplicate"
        is_uncertain = (
            "uncertain" in entry["label_confidence"].lower() or label == "unknown"
        )

        source_stats[source]["raw_media_files"] += 1
        if entry["duplicate_group_id"]:
            dup_group_ids.add(entry["duplicate_group_id"])

        if is_dup:
            duplicate_count += 1
            source_stats[source]["duplicates"] += 1
            class_stats[label]["duplicates"] += 1
            # Never count exact duplicates as independent samples!
            continue

        if validate_files:
            ok, reason = _is_valid_image(file_path) if is_img else _is_valid_video(file_path)
            if not ok:
                class_stats[label]["corrupted"] += 1
                source_stats[source]["corrupted"] += 1
                corrupted_count += 1
                if len(corrupted_files) < max_corrupted_report:
                    corrupted_files.append(
                        {
                            "file": entry["rel_path"],
                            "label": label,
                            "reason": reason or "Invalid file",
                        }
                    )
                continue

        if is_uncertain:
            uncertain_count += 1
            source_stats[source]["uncertain"] += 1
            class_stats[label]["uncertain"] += 1
            uncertain_files.append(
                {
                    "file": entry["relative_path"],
                    "label": label,
                    "signer_id": entry["signer_id"],
                    "confidence": entry["label_confidence"],
                    "notes": entry["notes"],
                }
            )
            continue

        st = class_stats[label]
        st["label"] = label
        st["sign_label"] = entry["sign_label"]
        st["alphabet_type"] = entry["alphabet_type"]
        st["sources"].add(source)
        st["signers"].add(entry["signer_id"])

        if is_img:
            st["images"] += 1
            source_stats[source]["images"] += 1
            source_stats[source]["static_labels"].add(label)
            total_images += 1
        else:
            st["videos"] += 1
            source_stats[source]["videos"] += 1
            source_stats[source]["dynamic_labels"].add(label)
            total_videos += 1

        st["count"] += 1
        source_stats[source]["labels"].add(label)
        source_stats[source]["signers"].add(entry["signer_id"])
        signer_summary[f"{source}:{entry['signer_id']}"] += 1

    overlapping_labels: List[Dict[str, Any]] = []
    classes_info: List[Dict[str, Any]] = []
    static_classes: List[Dict[str, Any]] = []
    dynamic_classes: List[Dict[str, Any]] = []

    for label in sorted(class_stats.keys()):
        st = class_stats[label]
        if st["count"] == 0 and st["corrupted"] == 0:
            continue
        src_list = sorted(st["sources"])
        if len(src_list) > 1 and st["count"] > 0:
            overlapping_labels.append({"label": label, "sources": src_list})
        info = {
            "label": label,
            "sign_label": st["sign_label"],
            "alphabet_type": st["alphabet_type"],
            "count": st["count"],
            "images": st["images"],
            "videos": st["videos"],
            "duplicates_excluded": st["duplicates"],
            "uncertain_excluded": st["uncertain"],
            "corrupted": st["corrupted"],
            "sources": src_list,
            "signers": sorted(st["signers"]),
        }
        classes_info.append(info)
        if st["images"] > 0:
            static_classes.append(info)
        if st["videos"] > 0:
            dynamic_classes.append(info)

    if overlapping_labels:
        preview = ", ".join(item["label"] for item in overlapping_labels[:8])
        warnings.append(
            f"{len(overlapping_labels)} label(s) appear in multiple datasets ({preview}). "
            "Verify they represent the same sign before combining."
        )
    if duplicate_count > 0:
        warnings.append(
            f"Excluded {duplicate_count} exact SHA-256 duplicate file(s) across {len(dup_group_ids)} "
            "duplicate group(s) from independent sample counts (original files untouched)."
        )
    if uncertain_count > 0:
        warnings.append(
            f"Excluded {uncertain_count} uncertain/unpaired file(s) from clean counts pending manual review."
        )

    dataset_breakdown = {
        src: {
            "raw_media_files": info["raw_media_files"],
            "images": info["images"],
            "videos": info["videos"],
            "total": info["images"] + info["videos"],
            "duplicates_excluded": info["duplicates"],
            "uncertain_excluded": info["uncertain"],
            "corrupted": info["corrupted"],
            "num_classes": len(info["labels"]),
            "num_static_classes": len(info["static_labels"]),
            "num_dynamic_classes": len(info["dynamic_labels"]),
            "signers": sorted(info["signers"]),
        }
        for src, info in sorted(source_stats.items())
    }

    total_samples = total_images + total_videos
    if total_images > 0 and total_videos > 0:
        data_type = "mixed"
    elif total_videos > 0:
        data_type = "videos"
    elif total_images > 0:
        data_type = "images"
    else:
        data_type = "none"

    has_known_signers = any(
        not key.endswith(":unknown") for key in signer_summary.keys()
    )
    if any(key.endswith(":unknown") for key in signer_summary.keys()):
        unknown_srcs = sorted(
            key.split(":", 1)[0] for key in signer_summary.keys() if key.endswith(":unknown")
        )
        warnings.append(
            f"Signer identity is 'unknown' for some/all samples in: {', '.join(unknown_srcs)}. "
            "Signer-independent splitting cannot be guaranteed for those samples."
        )

    sources = sorted(dataset_breakdown.keys())
    dataset_name = " + ".join(sources) if sources else "Custom ISL Dataset"
    non_empty_classes = [c for c in classes_info if c["count"] > 0]
    missing_expected = manifest_summary.get("missing_expected_classes", [])

    return {
        "raw_available": total_samples > 0,
        "raw_dir": str(raw_dir),
        "dataset_root": str(raw_dir),
        "dataset_name": dataset_name,
        "sources": sources,
        "dataset_breakdown": dataset_breakdown,
        "data_type": data_type,
        "total_classes": len(non_empty_classes),
        "total_samples": total_samples,
        "raw_media_files_total": len(entries),
        "duplicate_count": duplicate_count,
        "duplicate_groups": len(dup_group_ids),
        "uncertain_count": uncertain_count,
        "uncertain_files": uncertain_files,
        "image_count": total_images,
        "video_count": total_videos,
        "classes": classes_info,
        "static_classes": static_classes,
        "dynamic_classes": dynamic_classes,
        "empty_classes": discovered["empty_leaf_dirs"],
        "missing_expected_classes": missing_expected,
        "overlapping_labels": overlapping_labels,
        "warnings": warnings,
        "corrupted_files": corrupted_files,
        "corrupted_count": corrupted_count,
        "has_signer_metadata": has_known_signers,
        "signer_summary": dict(sorted(signer_summary.items())),
        "scope_note": "Isolated sign recognition only (no continuous sentence translation).",
        "message": (
            f"Found {total_samples} clean unique sample(s) ({total_images} images, {total_videos} videos) "
            f"across {len(non_empty_classes)} class(es) from {dataset_name} "
            f"(excluded {duplicate_count} duplicate(s), {uncertain_count} uncertain, {corrupted_count} corrupted)."
            if total_samples > 0
            else "Folders exist in data/raw/, but no valid image/video samples were found."
        ),
    }


def get_processed_status() -> Dict[str, Any]:
    """Read status of preprocessed landmark `.npz` files if present."""
    ensure_directories()
    static_exists = PROCESSED_STATIC_FILE.exists()
    seq_exists = PROCESSED_SEQUENCE_FILE.exists()
    metadata: Dict[str, Any] = {}

    if PROCESSED_METADATA_FILE.exists():
        try:
            metadata = json.loads(PROCESSED_METADATA_FILE.read_text(encoding="utf-8"))
        except Exception:
            metadata = {}

    return {
        "processed_available": static_exists or seq_exists,
        "static_file_exists": static_exists,
        "static_file_size_kb": round(PROCESSED_STATIC_FILE.stat().st_size / 1024, 2)
        if static_exists
        else 0.0,
        "sequence_file_exists": seq_exists,
        "sequence_file_size_kb": round(PROCESSED_SEQUENCE_FILE.stat().st_size / 1024, 2)
        if seq_exists
        else 0.0,
        "metadata": metadata,
    }


def get_full_dataset_status(validate_files: bool = True) -> Dict[str, Any]:
    """Combine raw folder scan and processed landmark metadata."""
    raw = scan_raw_dataset(validate_files=validate_files)
    processed = get_processed_status()

    if processed["processed_available"] and not raw["raw_available"]:
        readiness = "processed_only"
    elif processed["processed_available"] and raw["raw_available"]:
        readiness = "ready_to_train"
    elif raw["raw_available"]:
        readiness = "needs_preprocessing"
    else:
        readiness = "pending_dataset"

    return {
        "readiness": readiness,
        "raw": raw,
        "processed": processed,
    }
