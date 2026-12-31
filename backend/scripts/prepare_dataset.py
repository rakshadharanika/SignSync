"""CLI script to inspect datasets, write interim CSV manifests, or extract landmarks.

Usage (from project root on Windows 11):
    python -B -m backend.scripts.prepare_dataset --scan-only
    python -B -m backend.scripts.prepare_dataset --write-manifest
    python -B -m backend.scripts.prepare_dataset --pipeline include_greetings
    python -B -m backend.scripts.prepare_dataset --pipeline islan_static
    python -B -m backend.scripts.prepare_dataset --pipeline islan_dynamic
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from backend.config import (
    DATASET_MANIFEST_FILE,
    MANIFEST_SUMMARY_FILE,
    MAX_IMAGE_DIM,
    RAW_DATA_DIR,
    SEQUENCE_LENGTH,
)
from backend.dataset.manager import scan_raw_dataset
from backend.dataset.manifest import write_dataset_manifest
from backend.dataset.preprocessing import (
    preprocess_include_greetings,
    preprocess_islan_dynamic,
    preprocess_islan_static,
    preprocess_raw_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect data/raw/, generate interim CSV manifests, or extract landmarks."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW_DATA_DIR,
        help="Path to raw dataset folder (default: data/raw).",
    )
    parser.add_argument(
        "--pipeline",
        choices=["islan_static", "islan_dynamic", "include_greetings", "custom"],
        default="custom",
        help="Separate pipeline selector (recommended: keep static & dynamic separate).",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        default=None,
        help="Optional dataset filter for custom pipeline (e.g., ISLAN or INCLUDE).",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=SEQUENCE_LENGTH,
        help=f"Fixed sequence length for videos (default: {SEQUENCE_LENGTH}).",
    )
    parser.add_argument(
        "--max-dim",
        type=int,
        default=MAX_IMAGE_DIM,
        help=f"Max image/frame dimension preserving aspect ratio (default: {MAX_IMAGE_DIM}).",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=None,
        help="Optional cap per class to keep RAM/CPU usage low on 8 GB RAM.",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.5,
        help="MediaPipe minimum hand detection confidence (default: 0.5).",
    )
    parser.add_argument(
        "--scan-only",
        action="store_true",
        help="Only inspect and validate raw folders without extracting landmarks.",
    )
    parser.add_argument(
        "--write-manifest",
        action="store_true",
        help="Write deduplicated CSV manifest to data/interim/ without running MediaPipe.",
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=DATASET_MANIFEST_FILE,
        help=f"Output CSV manifest path (default: {DATASET_MANIFEST_FILE}).",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=MANIFEST_SUMMARY_FILE,
        help=f"Output manifest summary JSON path (default: {MANIFEST_SUMMARY_FILE}).",
    )
    args = parser.parse_args()

    if args.write_manifest:
        print("=== Generating Read-Only Dataset Manifest ===")
        m_path, s_path, summary = write_dataset_manifest(
            raw_dir=args.raw_dir,
            manifest_path=args.manifest_out,
            summary_path=args.summary_out,
        )
        print(f"Manifest saved: {m_path}")
        print(f"Summary saved:  {s_path}")
        print(
            f"Total media: {summary['total_media_files']} | "
            f"Unique/canonical: {summary['canonical_or_unique_files']} | "
            f"Clean primary: {summary['clean_primary_samples']} | "
            f"Duplicates: {summary['duplicate_files']} | "
            f"Uncertain: {summary['uncertain_non_dup_files']} | "
            f"Skipped hidden/meta: {summary['skipped_hidden_or_metadata_files']}"
        )
        return

    print("=== SignSpeak Multi-Dataset Scanner ===")
    report = scan_raw_dataset(raw_dir=args.raw_dir, validate_files=True)
    print(report["message"])
    if report["dataset_breakdown"]:
        print("Sources found:", json.dumps(report["dataset_breakdown"], indent=2))
    if report["warnings"]:
        print("Warnings:")
        for w in report["warnings"]:
            print(f"  - {w}")
    if report["missing_expected_classes"]:
        print("Missing / notable class gaps:")
        for m in report["missing_expected_classes"][:15]:
            print(f"  - {m}")
    print(
        f"Clean classes: {report['total_classes']} | Clean unique samples: {report['total_samples']} "
        f"| Duplicates excluded: {report['duplicate_count']} | Uncertain excluded: {report['uncertain_count']} "
        f"| Corrupted: {report['corrupted_count']}"
    )

    if args.scan_only:
        print(json.dumps(report, indent=2))
        return

    if not report["raw_available"]:
        print("\nCannot preprocess: no valid ISL dataset found.")
        raise SystemExit(1)

    print(f"\n=== Starting MediaPipe Landmark Extraction (pipeline={args.pipeline}) ===")

    def on_progress(pct: float, msg: str) -> None:
        print(f"[{pct:5.1f}%] {msg}")

    if args.pipeline == "islan_static":
        metadata = preprocess_islan_static(
            raw_dir=args.raw_dir,
            max_image_dim=args.max_dim,
            min_detection_confidence=args.min_confidence,
            progress_callback=on_progress,
        )
    elif args.pipeline == "islan_dynamic":
        metadata = preprocess_islan_dynamic(
            raw_dir=args.raw_dir,
            sequence_length=args.seq_len,
            max_video_dim=args.max_dim,
            min_detection_confidence=args.min_confidence,
            progress_callback=on_progress,
        )
    elif args.pipeline == "include_greetings":
        metadata = preprocess_include_greetings(
            raw_dir=args.raw_dir,
            sequence_length=args.seq_len,
            max_video_dim=args.max_dim,
            min_detection_confidence=args.min_confidence,
            progress_callback=on_progress,
        )
    else:
        metadata = preprocess_raw_dataset(
            raw_dir=args.raw_dir,
            sequence_length=args.seq_len,
            max_samples_per_class=args.max_per_class,
            sources_filter=args.sources,
            max_image_dim=args.max_dim,
            max_video_dim=args.max_dim,
            min_detection_confidence=args.min_confidence,
            progress_callback=on_progress,
        )

    print("\n=== Preprocessing Complete ===")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
