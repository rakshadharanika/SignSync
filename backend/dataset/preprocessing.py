"""Memory-efficient MediaPipe hand-landmark extraction pipeline (code ready; safe for 8 GB RAM).

Design guarantees:
- NEVER modifies, deletes, moves, or overwrites original raw images or videos.
- Keeps static image and dynamic video pipelines SEPARATE:
  * `preprocess_islan_static()`     -> `data/processed/islan_static/`
  * `preprocess_islan_dynamic()`    -> `data/processed/islan_dynamic/`
  * `preprocess_include_greetings()` -> `data/processed/include_greetings/`
- Resizes images and video frames so the longest dimension <= 960 px (preserving
  aspect ratio, never upscaling) before calling MediaPipe to save ~23x RAM on
  16 MP ISLAN photos and speed up CPU inference.
- Streams videos frame-by-frame via `cv2.VideoCapture` (never holds decoded
  video frames in RAM).
- Excludes exact SHA-256 duplicates and uncertain unpaired files by default.
- Preserves `signer_id`, `split_group_id`, `sha256_hash`, `duplicate_group_id`,
  `alphabet_type`, `sign_label`, and `class_label` inside output `.npz` archives.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from backend.config import (
    FEATURES_PER_FRAME,
    MAX_IMAGE_DIM,
    MAX_VIDEO_DIM,
    NUM_HANDS,
    PROCESSED_INCLUDE_DYNAMIC_DIR,
    PROCESSED_ISLAN_DYNAMIC_DIR,
    PROCESSED_ISLAN_STATIC_DIR,
    PROCESSED_METADATA_FILE,
    PROCESSED_SEQUENCE_FILE,
    PROCESSED_STATIC_FILE,
    RAW_DATA_DIR,
    SEQUENCE_LENGTH,
    ensure_directories,
)
from backend.dataset.manager import discover_media_entries
from backend.ml.preprocessing_utils import (
    pack_hands_feature_vector,
    pad_or_resample_sequence,
    static_vector_to_sequence,
)


def resize_keep_aspect(frame: np.ndarray, max_dim: int = MAX_IMAGE_DIM) -> np.ndarray:
    """Downscale an image/frame so `max(height, width) <= max_dim`, preserving aspect ratio.

    - Never modifies the original file on disk.
    - Never upscales images that are already <= `max_dim`.
    - Uses `cv2.INTER_AREA` when OpenCV is available (clean downsampling).
    """
    if max_dim <= 0 or frame.ndim < 2:
        return frame
    h, w = frame.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return frame

    scale = max_dim / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    import cv2  # type: ignore

    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _check_cv_and_mediapipe() -> Tuple[Any, Any]:
    """Import cv2 and mediapipe.solutions.hands with clear beginner error messages."""
    try:
        import cv2  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV (cv2) is not installed. Note: mediapipe==0.10.21 installs "
            "opencv-contrib-python automatically (do not install duplicate opencv-python)."
        ) from exc

    try:
        import mediapipe as mp  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "MediaPipe is not installed. Run: pip install mediapipe==0.10.21"
        ) from exc

    if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "hands"):
        raise RuntimeError(
            "Installed MediaPipe version does not expose mp.solutions.hands. "
            "Install a compatible version: pip install mediapipe==0.10.21"
        )

    return cv2, mp


def _extract_from_rgb_frame(rgb_frame: np.ndarray, hands_model: Any) -> Optional[np.ndarray]:
    """Run MediaPipe Hands on an RGB numpy array and return a 126-dim vector or None."""
    results = hands_model.process(rgb_frame)
    if not results or not getattr(results, "multi_hand_landmarks", None):
        return None

    extracted_hands: List[List[List[float]]] = []
    handedness_labels: List[str] = []

    for idx, hand_lm in enumerate(results.multi_hand_landmarks[:NUM_HANDS]):
        coords = [[float(lm.x), float(lm.y), float(lm.z)] for lm in hand_lm.landmark]
        extracted_hands.append(coords)
        if (
            getattr(results, "multi_handedness", None)
            and idx < len(results.multi_handedness)
            and results.multi_handedness[idx].classification
        ):
            handedness_labels.append(results.multi_handedness[idx].classification[0].label)
        else:
            handedness_labels.append("Left" if idx == 0 else "Right")

    return pack_hands_feature_vector(extracted_hands, handedness_labels)


def _select_entries(
    entries: List[Dict[str, Any]],
    *,
    sources_filter: Optional[List[str]] = None,
    media_type_filter: Optional[str] = None,
    exclude_duplicates: bool = True,
    exclude_uncertain: bool = True,
    max_samples_per_class: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Filter discovered entries cleanly with duplicate/uncertainty/modality guards."""
    stats = {
        "excluded_duplicates": 0,
        "excluded_uncertain": 0,
        "excluded_source": 0,
        "excluded_modality": 0,
    }

    allowed_sources = (
        {s.strip().lower() for s in sources_filter if s.strip()} if sources_filter else None
    )
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for entry in entries:
        if allowed_sources is not None and entry["source"].lower() not in allowed_sources:
            stats["excluded_source"] += 1
            continue
        if media_type_filter is not None and entry["media_type"] != media_type_filter:
            stats["excluded_modality"] += 1
            continue
        if exclude_duplicates and entry.get("duplicate_status") == "duplicate":
            stats["excluded_duplicates"] += 1
            continue
        is_uncertain = (
            "uncertain" in str(entry.get("label_confidence", "")).lower()
            or entry.get("class_label") == "unknown"
        )
        if exclude_uncertain and is_uncertain:
            stats["excluded_uncertain"] += 1
            continue
        grouped[entry["class_label"]].append(entry)

    selected: List[Dict[str, Any]] = []
    for label in sorted(grouped.keys()):
        items = grouped[label]
        if max_samples_per_class is not None and max_samples_per_class > 0:
            items = items[:max_samples_per_class]
        selected.extend(items)
    return selected, stats


def preprocess_raw_dataset(
    raw_dir: Path = RAW_DATA_DIR,
    sequence_length: int = SEQUENCE_LENGTH,
    max_samples_per_class: Optional[int] = None,
    sources_filter: Optional[List[str]] = None,
    media_type_filter: Optional[str] = None,
    max_video_frames: int = 60,
    max_image_dim: int = MAX_IMAGE_DIM,
    max_video_dim: int = MAX_VIDEO_DIM,
    min_detection_confidence: float = 0.5,
    exclude_duplicates: bool = True,
    exclude_uncertain: bool = True,
    output_dir: Optional[Path] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """Extract normalized MediaPipe hand landmarks (memory-efficient, batch-safe).

    Use `media_type_filter="image"` for static pipelines and
    `media_type_filter="video"` for dynamic pipelines so images and videos stay separate.
    """
    ensure_directories()

    if media_type_filter not in (None, "image", "video"):
        raise ValueError("media_type_filter must be None, 'image', or 'video'.")

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        static_out = output_dir / PROCESSED_STATIC_FILE.name
        seq_out = output_dir / PROCESSED_SEQUENCE_FILE.name
        meta_out = output_dir / PROCESSED_METADATA_FILE.name
    else:
        static_out = PROCESSED_STATIC_FILE
        seq_out = PROCESSED_SEQUENCE_FILE
        meta_out = PROCESSED_METADATA_FILE

    # Safety guard: refuse to write outputs inside data/raw/
    raw_resolved = raw_dir.resolve()
    for target in (static_out.resolve(), seq_out.resolve(), meta_out.resolve()):
        try:
            target.relative_to(raw_resolved)
        except ValueError:
            continue
        raise ValueError(f"Safety refusal: output '{target}' must NOT be inside data/raw/.")

    discovered = discover_media_entries(raw_dir, compute_hashes=True)
    all_entries = discovered["entries"]
    if not all_entries:
        raise FileNotFoundError(
            "No raw dataset found under data/raw/. Place ISLAN under data/raw/ISLAN/ "
            "and/or INCLUDE under data/raw/INCLUDE/."
        )

    tasks, filter_stats = _select_entries(
        all_entries,
        sources_filter=sources_filter,
        media_type_filter=media_type_filter,
        exclude_duplicates=exclude_duplicates,
        exclude_uncertain=exclude_uncertain,
        max_samples_per_class=max_samples_per_class,
    )
    if not tasks:
        raise ValueError(
            f"No eligible files remained after filtering (sources={sources_filter}, "
            f"media_type={media_type_filter}, stats={filter_stats})."
        )

    cv2, mp = _check_cv_and_mediapipe()
    start_time = time.perf_counter()

    X_static: List[np.ndarray] = []
    X_seq: List[np.ndarray] = []
    y_labels: List[str] = []
    sign_labels: List[str] = []
    alphabet_types: List[str] = []
    signer_ids: List[str] = []
    groups: List[str] = []
    dup_groups: List[str] = []
    sha256_hashes: List[str] = []
    sources: List[str] = []
    media_types: List[str] = []
    is_real_sequence: List[bool] = []
    rel_paths: List[str] = []

    skipped_no_hand = 0
    skipped_unreadable = 0
    processed_images = 0
    processed_videos = 0
    source_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: {"images": 0, "videos": 0})

    need_images = any(e["media_type"] == "image" for e in tasks)
    need_videos = any(e["media_type"] == "video" for e in tasks)

    static_hands = (
        mp.solutions.hands.Hands(
            static_image_mode=True,
            max_num_hands=NUM_HANDS,
            model_complexity=0,
            min_detection_confidence=min_detection_confidence,
        )
        if need_images
        else None
    )
    video_hands = (
        mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=NUM_HANDS,
            model_complexity=0,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=0.5,
        )
        if need_videos
        else None
    )

    try:
        total = len(tasks)
        for idx, entry in enumerate(tasks, start=1):
            label: str = entry["class_label"]
            file_path: Path = entry["path"]
            media_type: str = entry["media_type"]
            source: str = entry["source"]

            if media_type == "image" and static_hands is not None:
                img_bgr = cv2.imread(str(file_path))
                if img_bgr is None or img_bgr.size == 0:
                    skipped_unreadable += 1
                else:
                    # Resize in memory only (preserves aspect ratio & original file on disk)
                    img_bgr = resize_keep_aspect(img_bgr, max_dim=max_image_dim)
                    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
                    vec = _extract_from_rgb_frame(img_rgb, static_hands)
                    del img_bgr, img_rgb
                    if vec is None:
                        skipped_no_hand += 1
                    else:
                        X_static.append(vec)
                        X_seq.append(static_vector_to_sequence(vec, target_length=sequence_length))
                        y_labels.append(label)
                        sign_labels.append(entry["sign_label"])
                        alphabet_types.append(entry["alphabet_type"])
                        signer_ids.append(entry["signer_id"])
                        groups.append(entry["split_group_id"])
                        dup_groups.append(entry["duplicate_group_id"])
                        sha256_hashes.append(entry["sha256_hash"])
                        sources.append(source)
                        media_types.append("image")
                        is_real_sequence.append(False)
                        rel_paths.append(entry["relative_path"])
                        processed_images += 1
                        source_counts[source]["images"] += 1

            elif media_type == "video" and video_hands is not None:
                # Stream video frame-by-frame to keep 8 GB RAM usage low
                cap = cv2.VideoCapture(str(file_path))
                if not cap.isOpened():
                    cap.release()
                    skipped_unreadable += 1
                else:
                    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    step = max(1, total_frames // max_video_frames) if total_frames > 0 else 1
                    frame_vectors: List[np.ndarray] = []
                    frame_idx = 0
                    try:
                        while True:
                            ok, frame_bgr = cap.read()
                            if not ok:
                                break
                            if frame_idx % step == 0:
                                frame_bgr = resize_keep_aspect(frame_bgr, max_dim=max_video_dim)
                                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                                vec = _extract_from_rgb_frame(frame_rgb, video_hands)
                                del frame_bgr, frame_rgb
                                if vec is not None:
                                    frame_vectors.append(vec)
                            frame_idx += 1
                    finally:
                        cap.release()

                    if not frame_vectors:
                        skipped_no_hand += 1
                    else:
                        seq = pad_or_resample_sequence(frame_vectors, target_length=sequence_length)
                        mid_vec = frame_vectors[len(frame_vectors) // 2]
                        X_static.append(mid_vec)
                        X_seq.append(seq)
                        y_labels.append(label)
                        sign_labels.append(entry["sign_label"])
                        alphabet_types.append(entry["alphabet_type"])
                        signer_ids.append(entry["signer_id"])
                        groups.append(entry["split_group_id"])
                        dup_groups.append(entry["duplicate_group_id"])
                        sha256_hashes.append(entry["sha256_hash"])
                        sources.append(source)
                        media_types.append("video")
                        is_real_sequence.append(True)
                        rel_paths.append(entry["relative_path"])
                        processed_videos += 1
                        source_counts[source]["videos"] += 1

            if progress_callback and (idx % 10 == 0 or idx == total):
                pct = round((idx / total) * 100, 1)
                progress_callback(pct, f"Processed {idx}/{total} files ({source} / {label})")
    finally:
        if static_hands is not None:
            static_hands.close()
        if video_hands is not None:
            video_hands.close()

    if not y_labels:
        raise RuntimeError(
            "No hands were detected in any eligible dataset files. Check lighting, "
            "framing, or lower min_detection_confidence."
        )

    elapsed = round(time.perf_counter() - start_time, 2)
    class_labels = sorted(set(y_labels))
    label_to_idx = {lbl: i for i, lbl in enumerate(class_labels)}
    y_idx = np.array([label_to_idx[lbl] for lbl in y_labels], dtype=np.int32)

    common_payload = {
        "y": y_idx,
        "y_labels": np.array(y_labels, dtype=object),
        "sign_labels": np.array(sign_labels, dtype=object),
        "alphabet_types": np.array(alphabet_types, dtype=object),
        "signer_ids": np.array(signer_ids, dtype=object),
        "groups": np.array(groups, dtype=object),
        "duplicate_groups": np.array(dup_groups, dtype=object),
        "sha256_hashes": np.array(sha256_hashes, dtype=object),
        "sources": np.array(sources, dtype=object),
        "media_types": np.array(media_types, dtype=object),
        "is_real_sequence": np.array(is_real_sequence, dtype=bool),
        "relative_paths": np.array(rel_paths, dtype=object),
        "classes": np.array(class_labels, dtype=object),
    }

    if processed_images > 0 or media_type_filter == "image":
        np.savez_compressed(
            static_out,
            X=np.stack(X_static, axis=0).astype(np.float32),
            **common_payload,
        )
    if processed_videos > 0 or media_type_filter == "video" or media_type_filter is None:
        np.savez_compressed(
            seq_out,
            X=np.stack(X_seq, axis=0).astype(np.float32),
            **common_payload,
        )

    has_known_signers = any(s != "unknown" for s in signer_ids)
    all_signers_known = all(s != "unknown" for s in signer_ids)
    active_sources = sorted(source_counts.keys())

    metadata: Dict[str, Any] = {
        "dataset_name": " + ".join(active_sources) if active_sources else "Custom ISL Dataset",
        "dataset_root": str(raw_dir),
        "output_dir": str(meta_out.parent),
        "sources": active_sources,
        "media_type_filter": media_type_filter or "all",
        "max_image_dim": max_image_dim,
        "max_video_dim": max_video_dim,
        "max_video_frames": max_video_frames,
        "exclude_duplicates": exclude_duplicates,
        "exclude_uncertain": exclude_uncertain,
        "filter_stats": filter_stats,
        "source_counts": {k: dict(v) for k, v in sorted(source_counts.items())},
        "processed_at": datetime.now(timezone.utc).isoformat(),
        "processing_time_seconds": elapsed,
        "feature_dim": FEATURES_PER_FRAME,
        "num_hands": NUM_HANDS,
        "sequence_length": sequence_length,
        "classes": class_labels,
        "num_classes": len(class_labels),
        "static_samples": len(X_static),
        "sequence_samples": len(X_seq),
        "real_video_sequences": processed_videos,
        "replicated_static_windows": processed_images,
        "has_real_sequences": processed_videos > 0,
        "has_mixed_modalities": processed_images > 0 and processed_videos > 0,
        "has_known_signers": has_known_signers,
        "all_signers_known": all_signers_known,
        "unique_signer_ids": sorted(set(signer_ids)),
        "processed_images": processed_images,
        "processed_videos": processed_videos,
        "skipped_no_hand": skipped_no_hand,
        "skipped_unreadable": skipped_unreadable,
        "normalization": "wrist-relative + max-Euclidean-scale, Left[0:63] + Right[63:126]",
        "scope_note": "Isolated sign recognition only (no continuous sentence translation).",
        "class_counts": {
            lbl: int(sum(1 for y in y_labels if y == lbl)) for lbl in class_labels
        },
    }

    meta_out.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def preprocess_islan_static(
    raw_dir: Path = RAW_DATA_DIR,
    output_dir: Path = PROCESSED_ISLAN_STATIC_DIR,
    max_image_dim: int = MAX_IMAGE_DIM,
    min_detection_confidence: float = 0.5,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """Dedicated pipeline for ISLAN static alphabet & number images (A-Z sep single/double, 1-10)."""
    return preprocess_raw_dataset(
        raw_dir=raw_dir,
        sources_filter=["ISLAN"],
        media_type_filter="image",
        max_image_dim=max_image_dim,
        min_detection_confidence=min_detection_confidence,
        exclude_duplicates=True,
        exclude_uncertain=True,
        output_dir=output_dir,
        progress_callback=progress_callback,
    )


def preprocess_islan_dynamic(
    raw_dir: Path = RAW_DATA_DIR,
    output_dir: Path = PROCESSED_ISLAN_DYNAMIC_DIR,
    sequence_length: int = SEQUENCE_LENGTH,
    max_video_dim: int = MAX_VIDEO_DIM,
    max_video_frames: int = 60,
    min_detection_confidence: float = 0.5,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """Dedicated pipeline for ISLAN dynamic J_double and Z_single videos."""
    return preprocess_raw_dataset(
        raw_dir=raw_dir,
        sources_filter=["ISLAN"],
        media_type_filter="video",
        sequence_length=sequence_length,
        max_video_dim=max_video_dim,
        max_video_frames=max_video_frames,
        min_detection_confidence=min_detection_confidence,
        exclude_duplicates=True,
        exclude_uncertain=True,
        output_dir=output_dir,
        progress_callback=progress_callback,
    )


def preprocess_include_greetings(
    raw_dir: Path = RAW_DATA_DIR,
    output_dir: Path = PROCESSED_INCLUDE_DYNAMIC_DIR,
    sequence_length: int = SEQUENCE_LENGTH,
    max_video_dim: int = MAX_VIDEO_DIM,
    max_video_frames: int = 60,
    min_detection_confidence: float = 0.5,
    progress_callback: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """Dedicated pipeline for INCLUDE Greetings dynamic videos (9 classes)."""
    return preprocess_raw_dataset(
        raw_dir=raw_dir,
        sources_filter=["INCLUDE"],
        media_type_filter="video",
        sequence_length=sequence_length,
        max_video_dim=max_video_dim,
        max_video_frames=max_video_frames,
        min_detection_confidence=min_detection_confidence,
        exclude_duplicates=True,
        exclude_uncertain=True,
        output_dir=output_dir,
        progress_callback=progress_callback,
    )
