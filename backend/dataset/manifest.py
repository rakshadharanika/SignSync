"""Read-only dataset parsing, SHA-256 deduplication, signer ID, and CSV manifest builder.

Strictly read-only with respect to `data/raw/`: never moves, renames, deletes,
or overwrites any original dataset file or metadata file.

Implemented rules:
1. ISLAN Alphabets:
   - Single-Handed and Double-Handed remain SEPARATE classes:
     e.g. `A_single` vs `A_double`.
   - `Single Handed Alphabets` / `Double Handed Alphabets` / `Number` /
     `Signer_1`..`Signer_6` are structural metadata, NEVER sign classes.
2. ISLAN Numbers:
   - Only `1` through `10` exist in the extracted dataset; digit `0` is NOT invented.
3. ISLAN Multi-Signers & J/Z Videos:
   - Identical copies inside `Multi-Signers/` are linked via SHA-256 to their
     canonical copy in `Alphabets/` or `Numbers/` (not counted twice).
   - Signer IDs (`signer_1`..`signer_6`) are verified from folder names and
     consistent filename digits.
   - `J1..J6.mp4` -> `J_double` (dynamic video), `z1..z6.mp4` -> `Z_single`
     (dynamic video), matching `Signer_1` subfolders and filename casing.
   - Unpaired alternate image takes (`Signer_6/d6.jpg`, `Signer_1/Number/61(1).jpg`)
     are flagged honestly as uncertain so they are not silently mixed into training.
4. INCLUDE Greetings:
   - Cleaned word/phrase labels (stripping leading `"48. "` prefixes).
   - Filenames (`MVI_XXXX.MOV`) carry no signer metadata -> `signer_id = "unknown"`.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from backend.config import (
    BASE_DIR,
    DATASET_MANIFEST_FILE,
    IMAGE_EXTENSIONS,
    INTERIM_DATA_DIR,
    MANIFEST_SUMMARY_FILE,
    RAW_DATA_DIR,
    VIDEO_EXTENSIONS,
)

SUPPORTED_MEDIA_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS

MANIFEST_FIELDNAMES = [
    "relative_path",
    "dataset_name",
    "source_folder",
    "sign_label",
    "class_label",
    "media_type",
    "alphabet_type",
    "signer_id",
    "sha256_hash",
    "duplicate_group_id",
    "duplicate_status",
    "split_group_id",
    "label_confidence",
    "notes",
]

# Structural / non-label folder names that must never become sign class labels
STRUCTURAL_FOLDER_NAMES = {
    "images",
    "image",
    "videos",
    "video",
    "rgb",
    "original",
    "raw",
    "train",
    "test",
    "val",
    "validation",
    "data",
    "dataset",
    "static",
    "dynamic",
    "alphabets",
    "alphabet",
    "single handed",
    "double handed",
    "single handed alphabets",
    "double handed alphabets",
    "single_handed_alphabets",
    "double_handed_alphabets",
    "letters",
    "numbers",
    "number",
    "digits",
    "words",
    "frames",
    "multi-signers",
    "multi_signers",
    "multisigners",
}

_SIGNER_DIR_RE = re.compile(r"^signer[_\-\s]?(\d+)$", re.IGNORECASE)
_ISLAN_LETTER_FILE_RE = re.compile(r"^([A-Za-z])([1-6])(?:\((\d+)\))?$")
_ISLAN_NUMBER_FILE_RE = re.compile(r"^(10|[1-9])([1-6])(?:\((\d+)\))?$")
_INCLUDE_PREFIX_RE = re.compile(r"^\d+\s*[.\-_)]\s*(?=[A-Za-z])")


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Stream-compute SHA-256 hash without loading large files into RAM."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def is_hidden_or_metadata_file(rel_parts: Tuple[str, ...]) -> bool:
    """Skip macOS AppleDouble (`._*`), `.picasa.ini`, `.DS_Store`, etc."""
    return any(part.startswith(".") for part in rel_parts)


def normalize_include_label(raw_name: str) -> str:
    """Clean INCLUDE folder name (e.g., `'48. Hello'` -> `'Hello'`)."""
    name = raw_name.strip()
    if not name:
        return name
    stripped = _INCLUDE_PREFIX_RE.sub("", name).strip()
    if stripped:
        name = stripped
    if "_" in name:
        name = re.sub(r"\s+", " ", name.replace("_", " ")).strip()
    return name


def _extract_signer_from_parts(rel_parts: Tuple[str, ...]) -> Optional[str]:
    """Return `signer_<N>` if a `Signer_<N>` directory appears in the path."""
    for part in rel_parts:
        m = _SIGNER_DIR_RE.match(part.strip())
        if m:
            return f"signer_{int(m.group(1))}"
    return None


def _parse_islan_entry(file_path: Path, rel_parts: Tuple[str, ...], media_type: str) -> Dict[str, Any]:
    """Parse an ISLAN file into honest sign/class/alphabet/signer/confidence fields.

    `rel_parts` starts at the dataset folder name, e.g.:
    `('ISLAN', 'Alphabets', 'Alphabets', 'Single Handed', 'A', 'a1.jpg')`
    """
    parts_lower = [p.lower() for p in rel_parts]
    stem = file_path.stem
    parent_name = file_path.parent.name
    parent_lower = parent_name.lower()
    notes: List[str] = []

    top_cat = rel_parts[1].lower() if len(rel_parts) >= 2 else ""

    # ------------------------------------------------------------------
    # Case 1: ISLAN/Alphabets/.../(Single Handed | Double Handed)/<L>/file
    # ------------------------------------------------------------------
    if top_cat in {"alphabets", "alphabet"} or "single handed" in parts_lower or "double handed" in parts_lower:
        alphabet_type = "NA"
        if any("single handed" in p or "single_handed" in p for p in parts_lower):
            alphabet_type = "single"
        elif any("double handed" in p or "double_handed" in p for p in parts_lower):
            alphabet_type = "double"

        letter = parent_name.strip().upper()
        if len(letter) == 1 and letter.isalpha() and alphabet_type in {"single", "double"}:
            sign_label = letter
            class_label = f"{letter}_{alphabet_type}"

            # Signer ID verified from filename suffix <L><1..6>
            m_letter = _ISLAN_LETTER_FILE_RE.match(stem)
            signer_id = "unknown"
            if m_letter and m_letter.group(1).upper() == letter:
                signer_id = f"signer_{int(m_letter.group(2))}"
            else:
                notes.append(f"Filename '{file_path.name}' did not match expected <Letter><1-6> signer pattern.")

            label_confidence = "verified"
            # Flag the known cross-folder Z1.jpg casing anomaly honestly
            if alphabet_type == "single" and letter == "Z" and stem == "Z1":
                notes.append(
                    "Uppercase Z1.jpg inside Single Handed/Z/ (checked for exact SHA-256 duplicate with Double Handed/Z/Z1.jpg)."
                )
                label_confidence = "ambiguous_cross_folder_copy"

            return {
                "dataset_name": "ISLAN",
                "source_folder": f"Alphabets/{alphabet_type.capitalize()} Handed",
                "sign_label": sign_label,
                "class_label": class_label,
                "alphabet_type": alphabet_type,
                "signer_id": signer_id,
                "label_confidence": label_confidence,
                "notes": "; ".join(notes),
                "canonical_priority": 1 if alphabet_type == "double" else 2,
            }

    # ------------------------------------------------------------------
    # Case 2: ISLAN/Numbers/.../<1..10>/file
    # ------------------------------------------------------------------
    if top_cat in {"numbers", "number", "digits"}:
        if parent_name.isdigit():
            num_val = int(parent_name)
            if 1 <= num_val <= 10:
                sign_label = str(num_val)
                class_label = str(num_val)
                m_num = _ISLAN_NUMBER_FILE_RE.match(stem)
                signer_id = "unknown"
                if m_num and m_num.group(1) == sign_label:
                    signer_id = f"signer_{int(m_num.group(2))}"
                else:
                    notes.append(f"Filename '{file_path.name}' did not match expected <Number><1-5> signer pattern.")

                return {
                    "dataset_name": "ISLAN",
                    "source_folder": "Numbers",
                    "sign_label": sign_label,
                    "class_label": class_label,
                    "alphabet_type": "NA",
                    "signer_id": signer_id,
                    "label_confidence": "verified",
                    "notes": "; ".join(notes),
                    "canonical_priority": 1,
                }
            # Unexpected number outside 1..10 (e.g., if user adds 0 later)
            return {
                "dataset_name": "ISLAN",
                "source_folder": "Numbers",
                "sign_label": parent_name,
                "class_label": parent_name,
                "alphabet_type": "NA",
                "signer_id": "unknown",
                "label_confidence": "verified_folder_only",
                "notes": f"Number folder '{parent_name}' is outside expected 1-10 range.",
                "canonical_priority": 1,
            }

    # ------------------------------------------------------------------
    # Case 3: ISLAN/Multi-Signers/.../Signer_<N>/...
    # ------------------------------------------------------------------
    if top_cat in {"multi-signers", "multi_signers", "multisigners"}:
        dir_signer = _extract_signer_from_parts(rel_parts) or "unknown"
        subfolder_type = "NA"
        if any("single_handed" in p or "single handed" in p for p in parts_lower):
            subfolder_type = "single"
        elif any("double_handed" in p or "double handed" in p for p in parts_lower):
            subfolder_type = "double"
        elif any(p == "number" or p == "numbers" for p in parts_lower):
            subfolder_type = "number"

        source_folder = f"Multi-Signers/{dir_signer}"
        if parent_lower in {"single_handed_alphabets", "double_handed_alphabets", "number"}:
            source_folder = f"Multi-Signers/{dir_signer}/{parent_name}"

        # 3a. Number files inside Signer_1/Number/
        if subfolder_type == "number":
            m_num = _ISLAN_NUMBER_FILE_RE.match(stem)
            if m_num:
                num_str = m_num.group(1)
                fn_signer = f"signer_{int(m_num.group(2))}"
                dup_suffix = m_num.group(3)
                signer_id = dir_signer if dir_signer != "unknown" else fn_signer
                if dir_signer != "unknown" and dir_signer != fn_signer:
                    notes.append(f"Folder signer ({dir_signer}) differs from filename digit ({fn_signer}).")
                if dup_suffix is not None:
                    notes.append(
                        f"Alternate take filename '{file_path.name}'; SHA-256 will confirm if duplicate or unpaired."
                    )
                return {
                    "dataset_name": "ISLAN",
                    "source_folder": source_folder,
                    "sign_label": num_str,
                    "class_label": num_str,
                    "alphabet_type": "NA",
                    "signer_id": signer_id,
                    "label_confidence": "inferred_from_filename_and_folder",
                    "notes": "; ".join(notes),
                    "canonical_priority": 4,
                }

        # 3b. Dynamic videos (J1..J6.mp4, z1..z6.mp4) and alphabet images inside Multi-Signers
        m_letter = _ISLAN_LETTER_FILE_RE.match(stem)
        if m_letter:
            raw_letter = m_letter.group(1)
            letter = raw_letter.upper()
            fn_signer = f"signer_{int(m_letter.group(2))}"
            dup_suffix = m_letter.group(3)
            signer_id = dir_signer if dir_signer != "unknown" else fn_signer
            if dir_signer != "unknown" and dir_signer != fn_signer:
                notes.append(f"Folder signer ({dir_signer}) differs from filename digit ({fn_signer}).")
            if dup_suffix is not None:
                notes.append(f"Filename includes '({dup_suffix})' suffix.")

            if subfolder_type in {"single", "double"}:
                alpha_type = subfolder_type
                confidence = (
                    "verified_from_signer1_subfolder"
                    if media_type == "video"
                    else "verified_from_subfolder"
                )
            elif raw_letter.isupper():
                alpha_type = "double"
                confidence = (
                    "inferred_from_naming_convention"
                    if media_type == "video"
                    else "inferred_from_filename_case"
                )
                if media_type == "video" and letter == "J":
                    notes.append(
                        "Matches Signer_1/Double_Handed_Alphabets/J1.mp4 convention and empty Alphabets/Double Handed/J/ folder."
                    )
            else:
                alpha_type = "single"
                confidence = (
                    "inferred_from_naming_convention"
                    if media_type == "video"
                    else "inferred_from_filename_case"
                )
                if media_type == "video" and letter == "Z":
                    notes.append(
                        "Matches Signer_1/Single_Handed_Alphabets/z1.mp4 convention (lowercase = single-handed in ISLAN)."
                    )

            return {
                "dataset_name": "ISLAN",
                "source_folder": source_folder,
                "sign_label": letter,
                "class_label": f"{letter}_{alpha_type}",
                "alphabet_type": alpha_type,
                "signer_id": signer_id,
                "label_confidence": confidence,
                "notes": "; ".join(notes),
                "canonical_priority": 3 if media_type == "video" else 4,
            }

        # Fallback for any unrecognized file inside Multi-Signers: NEVER invent a label!
        return {
            "dataset_name": "ISLAN",
            "source_folder": source_folder,
            "sign_label": "unknown",
            "class_label": "unknown",
            "alphabet_type": "NA",
            "signer_id": dir_signer,
            "label_confidence": "uncertain",
            "notes": f"Could not confidently derive sign label from Multi-Signers file '{file_path.name}'.",
            "canonical_priority": 9,
        }

    # ------------------------------------------------------------------
    # Case 4: Custom / legacy layout inside ISLAN (e.g. ISLAN/Images/A/a.png)
    # ------------------------------------------------------------------
    if parent_lower not in STRUCTURAL_FOLDER_NAMES and not _SIGNER_DIR_RE.match(parent_name):
        cleaned = normalize_include_label(parent_name)
        if len(cleaned) == 1 and cleaned.isalpha():
            cleaned = cleaned.upper()
        return {
            "dataset_name": "ISLAN",
            "source_folder": "/".join(rel_parts[1:-1]) or "ISLAN",
            "sign_label": cleaned,
            "class_label": cleaned,
            "alphabet_type": "NA",
            "signer_id": _extract_signer_from_parts(rel_parts) or "unknown",
            "label_confidence": "verified_folder_layout",
            "notes": "Parsed from simplified ISLAN folder layout.",
            "canonical_priority": 1,
        }

    return {
        "dataset_name": "ISLAN",
        "source_folder": "/".join(rel_parts[1:-1]) or "ISLAN",
        "sign_label": "unknown",
        "class_label": "unknown",
        "alphabet_type": "NA",
        "signer_id": _extract_signer_from_parts(rel_parts) or "unknown",
        "label_confidence": "uncertain",
        "notes": f"File sits inside structural folder '{parent_name}' without a class label.",
        "canonical_priority": 9,
    }


def _parse_include_entry(file_path: Path, rel_parts: Tuple[str, ...]) -> Dict[str, Any]:
    """Parse an INCLUDE file (e.g., `INCLUDE/Greetings/48. Hello/MVI_0029.MOV`)."""
    parent_name = file_path.parent.name
    label = normalize_include_label(parent_name)
    category = rel_parts[1] if len(rel_parts) >= 4 else "INCLUDE"
    signer_id = _extract_signer_from_parts(rel_parts) or "unknown"

    if parent_name.lower() in STRUCTURAL_FOLDER_NAMES:
        return {
            "dataset_name": "INCLUDE",
            "source_folder": category,
            "sign_label": "unknown",
            "class_label": "unknown",
            "alphabet_type": "NA",
            "signer_id": signer_id,
            "label_confidence": "uncertain",
            "notes": f"File sits inside structural folder '{parent_name}' without a word label.",
            "canonical_priority": 9,
        }

    return {
        "dataset_name": "INCLUDE",
        "source_folder": category,
        "sign_label": label,
        "class_label": label,
        "alphabet_type": "NA",
        "signer_id": signer_id,
        "label_confidence": "verified",
        "notes": (
            "INCLUDE camera filename carries no signer ID metadata."
            if signer_id == "unknown"
            else ""
        ),
        "canonical_priority": 1,
    }


def _parse_generic_entry(file_path: Path, rel_parts: Tuple[str, ...]) -> Dict[str, Any]:
    """Parse a custom dataset folder under `data/raw/` (preserves test compatibility)."""
    top = rel_parts[0]
    dataset_name = top if len(rel_parts) >= 2 and top.lower() not in STRUCTURAL_FOLDER_NAMES else "custom"
    parent_name = file_path.parent.name
    signer_id = _extract_signer_from_parts(rel_parts) or "unknown"

    if parent_name.lower() in STRUCTURAL_FOLDER_NAMES or _SIGNER_DIR_RE.match(parent_name):
        return {
            "dataset_name": dataset_name,
            "source_folder": "/".join(rel_parts[:-1]),
            "sign_label": "unknown",
            "class_label": "unknown",
            "alphabet_type": "NA",
            "signer_id": signer_id,
            "label_confidence": "uncertain",
            "notes": f"File sits inside structural folder '{parent_name}' without a class label.",
            "canonical_priority": 9,
        }

    label = normalize_include_label(parent_name)
    if len(label) == 1 and label.isalpha():
        label = label.upper()

    return {
        "dataset_name": dataset_name,
        "source_folder": "/".join(rel_parts[:-1]),
        "sign_label": label,
        "class_label": label,
        "alphabet_type": "NA",
        "signer_id": signer_id,
        "label_confidence": "verified_folder_layout",
        "notes": "",
        "canonical_priority": 1,
    }


def build_manifest_records(
    raw_dir: Path = RAW_DATA_DIR,
    base_dir: Optional[Path] = BASE_DIR,
    compute_hashes: bool = True,
    metadata_map: Optional[Dict[str, Dict[str, str]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Scan `raw_dir` read-only and build deduplicated manifest records + summary.

    - Never deletes, moves, renames, or modifies any file in `raw_dir`.
    - Skips hidden dot-files (`._*`) and non-media files (`.ini`, `.txt`, etc.).
    """
    if not raw_dir.exists():
        return [], {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "raw_dir": str(raw_dir),
            "total_media_files": 0,
            "canonical_or_unique_files": 0,
            "duplicate_files": 0,
            "uncertain_files": 0,
            "skipped_hidden_or_metadata_files": 0,
            "missing_expected_classes": [],
            "datasets": {},
        }

    skipped_meta = 0
    records: List[Dict[str, Any]] = []

    for file_path in sorted(raw_dir.rglob("*")):
        if not file_path.is_file():
            continue

        rel_to_raw = file_path.relative_to(raw_dir)
        rel_parts = rel_to_raw.parts

        if is_hidden_or_metadata_file(rel_parts):
            skipped_meta += 1
            continue

        ext = file_path.suffix.lower()
        if ext not in SUPPORTED_MEDIA_EXTENSIONS:
            skipped_meta += 1
            continue

        if len(rel_parts) < 2:
            # Media sitting directly in data/raw/ with no dataset/class folder
            skipped_meta += 1
            continue

        media_type = "image" if ext in IMAGE_EXTENSIONS else "video"
        top_lower = rel_parts[0].lower()

        if top_lower == "islan":
            parsed = _parse_islan_entry(file_path, rel_parts, media_type)
        elif top_lower == "include":
            parsed = _parse_include_entry(file_path, rel_parts)
        else:
            parsed = _parse_generic_entry(file_path, rel_parts)

        # Optional metadata.csv overrides (e.g., user-supplied signer_id / label)
        rel_raw_str = str(rel_to_raw).replace("\\", "/")
        if metadata_map:
            meta = metadata_map.get(rel_raw_str) or metadata_map.get(file_path.name) or {}
            if meta.get("signer_id"):
                parsed["signer_id"] = meta["signer_id"].strip()
            if meta.get("label"):
                ov = normalize_include_label(meta["label"])
                parsed["sign_label"] = ov
                parsed["class_label"] = ov
                parsed["label_confidence"] = "verified_from_metadata_csv"

        # Portable relative path relative to project root when possible
        if base_dir is not None:
            try:
                portable_rel = str(file_path.resolve().relative_to(base_dir.resolve())).replace("\\", "/")
            except ValueError:
                portable_rel = rel_raw_str
        else:
            portable_rel = rel_raw_str

        sha256_hash = compute_sha256(file_path) if compute_hashes else ""

        records.append(
            {
                "abs_path": file_path,
                "rel_to_raw": rel_raw_str,
                "relative_path": portable_rel,
                "dataset_name": parsed["dataset_name"],
                "source_folder": parsed["source_folder"],
                "sign_label": parsed["sign_label"],
                "class_label": parsed["class_label"],
                "media_type": media_type,
                "alphabet_type": parsed["alphabet_type"],
                "signer_id": parsed["signer_id"],
                "sha256_hash": sha256_hash,
                "duplicate_group_id": "",
                "duplicate_status": "unique",
                "split_group_id": "",
                "label_confidence": parsed["label_confidence"],
                "notes": parsed["notes"],
                "_canonical_priority": parsed["canonical_priority"],
            }
        )

    # ------------------------------------------------------------------
    # Exact SHA-256 duplicate grouping & canonical selection
    # ------------------------------------------------------------------
    dup_groups_by_hash: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    if compute_hashes:
        for rec in records:
            dup_groups_by_hash[rec["sha256_hash"]].append(rec)

    dup_group_idx = 0
    for file_hash, group in sorted(dup_groups_by_hash.items()):
        if len(group) == 1:
            rec = group[0]
            rec["duplicate_group_id"] = ""
            rec["duplicate_status"] = "unique"
            # Flag unpaired Multi-Signers image alternates as uncertain (not auto-trusted)
            if (
                rec["dataset_name"] == "ISLAN"
                and rec["source_folder"].startswith("Multi-Signers/")
                and rec["media_type"] == "image"
            ):
                rec["label_confidence"] = "uncertain_unpaired_multisigner_image"
                extra = (
                    "Unpaired Multi-Signers image with unique SHA-256 (not identical to any copy in "
                    "Alphabets/ or Numbers/); review manually before using in training."
                )
                rec["notes"] = f"{rec['notes']}; {extra}".strip("; ")
        else:
            dup_group_idx += 1
            gid = f"dup_{dup_group_idx:04d}"
            # Deterministic canonical copy selection (prefer Alphabets/Numbers over Multi-Signers)
            group_sorted = sorted(
                group,
                key=lambda r: (r["_canonical_priority"], r["relative_path"]),
            )
            canonical_rec = group_sorted[0]
            for pos, rec in enumerate(group_sorted):
                rec["duplicate_group_id"] = gid
                if pos == 0:
                    rec["duplicate_status"] = "canonical"
                else:
                    rec["duplicate_status"] = "duplicate"
                    note_dup = f"Exact SHA-256 duplicate of {canonical_rec['relative_path']}."
                    rec["notes"] = f"{rec['notes']}; {note_dup}".strip("; ")

    # ------------------------------------------------------------------
    # Leak-free split_group_id assignment
    # Guarantees:
    # 1. Exact duplicate copies ALWAYS share the same split_group_id.
    # 2. Known signers group all recordings of that signer together within dataset.
    # 3. Unknown signers group by duplicate group or recording path (never faked).
    # ------------------------------------------------------------------
    hash_to_split_group: Dict[str, str] = {}
    for file_hash, group in dup_groups_by_hash.items():
        known_signers = sorted({r["signer_id"] for r in group if r["signer_id"] != "unknown"})
        datasets = sorted({r["dataset_name"] for r in group})
        if known_signers:
            ds_tag = "+".join(datasets)
            sg = f"signer:{ds_tag}:{known_signers[0]}"
            if len(known_signers) > 1:
                sg = f"dup:{group[0]['duplicate_group_id']}"
        elif group[0]["duplicate_group_id"]:
            sg = f"dup:{group[0]['duplicate_group_id']}"
        else:
            sg = f"rec:{group[0]['rel_to_raw']}"
        hash_to_split_group[file_hash] = sg

    for rec in records:
        if compute_hashes and rec["sha256_hash"] in hash_to_split_group:
            rec["split_group_id"] = hash_to_split_group[rec["sha256_hash"]]
        elif rec["signer_id"] != "unknown":
            rec["split_group_id"] = f"signer:{rec['dataset_name']}:{rec['signer_id']}"
        else:
            rec["split_group_id"] = f"rec:{rec['rel_to_raw']}"

    # ------------------------------------------------------------------
    # Honest summary & missing-class audit (no invented classes!)
    # ------------------------------------------------------------------
    summary = _build_manifest_summary(raw_dir, records, skipped_meta)
    return records, summary


def _build_manifest_summary(
    raw_dir: Path, records: List[Dict[str, Any]], skipped_meta: int
) -> Dict[str, Any]:
    total_media = len(records)
    dup_records = [r for r in records if r["duplicate_status"] == "duplicate"]
    non_dup = [r for r in records if r["duplicate_status"] != "duplicate"]
    uncertain = [
        r for r in non_dup if "uncertain" in r["label_confidence"].lower() or r["class_label"] == "unknown"
    ]
    clean_primary = [
        r
        for r in non_dup
        if "uncertain" not in r["label_confidence"].lower() and r["class_label"] != "unknown"
    ]

    datasets_info: Dict[str, Any] = {}
    for ds_name in sorted({r["dataset_name"] for r in records}):
        ds_all = [r for r in records if r["dataset_name"] == ds_name]
        ds_non_dup = [r for r in non_dup if r["dataset_name"] == ds_name]
        ds_clean = [r for r in clean_primary if r["dataset_name"] == ds_name]

        static_counts = Counter(r["class_label"] for r in ds_clean if r["media_type"] == "image")
        dynamic_counts = Counter(r["class_label"] for r in ds_clean if r["media_type"] == "video")
        signer_counts = Counter(r["signer_id"] for r in ds_clean)

        datasets_info[ds_name] = {
            "total_media_files": len(ds_all),
            "canonical_or_unique_files": len(ds_non_dup),
            "clean_primary_samples": len(ds_clean),
            "duplicate_files": sum(1 for r in ds_all if r["duplicate_status"] == "duplicate"),
            "uncertain_non_dup_files": sum(
                1
                for r in ds_non_dup
                if "uncertain" in r["label_confidence"].lower() or r["class_label"] == "unknown"
            ),
            "static_images_clean": sum(static_counts.values()),
            "dynamic_videos_clean": sum(dynamic_counts.values()),
            "static_classes": dict(sorted(static_counts.items())),
            "dynamic_classes": dict(sorted(dynamic_counts.items())),
            "signer_counts": dict(sorted(signer_counts.items())),
            "unknown_signer_samples": signer_counts.get("unknown", 0),
        }

    # Check honestly for missing expected ISLAN classes without inventing them
    missing_expected: List[str] = []
    if "ISLAN" in datasets_info:
        islan_static = set(datasets_info["ISLAN"]["static_classes"].keys())
        islan_dynamic = set(datasets_info["ISLAN"]["dynamic_classes"].keys())
        all_islan = islan_static | islan_dynamic
        if "0" not in islan_static:
            missing_expected.append("ISLAN number '0' is not present (dataset contains numbers 1-10 only).")
        for code in range(ord("A"), ord("Z") + 1):
            ch = chr(code)
            if f"{ch}_single" not in islan_static:
                if f"{ch}_single" in islan_dynamic:
                    missing_expected.append(
                        f"ISLAN '{ch}_single' has no static images (present as dynamic video instead)."
                    )
                else:
                    missing_expected.append(f"ISLAN '{ch}_single' is missing.")
            if f"{ch}_double" not in islan_static:
                if f"{ch}_double" in islan_dynamic:
                    missing_expected.append(
                        f"ISLAN '{ch}_double' has no static images (present as dynamic video instead)."
                    )
                else:
                    missing_expected.append(f"ISLAN '{ch}_double' is missing.")
        # Check empty folders inside ISLAN (read-only)
        islan_dir = raw_dir / "ISLAN"
        if islan_dir.exists():
            dh_j = islan_dir / "Alphabets" / "Alphabets" / "Double Handed" / "J"
            if dh_j.exists() and not any(dh_j.iterdir()):
                missing_expected.append(
                    "ISLAN 'Alphabets/Alphabets/Double Handed/J' folder is empty (J exists as 6 videos in Multi-Signers/)."
                )
        # Note unpaired Multi-Signers images
        if datasets_info["ISLAN"]["uncertain_non_dup_files"] > 0:
            missing_expected.append(
                f"ISLAN has {datasets_info['ISLAN']['uncertain_non_dup_files']} unpaired Multi-Signers image(s) "
                "flagged as uncertain (excluded from clean primary counts)."
            )

    dup_group_ids = {r["duplicate_group_id"] for r in records if r["duplicate_group_id"]}

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "raw_dir": str(raw_dir),
        "scope_note": "Isolated sign recognition only (no continuous sentence translation).",
        "total_media_files": total_media,
        "canonical_or_unique_files": len(non_dup),
        "clean_primary_samples": len(clean_primary),
        "duplicate_groups": len(dup_group_ids),
        "duplicate_files": len(dup_records),
        "uncertain_non_dup_files": len(uncertain),
        "skipped_hidden_or_metadata_files": skipped_meta,
        "missing_expected_classes": missing_expected,
        "uncertain_examples": [
            {
                "relative_path": r["relative_path"],
                "class_label": r["class_label"],
                "signer_id": r["signer_id"],
                "label_confidence": r["label_confidence"],
                "notes": r["notes"],
            }
            for r in uncertain
        ],
        "datasets": datasets_info,
    }


def write_dataset_manifest(
    raw_dir: Path = RAW_DATA_DIR,
    manifest_path: Path = DATASET_MANIFEST_FILE,
    summary_path: Path = MANIFEST_SUMMARY_FILE,
    base_dir: Optional[Path] = BASE_DIR,
) -> Tuple[Path, Path, Dict[str, Any]]:
    """Generate and write `data/interim/dataset_manifest.csv` and summary JSON (read-only on raw data)."""
    INTERIM_DATA_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    # Safety guard: refuse to write inside data/raw/
    raw_resolved = raw_dir.resolve()
    for target in (manifest_path.resolve(), summary_path.resolve()):
        try:
            target.relative_to(raw_resolved)
        except ValueError:
            continue
        raise ValueError(f"Safety refusal: manifest output '{target}' must NOT be inside data/raw/!")

    records, summary = build_manifest_records(raw_dir=raw_dir, base_dir=base_dir, compute_hashes=True)

    with manifest_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        for rec in records:
            writer.writerow(rec)

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return manifest_path, summary_path, summary


def load_dataset_manifest(manifest_path: Path = DATASET_MANIFEST_FILE) -> List[Dict[str, str]]:
    """Load an existing CSV manifest into a list of row dicts."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Dataset manifest not found at {manifest_path}")
    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))
