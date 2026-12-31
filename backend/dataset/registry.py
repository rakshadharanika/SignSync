"""Verified public Indian Sign Language (ISL) dataset registry.

Every entry below references a real, publicly documented ISL dataset verified
via web lookup with its actual DOI/repository identifier and license.
Do NOT invent datasets, download URLs, or unsupported labels.
"""

from __future__ import annotations

from typing import Any, Dict, List

VERIFIED_ISL_DATASETS: List[Dict[str, Any]] = [
    {
        "id": "islan_mendeley",
        "name": "ISLAN — Indian Sign Language Alphabets & Numbers (Recommended Primary)",
        "language": "Indian Sign Language (ISL)",
        "source": "Mendeley Data",
        "identifier": "DOI: 10.17632/rc349j45m5.1",
        "url": "https://data.mendeley.com/datasets/rc349j45m5/1",
        "license": "CC BY 4.0 (verify exact license text on download page)",
        "authors": "R. Elakkiya and E. Rajalakshmi",
        "data_type": "mixed (images + videos)",
        "static_or_dynamic": "both",
        "classes_scope": "English alphabets (A–Z) and numerical digits (0–9). Static signs are JPEG images; dynamic action letters (such as J and Z) are video files.",
        "reported_samples": "700 sign images (JPEG, 350 unique) and 24 sign videos (12 unique) captured from 6 volunteer signers; includes both single-handed and two-handed representations.",
        "recommended_for": ["svm", "mlp", "cnn1d", "alphabets_and_numbers"],
        "requires_manual_download": True,
        "placement_folder": "data/raw/ISLAN/",
        "limitations": [
            "Small sample count per class (6 volunteer signers, 700 total images and 24 total videos), so real-world generalization to unseen signers/backgrounds will be limited.",
            "Mixes static images with dynamic videos (J and Z), so preprocessing must preserve real video sequences for dynamic signs.",
            "Always verify exact folder names inside the extracted ZIP (for example Images/ and Videos/ subfolders are handled automatically by the scanner).",
            "Does not contain conversational word signs — pair with AI4Bharat INCLUDE for common words.",
        ],
        "asl_overlap_note": "Authentic Indian Sign Language (ISL) alphanumeric dataset with both one-handed and two-handed signs.",
    },
    {
        "id": "ai4bharat_include",
        "name": "INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition (Recommended for Words)",
        "language": "Indian Sign Language (ISL)",
        "source": "Zenodo (AI4Bharat, IIT Madras)",
        "identifier": "Zenodo Record: 4010759 | Paper DOI: 10.1145/3394171.3413528",
        "url": "https://zenodo.org/records/4010759",
        "license": "CC BY-SA 4.0",
        "authors": "Advaith Sridhar, Rohith Gandhi Ganesan, Pratyush Kumar, Mitesh Khapra (AI4Bharat, IIT Madras)",
        "data_type": "videos",
        "static_or_dynamic": "dynamic",
        "classes_scope": "Word-level dynamic ISL vocabulary organized across 15 category folders (e.g., Greetings, Pronouns, Adjectives, Days and Time, Numbers, People, Places, etc.).",
        "reported_samples": "Large multi-signer video dataset (4,200+ videos across 263 word signs in full release; downloading only 1–2 categories such as Greetings and Pronouns is strongly recommended for 8 GB RAM).",
        "recommended_for": ["cnn1d", "dynamic_word_recognition"],
        "requires_manual_download": True,
        "placement_folder": "data/raw/INCLUDE/",
        "limitations": [
            "Full dataset is multi-GB and split across multiple zip parts per category. Download ALL parts for any category you select.",
            "Video landmark extraction on CPU takes several minutes depending on how many videos you include.",
            "Folder hierarchy has two nesting levels (<Category>/<Word>/<video.mp4>); handled automatically by the updated scanner.",
            "If you also download INCLUDE's Numbers category, check for label overlap with ISLAN digits 0–9.",
        ],
        "asl_overlap_note": "Authentic Indian Sign Language recorded with deaf students at St. Louis Institute for the Deaf and the Blind, Chennai.",
    },
    {
        "id": "mendeley_multimodal_isl",
        "name": "Multimodal Indian Sign Language Dataset (Alternative for A–Z & 0–9)",
        "language": "Indian Sign Language (ISL)",
        "source": "Mendeley Data",
        "identifier": "DOI: 10.17632/2tj6c7pzfk.3",
        "url": "https://data.mendeley.com/datasets/2tj6c7pzfk/3",
        "license": "CC BY 4.0",
        "authors": "Sarthak Hambir, Atharva Khandagale, Joel Santosh, Varad Gaikwad, Rutuja Rajendra Patil, Ved Mishra, Gagandeep Kaur, Grishma Y. Bobhate, David Bassir, Ghanshyam Tejani",
        "data_type": "images",
        "static_or_dynamic": "static",
        "classes_scope": "79 classes total: 26 English alphabets (A–Z), 10 numerical digits (0–9), and 43 Marathi characters (अ–ज्ञ).",
        "reported_samples": "20 images per class per modality (1,580 images per modality; 4,740 images across 3 modalities: RGB, MediaPipe skeletal overlay, OpenCV skin mask). Derived from 1,425 unique captures with duplication to equalize counts.",
        "recommended_for": ["svm", "mlp", "static_1d_cnn_comparison"],
        "requires_manual_download": True,
        "placement_folder": "data/raw/mendeley_isl_rgb/",
        "limitations": [
            "Only 20 images per class (some duplicated from 1,425 unique captures).",
            "Static images only — does not support true dynamic motion signs.",
            "Use ONLY the original RGB images folder for MediaPipe landmark extraction (do not mix in skin masks or skeletal overlays).",
            "Exclude the 43 Marathi character folders if training solely for English A–Z and 0–9.",
        ],
        "asl_overlap_note": "Pure ISL collection; keep separate from ASL reference images in public/signs/alphabets/.",
    },
    {
        "id": "kaggle_isl_prathumarikeri",
        "name": "Indian Sign Language (ISL) — Prathum Arikeri (Alternative for A–Z & 1–9)",
        "language": "Indian Sign Language (ISL)",
        "source": "Kaggle",
        "identifier": "prathumarikeri/indian-sign-language-isl",
        "url": "https://www.kaggle.com/datasets/prathumarikeri/indian-sign-language-isl",
        "license": "CC BY-SA 4.0",
        "authors": "Prathum Arikeri (Kaggle compilation)",
        "data_type": "images",
        "static_or_dynamic": "static",
        "classes_scope": "35 classes: English alphabets A–Z and digits 1–9 (digit '0' intentionally excluded).",
        "reported_samples": "Character-level static image folders compiled from multiple sources (verify exact local counts after download using the Dataset Manager).",
        "recommended_for": ["svm", "mlp", "static_1d_cnn_comparison"],
        "requires_manual_download": True,
        "placement_folder": "data/raw/kaggle_isl/",
        "limitations": [
            "Digit '0' is explicitly excluded by the author because ISL '0' matches ASL '0'.",
            "No standardized signer-ID metadata; requires free Kaggle account or API key.",
            "Static images only — cannot train dynamic motion gestures.",
        ],
        "asl_overlap_note": "Author explicitly notes digit '0' is identical to ASL '0' and references a separate ASL dataset; this project does NOT silently mix ASL images into ISL classes.",
    },
]

EXISTING_STATIC_ASSET_DISCLOSURE: Dict[str, Any] = {
    "path": "public/signs/alphabets/A.png ... Z.png",
    "detected_language": "American Sign Language (ASL) — one-handed alphabet images",
    "used_for_training": False,
    "warning": (
        "The 26 PNG files shipped with the original template are one-handed ASL "
        "reference illustrations, NOT Indian Sign Language (ISL) two-handed signs. "
        "They are preserved only for reference clarity and are strictly excluded from "
        "ISL model training."
    ),
}


def get_dataset_registry() -> Dict[str, Any]:
    """Return the verified ISL dataset registry and existing asset disclaimer."""
    return {
        "datasets": VERIFIED_ISL_DATASETS,
        "existing_frontend_assets": EXISTING_STATIC_ASSET_DISCLOSURE,
        "download_note": (
            "Datasets are NOT automatically downloaded inside this repository to avoid "
            "redistributing licensed media and exceeding 8 GB RAM / disk limits. "
            "Place ISLAN under data/raw/ISLAN/ and INCLUDE under data/raw/INCLUDE/ "
            "(see DATASET_GUIDE.md)."
        ),
    }
