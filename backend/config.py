"""Central configuration and path constants for SignSpeak backend."""

from pathlib import Path

# Project root directory (parent of backend/)
BASE_DIR = Path(__file__).resolve().parent.parent

# Data directories
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Interim manifest paths (always outside data/raw/)
DATASET_MANIFEST_FILE = INTERIM_DATA_DIR / "dataset_manifest.csv"
MANIFEST_SUMMARY_FILE = INTERIM_DATA_DIR / "manifest_summary.json"

# Separate processed pipeline directories (kept separate for static vs dynamic)
PROCESSED_ISLAN_STATIC_DIR = PROCESSED_DATA_DIR / "islan_static"
PROCESSED_ISLAN_DYNAMIC_DIR = PROCESSED_DATA_DIR / "islan_dynamic"
PROCESSED_INCLUDE_DYNAMIC_DIR = PROCESSED_DATA_DIR / "include_greetings"

# Legacy processed file names (kept for API/backward compatibility)
PROCESSED_STATIC_FILE = PROCESSED_DATA_DIR / "isl_static_landmarks.npz"
PROCESSED_SEQUENCE_FILE = PROCESSED_DATA_DIR / "isl_sequence_landmarks.npz"
PROCESSED_METADATA_FILE = PROCESSED_DATA_DIR / "metadata.json"

# Model and evaluation artifact directories
MODELS_DIR = BASE_DIR / "models"
EVALUATION_DIR = BASE_DIR / "evaluation_results"
METRICS_FILE = EVALUATION_DIR / "metrics.json"
ACTIVE_MODEL_FILE = MODELS_DIR / "active_model.json"

# Memory-safe media resizing defaults (8 GB RAM CPU-only)
MAX_IMAGE_DIM = 960
MAX_VIDEO_DIM = 960

# Landmark geometry constants (shared with frontend src/lib/landmarks.ts)
NUM_HANDS = 2
NUM_LANDMARKS = 21
NUM_COORDS = 3  # x, y, z
FEATURES_PER_HAND = NUM_LANDMARKS * NUM_COORDS  # 63
FEATURES_PER_FRAME = NUM_HANDS * FEATURES_PER_HAND  # 126
SEQUENCE_LENGTH = 20  # Fixed number of frames for dynamic sign sequences / 1D-CNN

# Supported raw media extensions
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

# Model identifiers
MODEL_IDS = ("svm", "mlp", "cnn1d")
BASELINE_ID = "rule_based"

# Default random seed for reproducibility
RANDOM_SEED = 42


def ensure_directories() -> None:
    """Create required project data/model/evaluation directories if missing."""
    for directory in (
        DATA_DIR,
        RAW_DATA_DIR,
        INTERIM_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        EVALUATION_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
