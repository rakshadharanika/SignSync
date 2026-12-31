"""CLI script to train and evaluate SVM, MLP, and 1D-CNN on processed ISL data.

Usage (from project root on Windows 11):
    python -B -m backend.scripts.train_models
    python -B -m backend.scripts.train_models --mode combined
    python -B -m backend.scripts.train_models --mode dynamic_only --models cnn1d
    python -B -m backend.scripts.train_models --mode static_only --models svm mlp
    python -B -m backend.scripts.train_models --sources ISLAN
"""

from __future__ import annotations

import argparse
import json

from backend.config import MODEL_IDS
from backend.ml.trainer import VALID_DATASET_MODES, train_and_evaluate_models


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SignSpeak ML models.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(MODEL_IDS),
        choices=list(MODEL_IDS),
        help="Models to train (default: svm mlp cnn1d).",
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=list(VALID_DATASET_MODES),
        help="Required dataset mode: static_only (ISLAN images) or dynamic_only (INCLUDE/J-Z videos). Avoid mixing unless comparing explicitly.",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        default=None,
        help="Optional source filter (e.g., ISLAN or INCLUDE).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=35,
        help="Epochs for 1D-CNN training (default: 35).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Held-out test split fraction (default: 0.2).",
    )
    args = parser.parse_args()

    print(f"=== Training SignSpeak Models: {', '.join(args.models)} (mode={args.mode}) ===")

    def on_progress(pct: float, msg: str) -> None:
        print(f"[{pct:5.1f}%] {msg}")

    report = train_and_evaluate_models(
        selected_models=args.models,
        dataset_mode=args.mode,
        sources_filter=args.sources,
        cnn_epochs=args.epochs,
        test_size=args.test_size,
        progress_callback=on_progress,
    )

    print("\n=== Evaluation Summary (Actual Test Results) ===")
    print(f"Dataset Mode:    {report['dataset_mode']}")
    print(f"Sequence Source: {report['sequence_data_source']}")
    print(f"Split Strategy:  {report['split_strategy']} (signer_independent={report.get('is_signer_independent')})")
    print(f"Split Note:      {report.get('split_note')}")
    print(f"Best Model:      {report['best_model']}")
    print(f"Reason:          {report['best_model_reason']}")
    print(json.dumps(report["models"], indent=2))


if __name__ == "__main__":
    main()
