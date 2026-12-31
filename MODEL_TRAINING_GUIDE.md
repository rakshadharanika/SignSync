# Model Training Guide — SVM, MLP, and 1D-CNN

This guide explains how to train and compare **SVM**, **MLP**, and **1D-CNN** using **ISLAN** (alphabets & numbers) and **AI4Bharat INCLUDE** (common words) on Windows 11 (8 GB RAM, CPU-only).

---

## 1. Three Training Modes

| Mode (`--mode`) | Data Included | Best Use Case |
| --- | --- | --- |
| **`combined`** (default) | All images + all videos together (ISLAN + INCLUDE) | Single unified model covering A–Z, 0–9, and common words. Real video sequences are **preserved** for all videos; image-only signs use replicated fixed windows for 1D-CNN. |
| **`static_only`** | Image samples only (`is_real_sequence == False`) | Fair benchmark for static handshapes (`SVM` vs `MLP` vs `1D-CNN`). |
| **`dynamic_only`** | **Real video samples only** (`is_real_sequence == True`) | Pure temporal benchmark for dynamic signs (ISLAN `J`/`Z` + INCLUDE words). |

You can also filter to one dataset with `--sources ISLAN` or `--sources INCLUDE`.

---

## 2. Exact Windows 11 Commands (For When You Are Ready)

```powershell
# Train all 3 models on combined ISLAN + INCLUDE
python -B -m backend.scripts.train_models --mode combined

# Train only lightweight scikit-learn models (if TensorFlow is not installed yet)
python -B -m backend.scripts.train_models --mode combined --models svm mlp

# Benchmark 1D-CNN strictly on REAL dynamic video sequences
python -B -m backend.scripts.train_models --mode dynamic_only --models cnn1d --epochs 30

# Train only on ISLAN (alphabets & numbers)
python -B -m backend.scripts.train_models --sources ISLAN
```

You can also select **Combined**, **Static Images Only**, or **Real Videos Only** directly from the **Model Management** page in the web app.

---

## 3. Leak-Free Evaluation & Real Metrics Only

- All three models use the **exact same train/test split indices**.
- When `metadata.csv` provides `signer_id` or `session_id` (≥3 groups), **`GroupShuffleSplit`** holds out entire signers/sessions.
- Frames from the same video are **never** split across train and test.
- `evaluation_results/metrics.json` records genuine Accuracy, Precision, Recall, F1 (weighted & macro), Confusion Matrix, Training Time (s), Prediction Time (ms), Model Size (KB), `dataset_mode`, `sequence_data_source`, `real_video_sequences`, and `static_image_samples`.
