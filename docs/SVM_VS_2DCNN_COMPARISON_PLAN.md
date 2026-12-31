# SignSpeak — SVM (HOG) vs 2D-CNN Comparison Plan

**Project:** Real-Time Sign Language to Voice Translation System (`SignSpeak`)  
**Scope:** Static Indian Sign Language (ISLAN) image recognition only (isolated signs — **not** continuous sentence translation).  
**Status:** Preparation complete — **neither model has been trained or evaluated yet**.

---

## 1. Why Are We Comparing SVM and 2D-CNN?
We want to find out — honestly and scientifically — which of two classic image-recognition approaches works better on the exact same ISLAN static alphabet and number images on an 8 GB RAM CPU-only laptop:

- **SVM (Support Vector Machine) with HOG features:** A fast, traditional machine-learning model that works well on small datasets.
- **2D-CNN (Two-Dimensional Convolutional Neural Network):** A deep-learning image model that learns visual patterns directly from raw RGB pixels.

*(No MLP is included in this comparison, and the existing INCLUDE video `1D-CNN` is kept completely separate.)*

---

## 2. How Each Model Works (in Simple English)

### Model 1 — SVM with HOG Features (`backend/experiments/svm_hog.py`)
- **What HOG means:** *Histogram of Oriented Gradients*. It looks at each image as a grid of small squares and measures the direction of edges (finger outlines, wrist lines, palm angles).
- **Our setup:** Images are resized in memory to `64 × 64` grayscale, turning each photo into a fixed `1,764`-number feature vector.
- **Scaling:** `StandardScaler` puts all numbers on a similar scale — **fitted ONLY on training data**.
- **Classifier:** `SVC` inside a scikit-learn `Pipeline`, with optional inner `GroupKFold` hyperparameter tuning strictly inside the training fold.

### Model 2 — Lightweight 2D-CNN (`backend/experiments/cnn2d_model.py`)
- **Why raw images:** A 2D-CNN slides small learnable filters directly over color pixels (`96 × 96 × 3` RGB normalized to `[0, 1]`) so it can learn edges, shapes, and textures automatically.
- **Our setup:** Three compact `Conv2D` blocks (`16 → 32 → 64` filters) with `ReLU`, `BatchNormalization`, `MaxPooling2D`, `GlobalAveragePooling2D`, `Dropout`, and a final `softmax` layer matching the exact verified class count (`60` classes).
- **Regularization & Augmentation:** Gentle rotation, zoom, translation, and contrast changes are applied **ONLY during training** (never on validation or test images). Horizontal flipping is turned **off** because mirroring left/right hands can change sign meaning.
- **CPU safety:** Default `batch_size = 16`, `EarlyStopping`, and best-model checkpointing.

---

## 3. Keeping the Comparison Fair
Both models receive the **exact same**:
- ISLAN static image samples (`350` unique clean images from `data/interim/dataset_manifest.csv`)
- Class labels (`60` classes: `A_single`–`Y_single`, `A_double`–`I_double`, `K_double`–`Z_double`, and numbers `1`–`10` — **no invented `0`**, **no videos**, **no uncertain files**)
- `class_to_idx` mapping (sorted alphabetically, identical for both models)
- Evaluation folds (**Leave-One-Signer-Out**, saved reproducibly in `folds.json` when run)
- Evaluation metrics and timing rules

> **Important methodological note:** SVM receives hand-crafted **HOG features** while 2D-CNN receives **raw RGB pixels**. This is intentional — each model uses its natural image representation while being scored on the exact same held-out test photos and folds.

---

## 4. How Data Leakage Is Prevented
1. **Exact duplicates excluded:** All `350` exact SHA-256 duplicate copies (from `Multi-Signers/` and the cross-folder `Z1.jpg`) are excluded before splitting.
2. **Leave-One-Signer-Out (LOSO) folds:** Each fold holds out **1 complete signer** (e.g., `signer_1`) for testing and trains on the other 5 signers. No signer ever appears in both train and test.
3. **Hard assertions:** Code checks zero index overlap, zero signer overlap, and zero SHA-256 hash overlap on every single fold.
4. **Inner validation only:** Early stopping (2D-CNN) and hyperparameter tuning (SVM) use an inner signer split strictly inside the training fold — **never** the test signer.
5. **No fake signer-independence:** If any sample has `signer_id = "unknown"`, the LOSO builder raises an error instead of silently falling back to a random split.

---

## 5. Evaluation Metrics Explained Simply
All metrics are calculated on **held-out test data only** (never training accuracy):

- **Accuracy:** Percentage of all test images predicted correctly.
- **Precision:** When a model predicts sign X, how often is it really sign X?
- **Recall:** Out of all real sign X images, how many did the model find?
- **F1-Score:** Balanced average combining Precision and Recall.
- **Macro Average:** Treats every class equally (crucial because numbers `1`–`10` have fewer signers than alphabets!).
- **Weighted Average:** Weights each class by how many test samples it has.
- **Confusion Matrix:** A grid showing which signs are predicted correctly (diagonal) and which signs get mixed up.
- **Per-Class Performance:** Precision, recall, F1, and sample count (`support`) for every single sign class.
- **Training & Prediction Time:** Measured in seconds on CPU.

---

## 6. How Results Will Be Displayed
The separate React page **Model Performance Comparison** (`/static-comparison`) reads real results from `GET /api/experiments/svm-vs-2dcnn` (`evaluation_results/svm_vs_2dcnn/comparison_results.json`):
- Until real training/evaluation runs, it shows **"Evaluation not available yet"** with zero fake numbers or artificial winner.
- After evaluation completes, it will render side-by-side metrics tables, accuracy/precision/recall/F1 charts, timing comparison, both confusion matrices, per-class F1 comparison, and limitations.

---

## 7. Dataset Limitations & Expected Challenges
1. **Very small sample count:** Only **5 unique images per number (`1`–`10`)** and **6 per alphabet hand-mode** (`350` total across `60` classes). Deep learning models (2D-CNN) usually struggle more than classical models (HOG+SVM) on tiny datasets — this is why comparing both fairly is so valuable.
2. **Unequal signer coverage:** `signer_6` has **no number images (`1`–`10`)**, so the `LOSO_signer_6` fold evaluates only the `50` alphabet classes, and numbers `1`–`10` are tested across `5` signers (`signer_1`–`signer_5`) instead of `6`.
3. **Excluded dynamic letters & missing digit `0`:** `J_double` and `Z_single` are videos (kept outside this static experiment), and digit `0` does not exist in ISLAN.
4. **Excluded uncertain images:** `Signer_1/Number/61(1).jpg` and `Signer_6/d6.jpg` remain excluded until manually verified.
5. **High-resolution originals:** Raw JPEGs are `4608 × 3456` (~16 MP) — resizing in memory to `64×64` (SVM) and `96×96` (2D-CNN) avoids running out of 8 GB RAM without changing any original files.
6. **No winner declared yet:** Neither model has been trained or tested yet. Only actual held-out test metrics will decide which model performs better.
