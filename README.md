# Facial Age Estimation Pipeline (ConvNeXt-Small + EfficientNet-V2-S)

Reproducible PyTorch pipeline for continuous facial age estimation (`[1.0, 110.0]` years) combining **ConvNeXt-Small** and **EfficientNet-V2-S** backbones with multi-seed 5-fold stratified cross-validation, out-of-fold ensemble blending, linear calibration checking, and 4x test-time augmentation (TTA).

## Benchmark Results
- **Public Submission Baseline:** `4.88` RMSE
- **5-Fold Out-of-Fold (OOF) Validation:** `5.1008` RMSE

## Methodology Overview
1. **Data Discovery & Integrity Audit:** Automatically locates `training.csv`, `sample-solution.csv`, and image assets, deduplicates entries, verifies image readability via Pillow (`verify()` + EXIF orientation normalization), and filters corrupted files.
2. **Stratified 5-Fold Cross-Validation:** Splits clean training records into 5 quantile-stratified age bins (`pd.qcut(..., q=10)`) across multiple random seeds (`42, 102`).
3. **Architecture & Hybrid Loss:** Trains `convnext_small.fb_in22k_ft_in1k` and `tf_efficientnetv2_s.in21k_ft_in1k` (`timm` with `torchvision` fallback) using AdamW, linear warmup + cosine annealing, mixed precision (`AMP`), gradient clipping (`max_norm=1.5`), and a hybrid objective combining scaled BCEWithLogits (`0.50`), MSE (`0.015`), and Smooth L1 / Huber (`0.10`, beta = `2.0`).
4. **Ensemble Weighting & Calibration:** Searches optimal convex blend weights across OOF predictions (`w_cnx` and `1 - w_cnx`) and applies out-of-fold linear calibration (`np.polyfit`) whenever calibration improves CV RMSE.
5. **4x TTA Inference & Fallback:** Averages predictions across 4 test-time views (original, horizontal flip, `+5%` brightness, and brightened horizontal flip) across all saved fold/seed checkpoints, falling back to the training median age for any unmatched IDs.

## Repository Files
- `train_pipeline.py` — End-to-end training, 5-fold OOF evaluation, blend/calibration search, and 4x TTA submission generation (`submission.csv` and `oof_optimal_v3.csv`).
- `verify_submission.py` — Standalone verification script checking row count (`96`), exact column schema (`Image, Age`), absence of `NaN`/infinite values, and valid age bounds (`[1.0, 110.0]`).
- `requirements.txt` — Core Python dependencies (`numpy`, `pandas`, `pillow`, `scikit-learn`, `torch`, `torchvision`, `timm`).

## Setup & Usage
1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   

2. Run training and 4x TTA inference:
   ```bash
   python train_pipeline.py
   
(Searches /kaggle/input/datasets/mdgolammahbub/age-prediction-dataset, /kaggle/input, or the current working directory . for training.csv, sample-solution.csv, and image folders.)

3. Validate the generated submission CSV:
   ```bash
   python verify_submission.py submission.csv

Dataset & Checkpoints Policy
To keep the repository lightweight and reproducible, raw image datasets and trained model weights (checkpoints_optimal_v3/*.pt) are excluded from version control. Running train_pipeline.py generates checkpoints and out-of-fold logs locally in the working directory.







   
