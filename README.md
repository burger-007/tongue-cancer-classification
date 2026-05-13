# TongueAI — Oral Tongue Image Classification

A deep learning system for classifying tongue lesion images to assist in oral cancer screening. Built with TensorFlow and ResNet50 transfer learning.

## Background

Oral cancer is one of the top 10 cancers in Taiwan. Early detection through screening significantly improves survival rates, but current clinical practice relies heavily on visual inspection by specialists. This project explores using CNNs to automatically classify tongue images as a potential screening aid.

## Dataset

1,078 tongue images across 4 categories:

| Class | Label | Count | Ratio |
|-------|-------|-------|-------|
| Cancer | 0 | 401 | 37.2% |
| Precancer | 1 | 120 | 11.1% |
| Normal | 2 | 307 | 28.5% |
| Benign | 3 | 250 | 23.2% |

Split: 70% train (755) / 30% validation (323), fixed random seed for reproducibility.

**Note:** The dataset is imbalanced — precancer has only 120 samples. We address this with class weighting during training.

## Method

### Model Architecture

- **Backbone:** ResNet50 pretrained on ImageNet
- **Head:** GAP → BN → Dropout(0.5) → Dense(256, L2) → BN → ReLU → Dropout(0.3) → Dense(4)

### Two-Phase Training

**Phase 1** — Train head only (backbone frozen)
- LR: 1e-3, Epochs: 5
- Purpose: initialize the classification head with meaningful weights before fine-tuning

**Phase 2** — Fine-tune top backbone layers
- Unfreeze last 30 layers of ResNet50 (conv5 block)
- LR: 1e-4 with cosine decay schedule
- Epochs: 15

### Regularization

- Data augmentation (random crop, flip, color jitter)
- Dropout (0.5 + 0.3)
- Batch normalization
- L2 weight regularization
- Class weighting for imbalanced data
- Early stopping on validation loss

## Results

### Binary Screening Metrics (cancer+precancer vs. normal+benign)

| Metric | Value |
|--------|-------|
| Accuracy | 93.50% |
| Precision | 95.06% |
| Recall | 92.22% |
| F1 Score | 93.62% |
| AUC | 97.83% |

### 4-Class Confusion Matrix

```
              Predicted
              cancer  precancer  normal  benign
Actual
  cancer        68       10        0       2
  precancer     11       11        0       2
  normal         0        0       49      13
  benign         0        1        1      48
```

Cancer shows the strongest per-class accuracy (85%). Precancer is the hardest class (45.8%), which is expected given the small sample size and visual similarity to cancer. In the binary grouping, these are combined, yielding strong overall screening performance.

## Project Structure

```
tongue_project_git/
├── TongueAI_TF.py          # main training script
├── TongueAI_TF.ipynb       # Colab notebook version
├── filelabels.csv           # image labels (filepath, class, label)
├── combined2/               # tongue images (1,078 JPEGs)
├── Figures/                 # output plots (ROC, confusion matrices, etc.)
├── Models/                  # saved model weights
└── Dataset/                 # compressed dataset backup
```

## How to Run

### Google Colab (recommended)
1. Upload the project folder to Google Drive
2. Open `TongueAI_TF.ipynb`
3. Set runtime to GPU (T4)
4. Run all cells

### Local
```bash
pip install tensorflow numpy pandas scikit-learn matplotlib seaborn tqdm pillow
python TongueAI_TF.py
```

## Tech Stack

- TensorFlow 2.x / Keras
- ResNet50 (ImageNet pretrained)
- scikit-learn for evaluation metrics
- matplotlib + seaborn for visualization
- Google Colab (T4 GPU)
