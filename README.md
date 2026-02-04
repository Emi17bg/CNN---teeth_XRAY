# Teeth CNN — Impacted Wisdom Tooth Classification (Panoramic X-rays)

This repository contains a Convolutional Neural Network (CNN) for binary classification of panoramic dental X-ray images into:

- **impacted** (label = 1)
- **not impacted** (label = 0)

The project is part of a Biomedical Engineering machine learning portfolio focused on medical image analysis.

---

## Project Overview

The complete pipeline includes:

1. Reproducible train/validation/test split generation
2. Custom PyTorch `Dataset` for image loading and preprocessing
3. Mini-batch training with `DataLoader`
4. CNN-based feature learning from raw images
5. Model selection using validation loss
6. Final evaluation on a held-out test set using multiple metrics

---

## Dataset Structure

Expected dataset organization:
data/
  raw/
    impacted/
      *.png / *.jpg / *.jpeg
    not_impacted/
      *.png / *.jpg / *.jpeg


 **Note:** Raw image data is not included in this repository.

---

## Folder Structure
src/
  split_data.py
  dataset.py
  dataloaders.py
  model.py
  train.py

data/
  processed/
    splits.csv

artifacts/
  best_model.pt

README.md
requirements.txt
.gitignore

---

## Setup

Create and activate a virtual environment:

**Windows (PowerShell):**
`powershell
python -m venv venv
.\venv\Scripts\Activate.ps1`

## Install dependencies:
'pip install -r requirements.txt'

## Step 1 — Generate Train / Validation / Test Splits

Run:
`powershell
python -m src.split_data`

This script generates:
data/processed/splits.csv

The CSV contains:
- image path
- label (0 or 1)
- split (train / val / test)
- Splits are reproducible thanks to a fixed random seed.

## Step 2 — Train the CNN and Evaluate

Run:
`powershell
python -m src.train`

During training, the script:
prints training and validation loss and accuracy per epoch
saves the best model checkpoint based on validation loss
evaluates the best checkpoint on the test set

## Model Architecture

The CNN architecture consists of:
- 3 convolutional blocks (Conv2D → ReLU → MaxPooling)
- Fully connected classifier:
- Flatten
- Linear (128 units)
- ReLU
- Dropout (0.3)
- Linear (1 output logit)
-Binary classification is trained using BCEWithLogitsLoss.

## Results (Best Checkpoint)
- Test Accuracy: 86.8%
- Test Loss: 0.36
- Confusion Matrix:

[[37  9]
 [ 1 29]]

## Classification Report (Test):

impacted:
- Precision: 0.763
- Recall: 0.967
- F1-score: 0.853

not impacted:
- Precision: 0.974
- Recall: 0.804
- F1-score: 0.881

The model shows strong sensitivity for impacted cases, with very few false negatives.

Notes
- Raw image data is excluded from version control.
- Results may vary slightly between runs due to stochastic training effects.
- The project prioritizes recall for impacted cases, which is desirable in screening scenarios.
