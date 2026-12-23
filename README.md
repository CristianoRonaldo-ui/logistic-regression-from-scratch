# Logistic Regression From Scratch

A binary classifier written in pure Python (no NumPy, no scikit-learn) that predicts whether a breast tumor is malignant or benign

## Results

Evaluated on 113 held-out patients (80/20 stratified split, seed 42):

| Threshold | Accuracy | Precision | Recall | F1 | Missed cancers | False alarms |
|---|---|---|---|---|---|---|
| 0.5 | 0.9912 | 1.0000 | 0.9762 | 0.9880 | 1 | 0 |
| 0.1 | 0.9292 | 0.8400 | 1.0000 | 0.9130 | 0 | 8 |

Lowering the threshold catches every malignant tumor but raises more false alarms. The test set is small, so these numbers will vary with a different split.

## Features

- Sigmoid and log loss that stay stable for extreme values
- Batch gradient descent with loss tracking
- Stratified train/test split
- Z-score scaling fitted on the training set only, to avoid data leakage
- Accuracy, precision, recall, F1 and confusion matrix
- Adjustable decision threshold
- 13 unit tests

## How to Run

```bash
git clone https://github.com/CristianoRonaldo-ui/logistic-regression-from-scratch.git
cd logistic-regression-from-scratch
python src/cli.py
```

Options: `--data`, `--learning-rate`, `--epochs`, `--threshold`

```bash
python src/cli.py --threshold 0.1
```

Example output:

```
Train size: 456 | Test size: 113
Training loss: 0.6931 -> 0.0721
TP: 41  FP: 0  FN: 1  TN: 71
accuracy  0.9912
precision 1.0000
recall    0.9762
f1        0.9880
```

## Run the Tests

```bash
pip install -r requirements.txt
python -m pytest
```

## How It Works

1. Compute `z = w·x + b` for each patient
2. Convert it to a probability: `p = 1 / (1 + e^-z)`
3. Measure the error with log loss
4. Move each weight against its gradient, `mean((p - y) * x)`, and repeat

## Complexity

With `n` patients, `d` features and `e` epochs:

| Step | Time |
|---|---|
| Training | O(e · n · d) |
| Prediction | O(n · d) |

## What I Learned

- Why classification uses log loss: confident wrong answers are punished heavily
- How to rewrite sigmoid to avoid overflow for large negative inputs
- Why the scaler must only see the training data
- Why accuracy alone is not enough when missing a positive case is costly

## Dataset

[Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic), UCI Machine Learning Repository, by Wolberg, Mangasarian, Street and Street. 569 samples, 30 features.

This is a learning project and is not intended for medical use.
