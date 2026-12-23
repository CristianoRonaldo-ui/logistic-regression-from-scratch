"""Load the Breast Cancer Wisconsin (Diagnostic) dataset."""

import csv

LABELS = {"M": 1, "B": 0}


def load_dataset(path):
    """Return (features, labels) where 1 = malignant and 0 = benign."""
    features = []
    labels = []

    with open(path, newline="") as file:
        for line_number, row in enumerate(csv.reader(file), start=1):
            if not row:
                continue
            try:
                label = LABELS[row[1]]
                values = [float(value) for value in row[2:]]
            except (KeyError, IndexError, ValueError) as error:
                raise ValueError(f"Invalid data on line {line_number}") from error
            labels.append(label)
            features.append(values)

    return features, labels
