"""Split and scale the dataset before training."""

import random


def train_test_split(features, labels, test_ratio=0.2, seed=42):
    """Split the data while keeping the class ratio in both sets."""
    rng = random.Random(seed)
    train_indices = []
    test_indices = []

    for label in sorted(set(labels)):
        indices = [i for i, y in enumerate(labels) if y == label]
        rng.shuffle(indices)
        cut = round(len(indices) * test_ratio)
        test_indices += indices[:cut]
        train_indices += indices[cut:]

    x_train = [features[i] for i in train_indices]
    x_test = [features[i] for i in test_indices]
    y_train = [labels[i] for i in train_indices]
    y_test = [labels[i] for i in test_indices]
    return x_train, x_test, y_train, y_test


def fit_scaler(features):
    """Return the mean and standard deviation of each feature column."""
    means = []
    stds = []
    for column in zip(*features):
        mean = sum(column) / len(column)
        variance = sum((value - mean) ** 2 for value in column) / len(column)
        means.append(mean)
        stds.append(variance**0.5 or 1.0)
    return means, stds


def scale(features, means, stds):
    """Apply z-score scaling using precomputed means and stds."""
    return [
        [(value - m) / s for value, m, s in zip(row, means, stds)] for row in features
    ]


def stratified_k_fold(labels, k=5, seed=42):
    """Return k lists of row indices with similar class ratios."""
    rng = random.Random(seed)
    folds = [[] for _ in range(k)]

    for label in sorted(set(labels)):
        indices = [i for i, y in enumerate(labels) if y == label]
        rng.shuffle(indices)
        for position, index in enumerate(indices):
            folds[position % k].append(index)

    return folds
