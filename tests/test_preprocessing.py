"""Tests for splitting and scaling the data."""

from preprocessing import fit_scaler, scale, train_test_split

FEATURES = [[i] for i in range(100)]
LABELS = [1] * 40 + [0] * 60


def test_split_keeps_class_ratio():
    _, x_test, y_train, y_test = train_test_split(FEATURES, LABELS)
    assert len(x_test) == 20
    assert sum(y_test) == 8
    assert sum(y_train) == 32


def test_split_uses_every_row_once():
    x_train, x_test, _, _ = train_test_split(FEATURES, LABELS)
    assert sorted(x_train + x_test) == FEATURES


def test_scale_uses_mean_and_std():
    data = [[1, 100], [3, 300]]
    means, stds = fit_scaler(data)
    assert scale(data, means, stds) == [[-1, -1], [1, 1]]


def test_constant_column_does_not_crash():
    data = [[5], [5]]
    means, stds = fit_scaler(data)
    assert scale(data, means, stds) == [[0], [0]]
