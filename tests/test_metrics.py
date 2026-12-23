"""Tests for the classification metrics."""

import pytest

from metrics import classification_report, confusion_matrix

LABELS = [1, 1, 1, 1, 0, 0]
PREDICTIONS = [1, 1, 0, 0, 0, 1]


def test_confusion_matrix_counts():
    assert confusion_matrix(LABELS, PREDICTIONS) == (2, 1, 2, 1)


def test_classification_report_values():
    report = classification_report(LABELS, PREDICTIONS)
    assert report["accuracy"] == pytest.approx(0.5)
    assert report["precision"] == pytest.approx(2 / 3)
    assert report["recall"] == pytest.approx(0.5)
    assert report["f1"] == pytest.approx(4 / 7)


def test_precision_is_zero_without_positive_predictions():
    assert classification_report([1, 0], [0, 0])["precision"] == 0.0
