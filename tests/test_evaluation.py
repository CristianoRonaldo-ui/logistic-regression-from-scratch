"""Tests for k-fold splitting and cross-validation."""

from evaluation import cross_validate
from logistic import LogisticRegression
from preprocessing import stratified_k_fold

FEATURES = [[0]] * 60 + [[10]] * 40
LABELS = [0] * 60 + [1] * 40


def test_folds_use_every_row_once():
    folds = stratified_k_fold(LABELS)
    all_indices = [i for fold in folds for i in fold]
    assert sorted(all_indices) == list(range(100))


def test_folds_keep_class_ratio():
    for fold in stratified_k_fold(LABELS):
        assert len(fold) == 20
        assert sum(LABELS[i] for i in fold) == 8


def test_cross_validate_returns_one_report_per_fold():
    reports = cross_validate(LogisticRegression, FEATURES, LABELS)
    assert len(reports) == 5
    assert all(report["accuracy"] == 1.0 for report in reports)
