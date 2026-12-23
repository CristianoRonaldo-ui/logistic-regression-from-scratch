"""Tests for the logistic regression model."""

import math

import pytest

from logistic import LogisticRegression, log_loss, sigmoid

FEATURES = [[1], [2], [3], [4]]
LABELS = [0, 0, 1, 1]


def test_sigmoid_of_zero_is_half():
    assert sigmoid(0) == 0.5


def test_sigmoid_handles_extreme_values():
    assert sigmoid(-1000) == pytest.approx(0)
    assert sigmoid(1000) == pytest.approx(1)


def test_log_loss_of_uncertain_prediction():
    assert log_loss([1], [0.5]) == pytest.approx(math.log(2))


def test_log_loss_stays_finite_when_fully_wrong():
    assert math.isfinite(log_loss([1], [0.0]))


def test_training_reduces_loss():
    model = LogisticRegression()
    model.fit(FEATURES, LABELS)
    assert model.loss_history[-1] < model.loss_history[0]


def test_lower_threshold_predicts_more_positives():
    model = LogisticRegression()
    model.fit(FEATURES, LABELS)
    assert model.predict(FEATURES) == LABELS
    assert model.predict(FEATURES, threshold=0.3) == [0, 1, 1, 1]
