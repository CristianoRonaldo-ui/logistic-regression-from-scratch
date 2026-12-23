"""Logistic regression implemented from scratch."""

import math


def sigmoid(z):
    """Map any real number to a probability between 0 and 1."""
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1 + exp_z)

def log_loss(labels, probabilities):
    """Return the average binary cross-entropy (lower is better)."""
    epsilon = 1e-15
    total = 0
    for y, p in zip(labels, probabilities):
        p = min(max(p, epsilon), 1 - epsilon)
        total += -math.log(p) if y == 1 else -math.log(1 - p)
    return total / len(labels)
