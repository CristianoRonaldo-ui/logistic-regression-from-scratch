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


class LogisticRegression:
    """Binary classifier trained with batch gradient descent."""

    def __init__(self, learning_rate=0.1, epochs=500):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights = []
        self.bias = 0.0
        self.loss_history = []

    def predict_proba(self, features):
        """Return the probability of class 1 for each row."""
        return [
            sigmoid(sum(w * x for w, x in zip(self.weights, row)) + self.bias)
            for row in features
        ]

    def predict(self, features, threshold=0.5):
        """Return 1 when the probability reaches the threshold, else 0."""
        return [1 if p >= threshold else 0 for p in self.predict_proba(features)]

    def fit(self, features, labels):
        """Learn the weights and bias from the training data."""
        n = len(features)
        self.weights = [0.0] * len(features[0])
        self.bias = 0.0
        self.loss_history = []

        for _ in range(self.epochs):
            probabilities = self.predict_proba(features)
            self.loss_history.append(log_loss(labels, probabilities))
            errors = [p - y for p, y in zip(probabilities, labels)]

            for j, column in enumerate(zip(*features)):
                gradient = sum(e * x for e, x in zip(errors, column)) / n
                self.weights[j] -= self.learning_rate * gradient
            self.bias -= self.learning_rate * sum(errors) / n
