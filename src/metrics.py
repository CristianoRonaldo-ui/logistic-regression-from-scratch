"""Evaluation metrics for binary classification."""


def confusion_matrix(labels, predictions):
    """Return (tp, fp, fn, tn) where class 1 is positive."""
    pairs = list(zip(labels, predictions))
    tp = pairs.count((1, 1))
    fp = pairs.count((0, 1))
    fn = pairs.count((1, 0))
    tn = pairs.count((0, 0))
    return tp, fp, fn, tn


def classification_report(labels, predictions):
    """Return accuracy, precision, recall and F1 as a dictionary."""
    tp, fp, fn, tn = confusion_matrix(labels, predictions)
    return {
        "accuracy": (tp + tn) / len(labels),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
    }
