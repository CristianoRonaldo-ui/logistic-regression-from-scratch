"""Evaluate a model with k-fold cross-validation."""

from metrics import classification_report
from preprocessing import fit_scaler, scale, stratified_k_fold


def cross_validate(create_model, features, labels, k=5):
    """Return one classification report per fold."""
    reports = []

    for test_indices in stratified_k_fold(labels, k):
        held_out = set(test_indices)
        train_indices = [i for i in range(len(labels)) if i not in held_out]

        x_train = [features[i] for i in train_indices]
        y_train = [labels[i] for i in train_indices]
        x_test = [features[i] for i in test_indices]
        y_test = [labels[i] for i in test_indices]

        means, stds = fit_scaler(x_train)
        model = create_model()
        model.fit(scale(x_train, means, stds), y_train)
        predictions = model.predict(scale(x_test, means, stds))
        reports.append(classification_report(y_test, predictions))

    return reports
