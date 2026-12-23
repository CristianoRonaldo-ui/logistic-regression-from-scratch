"""Compare the from-scratch model with scikit-learn."""

from statistics import mean, pstdev

from sklearn.linear_model import LogisticRegression as SklearnModel

from data_loader import load_dataset
from evaluation import cross_validate
from logistic import LogisticRegression


def main():
    """Cross-validate both models on the same folds."""
    features, labels = load_dataset("data/wdbc.data")
    models = {"From scratch": LogisticRegression, "scikit-learn": SklearnModel}

    for name, create_model in models.items():
        reports = cross_validate(create_model, features, labels)
        print(name)
        for metric in reports[0]:
            values = [report[metric] for report in reports]
            print(f"  {metric:<10}{mean(values):.4f} +/- {pstdev(values):.4f}")


if __name__ == "__main__":
    main()
