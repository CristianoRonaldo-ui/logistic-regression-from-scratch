"""Train and evaluate the classifier from the command line."""

import argparse

from data_loader import load_dataset
from logistic import LogisticRegression
from metrics import classification_report, confusion_matrix
from preprocessing import fit_scaler, scale, train_test_split


def parse_args():
    """Define and read the command line options."""
    parser = argparse.ArgumentParser(description="Breast cancer classifier")
    parser.add_argument("--data", default="data/wdbc.data")
    parser.add_argument("--learning-rate", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def main():
    """Run the full pipeline and print the results."""
    args = parse_args()

    features, labels = load_dataset(args.data)
    x_train, x_test, y_train, y_test = train_test_split(features, labels)
    means, stds = fit_scaler(x_train)

    model = LogisticRegression(args.learning_rate, args.epochs)
    model.fit(scale(x_train, means, stds), y_train)
    predictions = model.predict(scale(x_test, means, stds), args.threshold)

    tp, fp, fn, tn = confusion_matrix(y_test, predictions)
    print(f"Train size: {len(x_train)} | Test size: {len(x_test)}")
    print(f"Training loss: {model.loss_history[0]:.4f} -> {model.loss_history[-1]:.4f}")
    print(f"TP: {tp}  FP: {fp}  FN: {fn}  TN: {tn}")
    for name, value in classification_report(y_test, predictions).items():
        print(f"{name:<10}{value:.4f}")


if __name__ == "__main__":
    main()
