from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt
from pathlib import Path


def evaluate_model(model, X_test, y_test):
    """Evaluate the trained classification model."""

    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(
            y_test, y_pred, average="macro"
        ),
        "recall": recall_score(
            y_test, y_pred, average="macro"
        ),
        "f1_score": f1_score(
            y_test, y_pred, average="macro"
        )
    }

    return metrics


def save_confusion_matrix(model, X_test, y_test):
    """Generate and save the confusion matrix."""

    y_pred = model.predict(X_test)

    output_path = Path("outputs/confusion_matrix.png")

    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        labels=list(range(10)),
        cmap="Blues"
    )

    plt.title("KNN - Handwritten Digit Classification")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

    return output_path