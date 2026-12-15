import numpy as np

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
)


def train_classification_model():
    dataset = load_breast_cancer()

    X = dataset.data

    # Злокачественная опухоль — положительный класс.
    y = (dataset.target == 0).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = Pipeline([
        ("scaler", StandardScaler()),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=42,
            ),
        ),
    ])

    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_test)[:, 1]

    fpr, tpr, _ = roc_curve(
        y_test,
        probabilities,
    )

    auc = roc_auc_score(
        y_test,
        probabilities,
    )

    thresholds = np.linspace(0, 1, 101)

    precision_values = []
    recall_values = []

    for threshold in thresholds:
        predictions = (
            probabilities >= threshold
        ).astype(int)

        precision_values.append(
            precision_score(
                y_test,
                predictions,
                zero_division=0,
            )
        )

        recall_values.append(
            recall_score(
                y_test,
                predictions,
                zero_division=0,
            )
        )

    return {
        "model": model,
        "y_test": y_test.tolist(),
        "probabilities": probabilities.tolist(),
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
        "auc": float(auc),
        "thresholds": thresholds.tolist(),
        "precision_values": precision_values,
        "recall_values": recall_values,
        "train_size": len(X_train),
        "test_size": len(X_test),
        "total_samples": len(X),
        "feature_count": X.shape[1],
    }


def calculate_classification_metrics(
    model_data,
    threshold=0.5,
):
    threshold = float(threshold)

    if not np.isfinite(threshold):
        raise ValueError("Threshold must be finite")

    if not 0 <= threshold <= 1:
        raise ValueError(
            "Threshold must be between 0 and 1"
        )

    y_test = np.asarray(model_data["y_test"])

    probabilities = np.asarray(
        model_data["probabilities"]
    )

    predictions = (
        probabilities >= threshold
    ).astype(int)

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    tn, fp, fn, tp = matrix.ravel()

    accuracy = accuracy_score(
        y_test,
        predictions,
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0,
    )

    current_fpr = (
        fp / (fp + tn)
        if fp + tn > 0
        else 0.0
    )

    current_tpr = (
        tp / (tp + fn)
        if tp + fn > 0
        else 0.0
    )

    return {
        "threshold": threshold,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "auc": model_data["auc"],
        "confusion_matrix": matrix.tolist(),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "current_fpr": float(current_fpr),
        "current_tpr": float(current_tpr),
        "predictions": predictions.tolist(),
    }