"""Time-holdout detector metrics; report all required metrics, never accuracy alone."""

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def select_threshold_min_precision(y_true, scores, min_precision: float = 0.8) -> float:
    """Maximize validation recall while meeting a configured precision floor."""
    if not 0 < min_precision <= 1:
        raise ValueError("min_precision must be greater than 0 and at most 1")
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    eligible = np.flatnonzero(precision[:-1] >= min_precision)
    if not len(eligible):
        raise ValueError(
            f"No validation threshold meets the required precision of {min_precision:.3f}"
        )
    best_recall = recall[eligible].max()
    best = eligible[recall[eligible] == best_recall]
    return float(thresholds[best[-1]])


def evaluate(model, X_test, y_test, threshold: float = 0.5):
    """Return PR-AUC, recall, precision, F1, MCC, and ROC-AUC on a time holdout."""
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1")
    scores = model.predict_proba(X_test)[:, 1]
    predictions = scores >= threshold
    return {
        "pr_auc": float(average_precision_score(y_test, scores)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_test, predictions)),
        "roc_auc": float(roc_auc_score(y_test, scores)) if len(set(y_test)) == 2 else float("nan"),
    }
