"""Scores for imbalanced data, with uncertainty."""

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score


def scores(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    predicted = (probability >= 0.5).astype(int)
    (tn, fp), (fn, tp) = confusion_matrix(y, predicted, labels=[0, 1])
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "sensitivity": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
        "auc": float(roc_auc_score(y, probability)),
        "brier": float(np.mean((probability - y) ** 2)),
        "true_abnormal": int(tp),
        "missed_abnormal": int(fn),
        "false_alarm": int(fp),
        "true_normal": int(tn),
    }


def group_interval(
    y: np.ndarray, probability: np.ndarray, groups: np.ndarray, seed: int, rounds: int = 1000
) -> tuple[float, float]:
    """95 % interval of the balanced accuracy. Draws whole groups, as beats in a group are not independent."""
    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    values = []
    for _ in range(rounds):
        rows = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        if len(np.unique(y[rows])) == 2:
            values.append(balanced_accuracy_score(y[rows], probability[rows] >= 0.5))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)
