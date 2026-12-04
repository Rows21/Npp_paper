"""Metrics always treat malignant (1) as the positive class."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)


def positive_scores(estimator, X):
    if not np.array_equal(estimator.classes_, [0, 1]):
        raise ValueError('Expected benign=0, malignant=1.')
    if hasattr(estimator, 'decision_function'):
        return np.asarray(estimator.decision_function(X)).ravel(), 'decision_function'
    return estimator.predict_proba(X)[:, 1], 'malignant_probability'


def metric_values(y, predictions, scores):
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        'roc_auc': float(roc_auc_score(y, scores)),
        'average_precision': float(average_precision_score(y, scores)),
        'accuracy': float(accuracy_score(y, predictions)),
        'balanced_accuracy': float(balanced_accuracy_score(y, predictions)),
        'precision': float(precision_score(y, predictions, zero_division=0)),
        'recall': float(recall_score(y, predictions, zero_division=0)),
        'f1': float(f1_score(y, predictions, zero_division=0)),
        'specificity': float(tn / (tn + fp)),
    }


def bootstrap_auc(y, scores, seed=42, repeats=2000):
    """Stratified percentile CI, conditional on this fitted model and test set."""
    rng = np.random.default_rng(seed)
    y, scores = np.asarray(y), np.asarray(scores)
    groups = [np.flatnonzero(y == label) for label in [0, 1]]
    aucs = []
    for _ in range(repeats):
        indices = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        aucs.append(roc_auc_score(y[indices], scores[indices]))
    return np.quantile(aucs, [0.025, 0.975]).tolist()
