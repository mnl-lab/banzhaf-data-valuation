
"""Metrics for mislabeled-data detection and ranking agreement."""

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score


def suspicious_ranking(scores):
    """Rank observations from most to least suspicious.

    Larger scores mean more suspicious.
    Uses stable sorting for reproducibility when scores are tied.
    """
    scores = np.asarray(scores, dtype=float)

    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Scores must be a finite 1D array")

    return np.argsort(-scores, kind="stable")


def evaluate_detection(corruption_mask, suspiciousness, k):
    """Evaluate a method's ability to identify corrupted training labels.

    Parameters
    ----------
    corruption_mask : array-like of bool
        True for deliberately corrupted training labels.
    suspiciousness : array-like of float
        Higher scores indicate greater suspicion.
    k : int
        Number of observations selected for inspection/removal.
    """
    truth = np.asarray(corruption_mask, dtype=bool)
    scores = np.asarray(suspiciousness, dtype=float)

    if truth.ndim != 1 or scores.shape != truth.shape:
        raise ValueError("Mask and scores must be aligned 1D arrays")

    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite")

    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)):
        raise ValueError("k must be an integer")

    if not 1 <= k <= len(truth):
        raise ValueError("k must be between 1 and the dataset size")

    ranking = suspicious_ranking(scores)
    flagged = ranking[:k]

    n_corrupted = int(truth.sum())
    true_positives = int(truth[flagged].sum())

    precision = true_positives / k
    recall = (
        true_positives / n_corrupted
        if n_corrupted > 0 else float("nan")
    )

    # AP and ROC-AUC require both classes in the ground truth.
    if 0 < n_corrupted < len(truth):
        ap = float(average_precision_score(truth, scores))
        auc = float(roc_auc_score(truth, scores))
    else:
        ap = float("nan")
        auc = float("nan")

    return {
        "average_precision": ap,
        "roc_auc": auc,
        "precision_at_k": precision,
        "recall_at_k": recall,
        "true_positives_at_k": true_positives,
        "n_corrupted": n_corrupted,
        "k": int(k),
    }


def evaluate_agreement(scores_a, scores_b, k):
    """Compare two suspiciousness rankings.

    Returns Spearman correlation and top-k overlap.
    """
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)

    if a.ndim != 1 or b.shape != a.shape:
        raise ValueError("Scores must be aligned 1D arrays")

    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Scores must be finite")

    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)):
        raise ValueError("k must be an integer")

    if not 1 <= k <= len(a):
        raise ValueError("Invalid k")

    top_a = set(suspicious_ranking(a)[:k].tolist())
    top_b = set(suspicious_ranking(b)[:k].tolist())

    overlap = len(top_a & top_b) / k

    # Spearman is undefined when either score array is constant.
    if np.unique(a).size < 2 or np.unique(b).size < 2:
        correlation = float("nan")
    else:
        correlation = float(spearmanr(a, b).statistic)

    return {
        "spearman": correlation,
        "top_k_overlap": overlap,
        "k": int(k),
    }
