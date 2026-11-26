
"""Filtering training data using observation scores."""

import numpy as np


def filter_training_data(
    X_train,
    y_train,
    scores,
    n_remove,
    ascending=True,
):
    """
    Remove the n_remove most suspicious observations.

    ascending=True: remove lowest scores (Banzhaf).
    ascending=False: remove highest scores (SVM alpha).

    Returns filtered X, filtered y, and removed indices.
    """
    X_train = np.asarray(X_train)
    y_train = np.asarray(y_train)
    scores = np.asarray(scores, dtype=float)

    n = len(y_train)

    if X_train.ndim != 2 or len(X_train) != n:
        raise ValueError("Invalid training feature dimensions")
    if scores.shape != (n,) or not np.isfinite(scores).all():
        raise ValueError("Invalid score array")
    if not isinstance(n_remove, (int, np.integer)) or isinstance(n_remove, (bool, np.bool_)):
        raise ValueError("n_remove must be an integer")
    if not 0 <= n_remove < n:
        raise ValueError("n_remove must be between 0 and n-1")

    order = np.argsort(
        scores if ascending else -scores,
        kind="stable",
    )

    removed = order[:n_remove]
    keep_mask = np.ones(n, dtype=bool)
    keep_mask[removed] = False

    if np.unique(y_train[keep_mask]).size < 2:
        raise ValueError("Filtering left fewer than two classes")

    return X_train[keep_mask], y_train[keep_mask], removed
