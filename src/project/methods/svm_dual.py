
"""SVM dual coefficient scores for binary classification."""

import numpy as np
from sklearn.svm import SVC


def compute_svm_dual_scores(
    X_train,
    y_train,
    C=1.0,
    kernel="linear",
):
    """Return one nonnegative SVM dual coefficient per training point."""

    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train)

    if X_train.ndim != 2 or y_train.ndim != 1:
        raise ValueError("Invalid input dimensions")

    if len(X_train) != len(y_train):
        raise ValueError("Features and labels must align")

    if not np.isfinite(X_train).all():
        raise ValueError("Training features must be finite")

    if not np.array_equal(np.unique(y_train), [0, 1]):
        raise ValueError("Expected binary labels 0 and 1")

    if not np.isfinite(C) or C <= 0:
        raise ValueError("C must be positive and finite")

    if kernel not in ("linear", "rbf"):
        raise ValueError("Unsupported SVM kernel")

    model = SVC(C=C, kernel=kernel)
    model.fit(X_train, y_train)

    scores = np.zeros(len(y_train), dtype=float)
    scores[model.support_] = np.abs(model.dual_coef_[0])

    return scores
