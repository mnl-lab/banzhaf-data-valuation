"""SVM-based suspiciousness scores for binary classification.

Three scores, all computed from ONE fitted SVC:

* ``compute_svm_dual_scores``      -> |alpha_i|, larger = more suspicious.
  Original baseline. Many points tie at alpha = C.
* ``compute_svm_margin_scores``    -> y_i * f(x_i), SMALLER = more suspicious.
  Negative means the SVM puts the point on the wrong side of the boundary.
* ``compute_svm_alpha_tiebroken``  -> alpha ranking with ties broken by margin,
  returned as a score where larger = more suspicious.
"""

import numpy as np
from sklearn.svm import SVC


def _validate(X_train, y_train, C, kernel, gamma="scale"):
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

    if isinstance(gamma, str):
        if gamma not in ("scale", "auto"):
            raise ValueError("gamma must be 'scale', 'auto' or a positive number")
    elif not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be 'scale', 'auto' or a positive number")

    return X_train, y_train


def _fit_svm(X_train, y_train, C, kernel, gamma="scale"):
    model = SVC(C=C, kernel=kernel, gamma=gamma)
    model.fit(X_train, y_train)
    return model


def _alpha_from_model(model, n):
    scores = np.zeros(n, dtype=float)
    scores[model.support_] = np.abs(model.dual_coef_[0])
    return scores


def _margin_from_model(model, X_train, y_train):
    # decision_function > 0 means class 1 (model.classes_ == [0, 1]).
    # Map labels {0, 1} -> {-1, +1} so that margin = y_signed * f(x).
    y_signed = 2 * y_train - 1
    return y_signed * model.decision_function(X_train)


def compute_svm_dual_scores(X_train, y_train, C=1.0, kernel="linear", gamma="scale"):
    """Return one nonnegative SVM dual coefficient |alpha_i| per training point."""
    X_train, y_train = _validate(X_train, y_train, C, kernel, gamma)
    model = _fit_svm(X_train, y_train, C, kernel, gamma)
    return _alpha_from_model(model, len(y_train))


def compute_svm_margin_scores(X_train, y_train, C=1.0, kernel="linear", gamma="scale"):
    """Return the signed functional margin y_i * f(x_i) per training point.

    Smaller (more negative) = more suspicious.
    """
    X_train, y_train = _validate(X_train, y_train, C, kernel, gamma)
    model = _fit_svm(X_train, y_train, C, kernel, gamma)
    return _margin_from_model(model, X_train, y_train)


def compute_svm_alpha_tiebroken(X_train, y_train, C=1.0, kernel="linear", gamma="scale"):
    """Alpha ranking with ties broken by the margin.

    Points are ordered by alpha (descending); among equal alphas
    (for example all points at alpha = C), the one with the smaller
    margin comes first. The result is a score where larger = more
    suspicious: the most suspicious point gets n, the least gets 1.
    """
    X_train, y_train = _validate(X_train, y_train, C, kernel, gamma)
    model = _fit_svm(X_train, y_train, C, kernel, gamma)

    alpha = _alpha_from_model(model, len(y_train))
    margin = _margin_from_model(model, X_train, y_train)

    # Round alpha so values that differ only by solver noise count as ties.
    alpha_key = np.round(alpha, 8)

    # np.lexsort sorts by the LAST key first.
    # Primary: -alpha (largest alpha first). Secondary: margin (smallest first).
    order = np.lexsort((margin, -alpha_key))

    n = len(y_train)
    scores = np.empty(n, dtype=float)
    scores[order] = np.arange(n, 0, -1, dtype=float)
    return scores
