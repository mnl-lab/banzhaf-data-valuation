"""Helpers for SVM hyperparameters given on the command line."""

import numpy as np


def resolve_gamma(spec, X_train):
    """Turn a gamma specification into a value sklearn's SVC accepts.

    Accepted specifications (strings or numbers):
      "scale"        -> 1 / (n_features * X_train.var())   (sklearn default)
      "auto"         -> 1 / n_features
      "<m>xscale"    -> m times the "scale" value, e.g. "0.1xscale", "10xscale"
      a number       -> that gamma, e.g. "0.5" or 0.5

    Multiples of "scale" are recommended: the same absolute gamma means very
    different things on 2 features (moons) and 64 features (digits).
    Always returns a positive float, so the exact value can be logged.
    """
    X_train = np.asarray(X_train, dtype=float)
    if X_train.ndim != 2 or X_train.shape[1] < 1:
        raise ValueError("X_train must be a 2D array with at least one feature")

    n_features = X_train.shape[1]
    variance = float(X_train.var())
    scale = 1.0 / (n_features * variance) if variance > 0 else 1.0

    text = str(spec).strip().lower()

    if text == "scale":
        value = scale
    elif text == "auto":
        value = 1.0 / n_features
    elif text.endswith("xscale"):
        try:
            multiplier = float(text[: -len("xscale")])
        except ValueError as exc:
            raise ValueError(f"Invalid gamma specification {spec!r}") from exc
        value = multiplier * scale
    else:
        try:
            value = float(text)
        except ValueError as exc:
            raise ValueError(f"Invalid gamma specification {spec!r}") from exc

    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"gamma must be positive, got {spec!r}")

    return float(value)
