"""Wrapper around the authors' pinned exact unweighted kNN Banzhaf implementation."""
from pathlib import Path
import sys
import numpy as np


def compute_banzhaf_knn(X_train, y_train, X_val, y_val, k=3, distance_metric="l2"):
    """Return a finite float array, aligned with the input training order."""
    X_train = np.asarray(X_train, dtype=float)
    X_val = np.asarray(X_val, dtype=float)
    y_train = np.asarray(y_train)
    y_val = np.asarray(y_val)
    if X_train.ndim != 2 or X_val.ndim != 2 or X_train.shape[1] != X_val.shape[1]:
        raise ValueError("X_train and X_val must be 2D with equal feature dimensions")
    if y_train.ndim != 1 or y_val.ndim != 1 or len(y_train) != len(X_train) or len(y_val) != len(X_val):
        raise ValueError("Feature and label arrays must have aligned rows")
    if len(X_train) < 2 or len(X_val) < 1:
        raise ValueError("Need training examples and at least one validation example")
    if not isinstance(k, int) or not 1 <= k <= len(X_train):
        raise ValueError("k must be an integer from 1 to len(X_train)")
    if distance_metric not in {"l1", "l2"}:
        raise ValueError("Unsupported metric; choose l1 or l2")
    if len(np.unique(np.r_[y_train, y_val])) != 2:
        raise ValueError("This component currently supports binary classification only")

    upstream = Path(__file__).resolve().parents[3] / "third_party" / "knn-banzhaf-code"
    if upstream.is_dir() and str(upstream) not in sys.path:
        sys.path.insert(0, str(upstream))
    try:
        from knnbv.bv import dp_unweighted
    except ModuleNotFoundError as e:
        if e.name and e.name.startswith("knnbv"):
            raise RuntimeError("Upstream knnbv library is missing. Run: bash scripts/setup_upstream.sh") from e
        raise

    result = np.asarray(
        dp_unweighted(X_train, y_train, X_val, y_val, k, distance_metric=distance_metric),
        dtype=float,
    )
    if result.shape != (len(X_train),) or not np.isfinite(result).all():
        raise RuntimeError(f"Invalid Banzhaf output shape or nonfinite values: {result.shape}")
    return result
