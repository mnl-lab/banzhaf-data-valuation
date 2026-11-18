"""Independent exhaustive test, only executed after downloading upstream source."""
from itertools import combinations
from pathlib import Path
import numpy as np
import pytest
from project.datasets import prepare_dataset
from project.methods.banzhaf_knn import compute_banzhaf_knn

ROOT = Path(__file__).resolve().parents[1]


def utility(X, y, x_val, y_val, k):
    if len(y) == 0:
        return 0.0
    dist = np.linalg.norm(X - x_val, axis=1)
    neighbors = np.argsort(dist)[:min(k, len(y))]
    labels = y[neighbors]
    votes = np.bincount(labels, minlength=2)
    if votes[0] == votes[1]:
        return 0.0  # The paper's exact hard-label tie utility
    return float(np.argmax(votes) == y_val)


def brute_force(X_train, y_train, X_val, y_val, k):
    n = len(y_train)
    values = np.zeros(n, dtype=float)
    for i in range(n):
        others = [j for j in range(n) if j != i]
        for count in range(len(others) + 1):
            for coalition in combinations(others, count):
                idx = np.asarray(coalition, dtype=int)
                with_i = np.r_[idx, i]
                for xv, yv in zip(X_val, y_val):
                    values[i] += (
                        utility(X_train[with_i], y_train[with_i], xv, yv, k)
                        - utility(X_train[idx], y_train[idx], xv, yv, k)
                    )
    return values / (2 ** (n-1) * len(y_val))


@pytest.mark.parametrize("k", [1, 3])
def test_upstream_dp_matches_independent_enumeration(k):
    if not (ROOT / "third_party" / "knn-banzhaf-code" / "knnbv" / "bv.py").is_file():
        pytest.skip("Run bash scripts/setup_upstream.sh first")
    d = prepare_dataset(n_train=8, n_val=3, n_test=3, seed=11)
    dp = compute_banzhaf_knn(d.X_train, d.y_train, d.X_val, d.y_val, k=k)
    exact = brute_force(d.X_train, d.y_train, d.X_val, d.y_val, k=k)
    np.testing.assert_allclose(dp, exact, atol=1e-10, rtol=1e-8)
