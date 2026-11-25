"""Tests for SVM-Banzhaf with Monte Carlo Maximum Sample Reuse."""

from itertools import product

import numpy as np
import pytest
from sklearn.svm import SVC

from project.methods import banzhaf_svm


@pytest.fixture
def small_data():
    """A deterministic binary problem with six training observations."""
    X_train = np.array([
        [-2.0, 0.0],
        [-1.0, -1.0],
        [0.4, 0.3],
        [0.5, -0.4],
        [1.2, 0.9],
        [2.0, -0.8],
    ])
    y_train = np.array([0, 0, 0, 1, 1, 1])
    X_val = np.array([
        [-1.5, -0.4],
        [-0.2, 0.1],
        [0.8, -0.2],
        [1.5, 0.5],
        [-0.9, 1.5],
    ])
    y_val = np.array([0, 0, 1, 1, 0])
    return X_train, y_train, X_val, y_val


def _reference_utility(mask, X_train, y_train, X_val, y_val):
    """Independent oracle: fit sklearn SVC directly, not _svm_utility."""
    chosen_labels = y_train[mask]
    if np.unique(chosen_labels).size < 2:
        return 0.0  # Same declared utility convention as the project
    model = SVC(C=1.0, kernel="linear")
    model.fit(X_train[mask], chosen_labels)
    return float(np.mean(model.predict(X_val) == y_val))


def _exact_banzhaf(X_train, y_train, X_val, y_val):
    """Enumerate every coalition and apply the original Banzhaf definition."""
    n = len(y_train)
    masks = list(product((False, True), repeat=n))
    utilities = {
        mask: _reference_utility(np.array(mask, dtype=bool), X_train, y_train, X_val, y_val)
        for mask in masks
    }

    scores = np.zeros(n, dtype=float)
    for i in range(n):
        for mask in masks:
            if mask[i]:
                continue
            with_i = list(mask)
            with_i[i] = True
            scores[i] += utilities[tuple(with_i)] - utilities[mask]
    return scores / (2 ** (n - 1))


def test_msr_formula():
    """The final estimator must subtract the two conditional means."""
    sums_in = np.array([1.6, 0.4])
    sums_out = np.array([0.3, 0.6])
    counts_in = np.array([2, 2])
    counts_out = np.array([1, 1])

    actual = banzhaf_svm._estimate_msr(
        sums_in, sums_out, counts_in, counts_out
    )
    np.testing.assert_allclose(actual, [0.5, -0.4], atol=1e-12)

    with pytest.raises(ValueError, match="Insufficient"):
        banzhaf_svm._estimate_msr(
            sums_in, sums_out, np.array([0, 2]), counts_out
        )


def test_invalid_coalitions_have_zero_utility(small_data):
    X_train, y_train, X_val, y_val = small_data
    assert banzhaf_svm._svm_utility(
        np.array([], dtype=int), X_train, y_train, X_val, y_val
    ) == 0.0
    assert banzhaf_svm._svm_utility(
        np.array([0, 1, 2]), X_train, y_train, X_val, y_val
    ) == 0.0


def test_output_shape_finite_and_reproducible(small_data):
    scores1 = banzhaf_svm.compute_banzhaf_svm(*small_data, n_samples=200, seed=42)
    scores2 = banzhaf_svm.compute_banzhaf_svm(*small_data, n_samples=200, seed=42)
    assert scores1.shape == (6,)
    assert np.isfinite(scores1).all()
    assert np.all(np.abs(scores1) <= 1.0)
    np.testing.assert_array_equal(scores1, scores2)


def test_invalid_inputs_are_rejected(small_data):
    X_train, y_train, X_val, y_val = small_data

    with pytest.raises(ValueError, match="Training rows and labels"):
        banzhaf_svm.compute_banzhaf_svm(X_train, y_train[:-1], X_val, y_val)

    broken_X = X_train.copy()
    broken_X[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        banzhaf_svm.compute_banzhaf_svm(broken_X, y_train, X_val, y_val)

    with pytest.raises(ValueError, match="n_samples"):
        banzhaf_svm.compute_banzhaf_svm(*small_data, n_samples=0)


def test_exhaustive_coalitions_match_exact_banzhaf(small_data, monkeypatch):
    """Feed all 2^6 coalitions once; MSR must equal exact Banzhaf."""
    X_train, y_train, X_val, y_val = small_data
    masks = iter(product((False, True), repeat=len(y_train)))

    def exhaustive_sampler(n, rng):
        return np.fromiter(next(masks), dtype=bool, count=n)

    monkeypatch.setattr(banzhaf_svm, "_sample_coalition", exhaustive_sampler)

    actual = banzhaf_svm.compute_banzhaf_svm(
        *small_data, n_samples=2 ** len(y_train), C=1.0, kernel="linear"
    )
    expected = _exact_banzhaf(X_train, y_train, X_val, y_val)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


def test_random_msr_approximates_exact_banzhaf(small_data):
    """With many independent coalitions, actual random sampling approaches the truth."""
    exact = _exact_banzhaf(*small_data)
    estimated = banzhaf_svm.compute_banzhaf_svm(
        *small_data, n_samples=4000, seed=123, C=1.0, kernel="linear"
    )
    assert np.max(np.abs(estimated - exact)) < 0.05
