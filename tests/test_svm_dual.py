
"""Tests for binary SVM dual coefficient extraction."""

import numpy as np
import pytest
from sklearn.svm import SVC

from project.datasets import prepare_dataset
from project.methods.svm_dual import (
    compute_svm_dual_scores,
    compute_svm_margin_scores,
    compute_svm_alpha_tiebroken,
)


@pytest.mark.parametrize("kernel", ["linear", "rbf"])
def test_scores_match_sklearn(kernel):
    data = prepare_dataset(
        name="synthetic",
        n_train=45,
        n_val=15,
        n_test=20,
        seed=42,
        noise_rate=0.1,
    )

    scores = compute_svm_dual_scores(
        data.X_train,
        data.y_train,
        C=1.0,
        kernel=kernel,
    )

    model = SVC(C=1.0, kernel=kernel)
    model.fit(data.X_train, data.y_train)

    expected = np.zeros(len(data.y_train))
    expected[model.support_] = np.abs(model.dual_coef_[0])

    assert scores.shape == (45,)
    assert np.isfinite(scores).all()
    assert np.all(scores >= 0)
    assert np.all(scores <= 1.0 + 1e-8)

    np.testing.assert_allclose(scores, expected, atol=1e-10)


def test_scores_are_deterministic():
    data = prepare_dataset(noise_rate=0.1)

    first = compute_svm_dual_scores(data.X_train, data.y_train)
    second = compute_svm_dual_scores(data.X_train, data.y_train)

    np.testing.assert_array_equal(first, second)


def test_invalid_training_labels():
    data = prepare_dataset(noise_rate=0.1)

    with pytest.raises(ValueError):
        compute_svm_dual_scores(
            data.X_train,
            np.zeros(len(data.y_train), dtype=int),
        )


def test_invalid_C():
    data = prepare_dataset(noise_rate=0.1)

    with pytest.raises(ValueError):
        compute_svm_dual_scores(
            data.X_train,
            data.y_train,
            C=-1,
        )


@pytest.mark.parametrize("kernel", ["linear", "rbf"])
def test_margin_matches_sklearn(kernel):
    data = prepare_dataset(noise_rate=0.1)

    margin = compute_svm_margin_scores(
        data.X_train, data.y_train, C=1.0, kernel=kernel
    )

    model = SVC(C=1.0, kernel=kernel).fit(data.X_train, data.y_train)
    expected = (2 * data.y_train - 1) * model.decision_function(data.X_train)

    np.testing.assert_allclose(margin, expected, atol=1e-10)


def test_margin_is_negative_for_misclassified_points():
    data = prepare_dataset(noise_rate=0.1)

    margin = compute_svm_margin_scores(data.X_train, data.y_train)
    model = SVC(C=1.0, kernel="linear").fit(data.X_train, data.y_train)
    wrong = model.predict(data.X_train) != data.y_train

    assert np.all(margin[wrong] < 0)
    assert np.all(margin[~wrong] >= 0)


def test_tiebroken_is_a_permutation_and_keeps_alpha_order():
    data = prepare_dataset(noise_rate=0.2)

    alpha = compute_svm_dual_scores(data.X_train, data.y_train)
    margin = compute_svm_margin_scores(data.X_train, data.y_train)
    scores = compute_svm_alpha_tiebroken(data.X_train, data.y_train)
    n = len(data.y_train)

    # Every point gets a distinct rank score 1..n: no more ties.
    np.testing.assert_array_equal(np.sort(scores), np.arange(1, n + 1))

    a = np.round(alpha, 8)
    for i in range(n):
        for j in range(n):
            if a[i] > a[j]:
                # Larger alpha always ranks as more suspicious.
                assert scores[i] > scores[j]
            elif a[i] == a[j] and margin[i] < margin[j]:
                # Equal alpha: smaller margin ranks as more suspicious.
                assert scores[i] > scores[j]


def test_gamma_reaches_the_svm():
    data = prepare_dataset(noise_rate=0.1)
    for gamma in (0.01, 5.0):
        model = SVC(C=1.0, kernel="rbf", gamma=gamma).fit(data.X_train, data.y_train)
        expected = (2 * data.y_train - 1) * model.decision_function(data.X_train)
        actual = compute_svm_margin_scores(
            data.X_train, data.y_train, kernel="rbf", gamma=gamma,
        )
        np.testing.assert_allclose(actual, expected, atol=1e-10)


def test_invalid_gamma_is_rejected():
    data = prepare_dataset(noise_rate=0.1)
    with pytest.raises(ValueError):
        compute_svm_dual_scores(data.X_train, data.y_train, kernel="rbf", gamma=0)
