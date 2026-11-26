
"""Tests for binary SVM dual coefficient extraction."""

import numpy as np
import pytest
from sklearn.svm import SVC

from project.datasets import prepare_dataset
from project.methods.svm_dual import compute_svm_dual_scores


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
