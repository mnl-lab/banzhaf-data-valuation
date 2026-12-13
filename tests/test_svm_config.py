"""Tests for turning command-line gamma values into numbers."""

import numpy as np
import pytest

from project.svm_config import resolve_gamma


@pytest.fixture
def X():
    return np.random.default_rng(0).normal(size=(50, 4))


def test_scale_matches_sklearn_definition(X):
    assert resolve_gamma("scale", X) == pytest.approx(1 / (4 * X.var()))


def test_auto_is_one_over_features(X):
    assert resolve_gamma("auto", X) == pytest.approx(0.25)


@pytest.mark.parametrize("multiplier", [0.1, 1, 10])
def test_multiples_of_scale(X, multiplier):
    assert resolve_gamma(f"{multiplier}xscale", X) == pytest.approx(
        multiplier * resolve_gamma("scale", X)
    )


def test_plain_numbers(X):
    assert resolve_gamma("0.5", X) == 0.5
    assert resolve_gamma(2, X) == 2.0


@pytest.mark.parametrize("spec", ["0", "-1", "big", "axscale", "0xscale"])
def test_invalid_specifications(X, spec):
    with pytest.raises(ValueError):
        resolve_gamma(spec, X)
