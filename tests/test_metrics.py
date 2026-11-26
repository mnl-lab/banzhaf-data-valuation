import numpy as np
import pytest


from project.metrics import (
suspicious_ranking,
evaluate_detection,
evaluate_agreement,
)

def test_perfect_detection():
    truth = np.array([True, False, True, False])
    scores = np.array([0.9, 0.1, 0.8, 0.2])

    result = evaluate_detection(truth, scores, k=2)

    assert result["average_precision"] == pytest.approx(1.0)
    assert result["roc_auc"] == pytest.approx(1.0)
    assert result["precision_at_k"] == 1.0
    assert result["recall_at_k"] == 1.0

def test_stable_ties():
    scores = np.array([0.5, 0.9, 0.9, 0.1])
    ranking = suspicious_ranking(scores)
    np.testing.assert_array_equal(ranking, [1, 2, 0, 3])

def test_identical_rankings_agree():
    a = np.array([0.5, 0.1, 0.9, 0.3])
    result = evaluate_agreement(a, a, k=2)

    assert result["spearman"] == pytest.approx(1.0)
    assert result["top_k_overlap"] == 1.0

def test_opposite_rankings():
    a = np.array([1., 2., 3., 4.])
    b = -a

    result = evaluate_agreement(a, b, k=2)

    assert result["spearman"] == pytest.approx(-1.0)
    assert result["top_k_overlap"] == 0.0

def test_no_corrupted_labels():
    truth = np.zeros(5, dtype=bool)
    scores = np.arange(5, dtype=float)

    result = evaluate_detection(truth, scores, k=2)

    assert np.isnan(result["average_precision"])
    assert np.isnan(result["roc_auc"])
    assert np.isnan(result["recall_at_k"])