import numpy as np
import pytest
from project.datasets import prepare_dataset


@pytest.mark.parametrize("name", ["synthetic", "breast_cancer", "digits38"])
def test_split_integrity(name):
    d = prepare_dataset(name, n_train=30, n_val=10, n_test=10, seed=42, noise_rate=0.2)
    assert d.X_train.shape[0] == len(d.y_train) == 30
    assert len(d.y_val) == 10 and len(d.y_test) == 10
    assert not (set(d.train_ids) & set(d.val_ids))
    assert not (set(d.train_ids) & set(d.test_ids))
    assert not (set(d.val_ids) & set(d.test_ids))
    assert d.corruption_mask.sum() == 6
    assert np.array_equal(d.y_train[d.corruption_mask], 1 - d.y_train_clean[d.corruption_mask])
    assert np.array_equal(d.y_train[~d.corruption_mask], d.y_train_clean[~d.corruption_mask])
    assert set(np.unique(d.y_train)) <= {0, 1}
    assert np.all(np.isfinite(d.X_train))


def test_reproducible():
    a = prepare_dataset(seed=42, noise_rate=.1)
    b = prepare_dataset(seed=42, noise_rate=.1)
    assert np.array_equal(a.train_ids, b.train_ids)
    assert np.array_equal(a.corruption_mask, b.corruption_mask)
    assert np.array_equal(a.X_train, b.X_train)
