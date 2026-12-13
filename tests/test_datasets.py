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


@pytest.mark.parametrize("name", ["synthetic", "breast_cancer", "digits38"])
def test_all_arrays_reproducible_and_noise_isolated(name):
    from dataclasses import fields

    a = prepare_dataset(name, noise_rate=.3)
    b = prepare_dataset(name, noise_rate=.3)
    clean = prepare_dataset(name, noise_rate=0)
    for field in fields(a):
        np.testing.assert_array_equal(getattr(a, field.name), getattr(b, field.name))
        if field.name not in {"y_train", "corruption_mask"}:
            np.testing.assert_array_equal(getattr(a, field.name), getattr(clean, field.name))
    changed_seed = prepare_dataset(name, seed=43)
    assert not np.array_equal(a.train_ids, changed_seed.train_ids)


@pytest.mark.parametrize("name", ["synthetic", "breast_cancer", "digits38"])
def test_source_alignment_and_train_only_scaling(name):
    from sklearn.datasets import load_breast_cancer, load_digits, make_classification
    from sklearn.preprocessing import StandardScaler

    if name == "synthetic":
        X, y = make_classification(n_samples=300, n_features=5, n_informative=3,
                                   n_redundant=0, n_classes=2, class_sep=1.5,
                                   flip_y=0.0, random_state=42)
    elif name == "breast_cancer":
        X, y = load_breast_cancer(return_X_y=True)
    else:
        X, y = load_digits(return_X_y=True)
    data = prepare_dataset(name, noise_rate=.2)
    scaler = StandardScaler().fit(X[data.train_ids])
    for split in ("train", "val", "test"):
        ids = getattr(data, f"{split}_ids")
        expected_y = y[ids]
        if name == "digits38":
            assert set(expected_y) == {3, 8}
            expected_y = (expected_y == 8).astype(int)
        labels = data.y_train_clean if split == "train" else getattr(data, f"y_{split}")
        np.testing.assert_array_equal(labels, expected_y)
        np.testing.assert_allclose(getattr(data, f"X_{split}"), scaler.transform(X[ids]), atol=1e-12)
        assert set(labels) == {0, 1}
        # Stratified integer allocations are within one sample of the source ratio.
        source_y = (y[np.isin(y, [3, 8])] == 8) if name == "digits38" else y
        assert abs(labels.sum() - len(labels) * source_y.mean()) <= 1


def test_heldout_features_do_not_affect_training(monkeypatch):
    import project.datasets as datasets

    before = prepare_dataset()
    X, y, ids = datasets._raw_dataset("synthetic", 42)
    X[np.r_[before.val_ids, before.test_ids]] += 1e6
    monkeypatch.setattr(datasets, "_raw_dataset", lambda name, seed: (X, y, ids))
    after = prepare_dataset()
    np.testing.assert_array_equal(before.X_train, after.X_train)
    assert not np.allclose(before.X_val, after.X_val)
    assert not np.allclose(before.X_test, after.X_test)


@pytest.mark.parametrize("noise,count", [(0, 0), (1, 45), (.1, 4), (.3, 14)])
def test_corruption_count_rounds_ties_to_even(noise, count):
    data = prepare_dataset(noise_rate=noise)
    assert data.corruption_mask.dtype == bool
    assert data.corruption_mask.sum() == count
    np.testing.assert_array_equal(data.y_train != data.y_train_clean, data.corruption_mask)
    np.testing.assert_array_equal(data.y_train[data.corruption_mask],
                                  1 - data.y_train_clean[data.corruption_mask])


@pytest.mark.parametrize("name,total", [("synthetic", 300), ("breast_cancer", 569), ("digits38", 357)])
@pytest.mark.parametrize("unused", [0, 1, 2])
def test_full_source_and_small_unused_remainders(name, total, unused):
    data = prepare_dataset(name, n_train=total - 20 - unused, n_val=10, n_test=10)
    assert len(data.y_train) == total - 20 - unused
    assert len(data.y_val) == len(data.y_test) == 10
    combined = np.r_[data.train_ids, data.val_ids, data.test_ids]
    assert len(np.unique(combined)) == total - unused
    assert set(data.y_train_clean) == set(data.y_val) == set(data.y_test) == {0, 1}


@pytest.mark.parametrize("name,total", [("synthetic", 300), ("breast_cancer", 569), ("digits38", 357)])
@pytest.mark.parametrize("unused", [0, 1, 2])
def test_minimum_splits_with_small_unused_remainders(name, total, unused):
    for seed in range(3):
        data = prepare_dataset(name, n_train=total - 4 - unused, n_val=2, n_test=2, seed=seed)
        assert len(data.y_train) == total - 4 - unused
        assert len(data.y_val) == len(data.y_test) == 2
        assert len(np.unique(np.r_[data.train_ids, data.val_ids, data.test_ids])) == total - unused
        assert set(data.y_train_clean) == set(data.y_val) == set(data.y_test) == {0, 1}


@pytest.mark.parametrize("kwargs,match", [
    ({"name": "unknown"}, "Unknown dataset"),
    ({"n_train": 301}, "exceed dataset size"),
    ({"n_train": 1}, "n_train"),
    ({"n_val": 0}, "n_val"),
    ({"n_test": -1}, "n_test"),
    ({"n_train": 3.5}, "n_train"),
    ({"n_val": True}, "n_val"),
    ({"n_test": "20"}, "n_test"),
    ({"seed": -1}, "seed"),
    ({"seed": 2**32 - 2}, "seed"),
    ({"seed": 1.5}, "seed"),
    ({"seed": True}, "seed"),
    ({"noise_rate": -.1}, "noise_rate"),
    ({"noise_rate": 1.1}, "noise_rate"),
    ({"noise_rate": np.nan}, "noise_rate"),
    ({"noise_rate": np.inf}, "noise_rate"),
    ({"noise_rate": "0.1"}, "noise_rate"),
    ({"noise_rate": True}, "noise_rate"),
])
def test_invalid_configuration(kwargs, match):
    with pytest.raises(ValueError, match=match):
        prepare_dataset(**kwargs)


# ---------------------------------------------------------------------------
# Moons dataset and boundary-dependent noise
# ---------------------------------------------------------------------------

def test_moons_dataset_shape_and_labels():
    d = prepare_dataset("moons", n_train=180, n_val=60, n_test=60, seed=42)
    assert d.X_train.shape == (180, 2)
    assert set(np.unique(d.y_train)) == {0, 1}
    assert not d.corruption_mask.any()


@pytest.mark.parametrize("name", ["synthetic", "moons", "breast_cancer", "digits38"])
def test_boundary_noise_flips_exact_count_of_training_labels_only(name):
    uniform = prepare_dataset(name, 180, 60, 60, seed=42, noise_rate=0.2)
    boundary = prepare_dataset(name, 180, 60, 60, seed=42, noise_rate=0.2,
                               noise_type="boundary")
    # Same split and same number of flips; only which labels are flipped changes.
    np.testing.assert_array_equal(uniform.train_ids, boundary.train_ids)
    np.testing.assert_array_equal(uniform.y_val, boundary.y_val)
    np.testing.assert_array_equal(uniform.y_test, boundary.y_test)
    assert boundary.corruption_mask.sum() == round(180 * 0.2)
    np.testing.assert_array_equal(
        boundary.corruption_mask, boundary.y_train != boundary.y_train_clean,
    )


def test_boundary_noise_is_reproducible():
    a = prepare_dataset("synthetic", 180, 60, 60, seed=7, noise_rate=0.1, noise_type="boundary")
    b = prepare_dataset("synthetic", 180, 60, 60, seed=7, noise_rate=0.1, noise_type="boundary")
    np.testing.assert_array_equal(a.corruption_mask, b.corruption_mask)


@pytest.mark.parametrize("name", ["synthetic", "moons", "breast_cancer", "digits38"])
def test_boundary_noise_flips_points_closer_to_the_boundary(name):
    from sklearn.linear_model import LogisticRegression

    uniform = prepare_dataset(name, 180, 60, 60, seed=42, noise_rate=0.2)
    boundary = prepare_dataset(name, 180, 60, 60, seed=42, noise_rate=0.2,
                               noise_type="boundary")
    model = LogisticRegression(max_iter=5000).fit(boundary.X_train, boundary.y_train_clean)
    distance = np.abs(model.decision_function(boundary.X_train))
    assert distance[boundary.corruption_mask].mean() < distance[uniform.corruption_mask].mean()


def test_unknown_noise_type_is_rejected():
    with pytest.raises(ValueError, match="noise_type"):
        prepare_dataset("synthetic", noise_rate=0.1, noise_type="adversarial")
