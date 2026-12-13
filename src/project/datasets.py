"""Reproducible binary benchmarks with fixed disjoint splits and optional label flips."""
from dataclasses import dataclass
from numbers import Integral, Real
import numpy as np
from sklearn.datasets import make_classification, make_moons, load_breast_cancer, load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


NOISE_TYPES = ("uniform", "boundary")

# Boundary noise: flip probability is proportional to exp(-|d_i| / tau), where
# d_i is the distance of training point i to a logistic-regression boundary
# fitted on the CLEAN training data, and tau = BOUNDARY_TEMPERATURE * median(|d|).
# Smaller temperature = flips concentrate more tightly around the boundary.
BOUNDARY_TEMPERATURE = 0.5


@dataclass(frozen=True)
class PreparedData:
    name: str
    X_train: np.ndarray
    y_train: np.ndarray          # Noisy labels seen by the algorithms
    y_train_clean: np.ndarray    # Retained solely for evaluation
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    train_ids: np.ndarray        # Original source-dataset indices
    val_ids: np.ndarray
    test_ids: np.ndarray
    corruption_mask: np.ndarray


def _raw_dataset(name: str, seed: int):
    if name == "synthetic":
        X, y = make_classification(
            n_samples=300, n_features=5, n_informative=3, n_redundant=0,
            n_classes=2, class_sep=1.5, flip_y=0.0, random_state=seed,
        )
    elif name == "moons":
        # Non-linear benchmark: two interleaving half-circles, 2 features.
        X, y = make_moons(n_samples=300, noise=0.2, random_state=seed)
    elif name == "breast_cancer":
        X, y = load_breast_cancer(return_X_y=True)
    elif name == "digits38":
        X, y = load_digits(return_X_y=True)
        keep = (y == 3) | (y == 8)
        source_ids = np.flatnonzero(keep)
        X, y = X[keep], (y[keep] == 8).astype(int)
    else:
        raise ValueError(f"Unknown dataset {name!r}; choose synthetic, moons, breast_cancer, digits38")
    if name != "digits38":
        source_ids = np.arange(len(y))
    return np.asarray(X, dtype=float), np.asarray(y, dtype=int), source_ids


def prepare_dataset(
    name="synthetic", n_train=45, n_val=15, n_test=20,
    seed=42, noise_rate=0.0, noise_type="uniform",
) -> PreparedData:
    """Prepare fixed-source splits, with train-only scaling and binary label flips.

    Exactly round(n_train * noise_rate) distinct labels are flipped (Python's
    ties-to-even rounding). Synthetic generation always uses 300 samples.
    IDs index the original sklearn dataset, before any class filtering.

    noise_type="uniform": every training label is equally likely to be flipped.
    noise_type="boundary": labels close to the class boundary are more likely
    to be flipped (see _boundary_flip_probabilities). Same number of flips.
    """
    if noise_type not in NOISE_TYPES:
        raise ValueError(f"noise_type must be one of {NOISE_TYPES}")
    if (isinstance(noise_rate, (bool, np.bool_)) or not isinstance(noise_rate, Real)
            or not np.isfinite(noise_rate) or not 0 <= noise_rate <= 1):
        raise ValueError("noise_rate must be in [0, 1]")
    for key, size in (("n_train", n_train), ("n_val", n_val), ("n_test", n_test)):
        if isinstance(size, (bool, np.bool_)) or not isinstance(size, Integral) or size < 2:
            raise ValueError(f"{key} must be an integer of at least 2 for binary stratification")
    if (isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral)
            or not 0 <= seed <= 2**32 - 3):
        raise ValueError("seed must be an integer in [0, 2**32 - 3] (split seeds use seed + 1 and + 2)")
    seed = int(seed)
    X, y, source_ids = _raw_dataset(name, seed)
    if n_train + n_val + n_test > len(y):
        raise ValueError("Requested split sizes exceed dataset size")
    idx = np.arange(len(y))
    remainder, test_ids = train_test_split(
        idx, test_size=n_test, stratify=y, random_state=seed,
    )
    train_ids, pool = train_test_split(
        remainder, train_size=n_train, stratify=y[remainder], random_state=seed+1,
    )
    if len(pool) == n_val:
        val_ids = pool
    elif len(pool) == n_val + 1 or np.min(np.bincount(y[pool], minlength=2)) < 2:
        # Only validation needs both classes; the unused complement may have
        # one row or one class. sklearn requires both partitions stratifiable.
        counts = np.bincount(y[pool], minlength=2)
        n_zero = int(np.clip(round(n_val * counts[0] / len(pool)),
                             max(1, n_val - counts[1]), min(counts[0], n_val - 1)))
        rng = np.random.default_rng(seed + 2)
        val_ids = rng.permutation(np.r_[
            rng.choice(pool[y[pool] == 0], n_zero, replace=False),
            rng.choice(pool[y[pool] == 1], n_val - n_zero, replace=False),
        ])
    else:
        val_ids, _ = train_test_split(
            pool, train_size=n_val, stratify=y[pool], random_state=seed+2,
        )
    scaler = StandardScaler().fit(X[train_ids])
    clean = y[train_ids].copy()
    noisy = clean.copy()
    flip_mask = np.zeros(n_train, dtype=bool)
    n_flip = round(n_train * noise_rate)
    if n_flip:
        if noise_type == "uniform":
            flip_indices = np.random.default_rng(seed + 1000).choice(
                n_train, size=n_flip, replace=False,
            )
        else:
            probabilities = _boundary_flip_probabilities(
                scaler.transform(X[train_ids]), clean,
            )
            flip_indices = np.random.default_rng(seed + 1000).choice(
                n_train, size=n_flip, replace=False, p=probabilities,
            )
        flip_mask[flip_indices] = True
        noisy[flip_indices] = 1 - noisy[flip_indices]
    return PreparedData(
        name=name,
        X_train=scaler.transform(X[train_ids]),
        y_train=noisy, y_train_clean=clean,
        X_val=scaler.transform(X[val_ids]), y_val=y[val_ids].copy(),
        X_test=scaler.transform(X[test_ids]), y_test=y[test_ids].copy(),
        train_ids=source_ids[train_ids], val_ids=source_ids[val_ids], test_ids=source_ids[test_ids],
        corruption_mask=flip_mask,
    )


def _boundary_flip_probabilities(X_train_scaled, y_train_clean):
    """Flip probabilities that are highest for points near the class boundary.

    Uses only training features and CLEAN training labels (this is part of
    generating the corrupted dataset, not of detecting it).
    """
    model = LogisticRegression(max_iter=5000)
    model.fit(X_train_scaled, y_train_clean)
    distance = np.abs(model.decision_function(X_train_scaled))
    tau = BOUNDARY_TEMPERATURE * np.median(distance)
    if not np.isfinite(tau) or tau <= 0:
        tau = 1.0
    weights = np.exp(-(distance - distance.min()) / tau)
    weights = np.maximum(weights, 1e-12)  # every point keeps a tiny chance
    return weights / weights.sum()
