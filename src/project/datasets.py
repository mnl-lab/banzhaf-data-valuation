"""Reproducible binary benchmarks with fixed disjoint splits and optional label flips."""
from dataclasses import dataclass
import numpy as np
from sklearn.datasets import make_classification, load_breast_cancer, load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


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
    elif name == "breast_cancer":
        X, y = load_breast_cancer(return_X_y=True)
    elif name == "digits38":
        X, y = load_digits(return_X_y=True)
        keep = (y == 3) | (y == 8)
        X, y = X[keep], (y[keep] == 8).astype(int)
    else:
        raise ValueError(f"Unknown dataset {name!r}; choose synthetic, breast_cancer, digits38")
    return np.asarray(X, dtype=float), np.asarray(y, dtype=int)


def prepare_dataset(
    name="synthetic", n_train=45, n_val=15, n_test=20,
    seed=42, noise_rate=0.0,
) -> PreparedData:
    """Create exact-sized, stratified, disjoint splits; scale using train data only."""
    if not 0 <= noise_rate <= 1:
        raise ValueError("noise_rate must be in [0, 1]")
    if min(n_train, n_val, n_test) < 2:
        raise ValueError("Need at least two examples per split")
    X, y = _raw_dataset(name, seed)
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
        flip_indices = np.random.default_rng(seed + 1000).choice(
            n_train, size=n_flip, replace=False,
        )
        flip_mask[flip_indices] = True
        noisy[flip_indices] = 1 - noisy[flip_indices]
    return PreparedData(
        name=name,
        X_train=scaler.transform(X[train_ids]),
        y_train=noisy, y_train_clean=clean,
        X_val=scaler.transform(X[val_ids]), y_val=y[val_ids].copy(),
        X_test=scaler.transform(X[test_ids]), y_test=y[test_ids].copy(),
        train_ids=train_ids, val_ids=val_ids, test_ids=test_ids,
        corruption_mask=flip_mask,
    )
