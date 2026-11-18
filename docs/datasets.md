# Dataset decision record

We use deterministic binary datasets for exact Banzhaf-kNN and Banzhaf-SVM comparisons. All feature arrays are numerical; standardization is fitted on training data only.

1. **Synthetic (`make_classification`)**: 300 samples, 5 numerical features, two classes, no built-in label flips. First smoke test: 45/15/20 train/validation/test, k=3, seed 42. Artificial training-label noise is applied after splitting.
2. **Breast Cancer Wisconsin Diagnostic (`load_breast_cancer`)**: 569 samples, 30 numerical features, two classes. Useful real-world benchmark, not an actual medical label-audit tool. [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html).
3. **Digits 3 vs 8 (`load_digits`)**: 357 rows from the 1,797-sample, 10-class handwritten-digit dataset, 64 pixel features. Digit 3 is encoded as 0 and digit 8 as 1. [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html).

Breast cancer retains sklearn's encoding: 0 = malignant, 1 = benign. Synthetic labels are already 0/1. For every dataset, IDs are zero-based original sklearn row numbers. Digits IDs index the full 1,797-row source, before filtering; they are not positions within the binary subset.

## Preparation contract

`prepare_dataset(name="synthetic", n_train=45, n_val=15, n_test=20, seed=42, noise_rate=0.0)` returns `PreparedData` without changing the scoring API. Sizes must be integers of at least 2, and their sum must not exceed the source size. Noise must be finite and in [0, 1]; seeds must be integers in [0, 2**32 - 3] so the split seed offsets remain valid. Invalid configurations raise `ValueError`.

The source is fixed before splitting. In particular, synthetic generation always uses **300 rows**, 5 features, 3 informative features, 0 redundant features, 2 classes, `class_sep=1.5`, `flip_y=0.0`, and `random_state=seed`. Requesting more than 300 rows raises an error; it never silently generates a different baseline dataset. Other `make_classification` settings retain sklearn defaults, so record the software version.

Test rows are selected first with `seed`, training rows from the remainder with `seed + 1`, and validation rows from the remaining pool with `seed + 2`. Splits are stratified, exact-sized, and disjoint; unused rows are discarded. When validation leaves a single unused row, or the pool has only one row of a class, choose seeded rows using the nearest feasible proportional class counts while retaining both validation classes. sklearn otherwise requires the unused complement to be stratifiable too. Class counts approximate source proportions subject to integer rounding. `StandardScaler` is fitted only on clean training features, then applied to all three splits.

Exactly **`round(n_train * noise_rate)`** distinct training labels are flipped with `1 - y`, using NumPy's generator seeded with `seed + 1000`. Python rounds ties to even: 45 training rows at 0.10 noise give **4** flips (4.5 rounds to 4), while 0.30 gives **14** flips (13.5 rounds to 14). This preserves the original baseline rule. Realized noise can differ from the requested fraction; every export records both the count and realized rate. Rates 0 and 1 corrupt none and all of the training labels, respectively. Validation and test labels stay clean. `y_train_clean` and the Boolean `corruption_mask` are retained only for evaluation.

## Export once, share across methods

Run from the repository root after installing `requirements.txt`:

```bash
python scripts/export_datasets.py --dataset synthetic --train-size 45 --val-size 15 --test-size 20 --seed 42 --noise 0.1 --output-dir data/prepared
python scripts/export_datasets.py --dataset breast_cancer --train-size 45 --val-size 15 --test-size 20 --seed 42 --noise 0.1 --output-dir data/prepared
python scripts/export_datasets.py --dataset digits38 --train-size 45 --val-size 15 --test-size 20 --seed 42 --noise 0.1 --output-dir data/prepared
```

Each command writes a compressed `.npz` and accompanying `.json`, named with the dataset, split sizes, seed, and noise. Repeating a configuration in the same output directory overwrites that pair. Each command above corrupts **4 labels**. The JSON contains source-generation settings, label encoding, split configuration, feature count, actual corruption count/rate, preprocessing and ID conventions, array shapes/dtypes, Python/NumPy/SciPy/scikit-learn versions, and the archive SHA-256 hash.

The archive contains `X_train`, `y_train`, `y_train_clean`, `X_val`, `y_val`, `X_test`, `y_test`, `train_ids`, `val_ids`, `test_ids`, and `corruption_mask`. Share the archive and metadata together rather than regenerating splits on each teammate's machine. Regeneration across different dependency versions is not guaranteed to produce identical arrays; loading the shared archive preserves the saved values.

```python
import numpy as np
from project.methods.banzhaf_knn import compute_banzhaf_knn

with np.load("data/prepared/synthetic_train45_val15_test20_seed42_noise0.1.npz",
             allow_pickle=False) as data:
    scores = compute_banzhaf_knn(
        data["X_train"], data["y_train"], data["X_val"], data["y_val"], k=3
    )
```

The Python example assumes `src` is on the import path, as in the project scripts/tests. Exporting requires no upstream kNN installation. Use test arrays only for final evaluation after valuation, hyperparameter selection, and label-cleaning decisions are complete. The archive exposes test arrays for that final evaluation; callers must enforce this separation. Keep generated archives, metadata, and experimental outputs out of Git: `data/prepared/` and `results/` are ignored, while source code and configuration documentation remain tracked.

## Shared experiment rules

- Create a clean, held-out final test set **before** any label corruption.
- Use the **same** train/validation/test indices and noisy training labels across all three methods.
- The utility-based methods use validation labels to compute contributions, but never access test labels.
- Keep true labels and a corruption mask for evaluation only; do not feed them into the methods.
- Record random seed, number of examples, noise fraction, k, distance metric, and software environment.
- Larger final experiments require cross-seed evaluation; one small demonstration alone cannot support broad comparative claims.
