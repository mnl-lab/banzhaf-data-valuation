# Banzhaf-Based Data Valuation: k-NN vs SVM

Research project comparing **exact Banzhaf-kNN**, **estimated Banzhaf-SVM**, and **SVM dual coefficients** for detecting intentionally corrupted training labels.

## Milestone 1 (Person A): Banzhaf-kNN smoke test

The first task is to calculate one Banzhaf value for every training sample, based on the authors' exact unweighted k-NN dynamic programming algorithm.

**Paper:** [Efficient Banzhaf-Based Data Valuation for k-NN Classification](https://arxiv.org/pdf/2605.21033)  
**Authors' code:** [Guangyi-Zhang/knn-banzhaf-code](https://github.com/Guangyi-Zhang/knn-banzhaf-code)

The upstream revision is pinned at `4adce8167e80c2e0bbb624c90fa52012f8544ac3` for reproducibility. It is not redistributed in this starter repository.

### Environment (Linux/WSL/macOS)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash scripts/setup_upstream.sh
python scripts/smoke_test.py --dataset synthetic --train-size 45 --val-size 15 --test-size 20 --k 3
python -m pytest -q
```

Windows PowerShell: activate using `.venv\Scripts\Activate.ps1`. Then run the `git clone` and `git checkout` commands from `scripts/setup_upstream.sh` manually if Bash is unavailable.

**No dataset downloading is required.** All selected datasets are shipped with `scikit-learn`.

### Choose a dataset

```bash
python scripts/smoke_test.py --dataset synthetic --noise 0.0
python scripts/smoke_test.py --dataset breast_cancer --noise 0.10
python scripts/smoke_test.py --dataset digits38 --noise 0.10
```

Each run prints shape, score range and low-valued examples, and writes a per-example CSV under `results/` (ignored by Git). The input bundles preserve clean training labels and the actual corrupted indices, but the algorithm only sees noisy training labels.

### Meaning of the scores

- Training example with index `i` receives score `beta[i]` in the **same original training order**.
- Banzhaf value is the mean hard-label validation-utility change when example `i` is included versus excluded over all training coalitions.
- Low scores are candidates for investigation; a negative score is **not proof of mislabeling**.
- Validation examples are used for valuation; test data is untouched for final performance evaluation.
- Empty coalition and equal-vote cases have utility 0, matching the upstream implementation.

### Planned integration interface

```python
from project.methods.banzhaf_knn import compute_banzhaf_knn
scores = compute_banzhaf_knn(X_train, y_train, X_val, y_val, k=3)
assert scores.shape == (len(y_train),)
```

### Repository structure

```
src/project/datasets.py                # Deterministic datasets, splits, preprocessing, label noise
src/project/methods/banzhaf_knn.py     # Validated upstream wrapper
scripts/setup_upstream.sh              # Clone + pin official code
scripts/smoke_test.py                 # First experiment and CSV output
tests/test_datasets.py                # Data/split sanity tests
tests/test_banzhaf_knn.py             # Exhaustive comparison, requires upstream
```

### Team collaboration

Do not change dataset splits independently for each method. Everyone uses the same `PreparedData` bundle, index order, scaling and corrupted labels. All methods should return one score per training example. Use short-lived branches and PRs; record environment, dataset, seed, and hyperparameters with results.

### Sources

- Wang & Jia (2023), [Data Banzhaf: A Robust Data Valuation Framework for Machine Learning](https://proceedings.mlr.press/v206/wang23e/wang23e.pdf)
- Zhang et al. (2026), [Efficient Banzhaf-Based Data Valuation for k-NN Classification](https://arxiv.org/pdf/2605.21033)
- [Scikit-learn Breast Cancer dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html)
- [Scikit-learn Digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)
