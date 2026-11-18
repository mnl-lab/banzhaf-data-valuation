# Banzhaf-Based Data Valuation for Mislabeled Data Detection

Machine Learning research project comparing three approaches to identifying suspicious training examples:

1. **Banzhaf-kNN:** Exact data valuation for unweighted k-nearest neighbors using the dynamic-programming algorithm of Zhang et al. (2026).
2. **Banzhaf-SVM:** Estimated data valuation for support vector machines using the Maximum Sample Reuse approach of Wang and Jia (2023).
3. **SVM dual coefficients:** A computationally inexpensive baseline using the dual variables of an SVM.

## Research Objective

This project investigates whether different methods of assessing the importance of training examples identify the same potentially problematic data points.

The experimental study focuses on three questions:

- How accurately does each method detect deliberately corrupted training labels?
- To what extent do the three methods agree in their rankings of suspicious examples?
- Does removing or correcting flagged examples improve classification performance?

The project also evaluates the computational cost of each approach.

## Current Implementation Status

The initial Banzhaf-kNN component has been implemented using the authors' exact unweighted dynamic-programming algorithm.

**Milestone 1 verification:**
- Exact Banzhaf values successfully computed for 45 synthetic training examples.
- Execution time: 0.167 seconds in the reference WSL environment.
- Six project tests passed, including comparisons against exhaustive Banzhaf computation on small datasets.

The Banzhaf-SVM method, SVM dual-coefficient baseline, and complete comparative experimental pipeline are subsequent development milestones.

## Getting Started

### Prerequisites

- Python 3.12
- Git
- Bash-compatible terminal (Linux, WSL, or macOS)
- Dependencies specified in `requirements.txt`

### Installation

```bash
git clone https://github.com/mnl-lab/banzhaf-data-valuation.git
cd banzhaf-data-valuation

python3 -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements.txt
bash scripts/setup_upstream.sh
```

The upstream setup script retrieves the original Banzhaf-kNN implementation from the authors' GitHub repository and checks out a pinned revision for reproducibility.

### Run the Tests

```bash
python -m pytest tests/ -q
```

`python -m pytest -q` also runs only project tests by default; `pytest.ini` excludes the upstream test tree from automatic collection.

### Run the Initial Experiment

```bash
python scripts/smoke_test.py \
  --dataset synthetic \
  --train-size 45 \
  --val-size 15 \
  --test-size 20 \
  --seed 42 \
  --noise 0.0 \
  --k 3
```

This command calculates a Banzhaf value for every training example and saves the resulting scores as a CSV file in `results/`.

## Available Datasets

| Dataset | Description | Purpose |
|---|---|---|
| Synthetic | Binary classification with configurable sample splits | Algorithm verification and controlled experiments |
| Breast Cancer Wisconsin | Binary classification using 30 numerical features | Real-world classification benchmark |
| Digits 3 vs 8 | Binary subset of handwritten-digit images | Cross-domain validation and visual inspection |

All datasets use separate training, validation, and test partitions.

Feature normalization is fitted exclusively on training data. Controlled label corruption is restricted to the training split, while the original labels are retained for evaluation.

### Prepare Shared Datasets

Export once and share the `.npz` and `.json` pair so all three methods use identical arrays and training-row order:

```bash
python scripts/export_datasets.py --dataset synthetic --train-size 45 --val-size 15 --test-size 20 --seed 42 --noise 0.1 --output-dir data/prepared
python scripts/export_datasets.py --dataset breast_cancer --train-size 45 --val-size 15 --test-size 20 --seed 42 --noise 0.1 --output-dir data/prepared
python scripts/export_datasets.py --dataset digits38 --train-size 45 --val-size 15 --test-size 20 --seed 42 --noise 0.1 --output-dir data/prepared
```

Load archives with `np.load(path, allow_pickle=False)`. They include scaled features, noisy training labels, clean labels, original source IDs, and the corruption mask. Metadata records the dataset configuration, actual corruption count, feature count, software versions, and archive hash. Generated files in `data/prepared/` are ignored by Git.

These commands each flip **4 training labels**: the existing rule is `round(n_train * noise_rate)`, using Python's ties-to-even rounding. Splits are exact-sized, stratified, disjoint, and seeded. Synthetic generation stays fixed at 300 rows and 5 features; requesting larger splits raises an error. Digits source IDs refer to the full sklearn dataset before filtering (3 → 0, 8 → 1). Breast cancer keeps 0 = malignant, 1 = benign.

Use training and validation arrays for valuation and model selection. Reserve test arrays for final evaluation; clean training labels and the corruption mask are evaluation references. See [dataset preparation details](docs/datasets.md) for the full contract, export schema, and loading example.

### Example: Breast Cancer Dataset

```bash
python scripts/smoke_test.py \
  --dataset breast_cancer \
  --train-size 100 \
  --val-size 25 \
  --test-size 30 \
  --seed 42 \
  --noise 0.10 \
  --k 3
```

The same command supports the handwritten digits dataset by replacing `breast_cancer` with `digits38`.

## Interpreting Banzhaf Values

Each training example receives a Banzhaf value representing its average marginal contribution to a classifier's validation utility.

Lower values indicate lower average contributions and can be used to rank potentially problematic examples.

**A negative Banzhaf value does not necessarily indicate an incorrect label.** Correctly labeled but difficult examples may also reduce performance under certain training conditions.

## Reproducibility and Collaboration

All valuation methods must operate on identical dataset splits and preserve the original training-example order.

Every experiment should record its dataset, sample sizes, random seed, corruption rate, model configuration, and relevant software versions.

Contributions should be developed on separate Git branches and integrated through pull requests. Generated data, virtual environments, and third-party source copies should not be committed.

## References

- Zhang et al. (2026). [Efficient Banzhaf-Based Data Valuation for k-Nearest Neighbors Classification](https://arxiv.org/pdf/2605.21033).
- Wang and Jia (2023). [Data Banzhaf: A Robust Data Valuation Framework for Machine Learning](https://proceedings.mlr.press/v206/wang23e/wang23e.pdf).
- [Official Banzhaf-kNN implementation](https://github.com/Guangyi-Zhang/knn-banzhaf-code).
