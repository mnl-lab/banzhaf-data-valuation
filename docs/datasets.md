# Dataset decision record

We use deterministic binary datasets for exact Banzhaf-kNN and Banzhaf-SVM comparisons. All feature arrays are numerical; standardization is fitted on training data only.

1. **Synthetic (`make_classification`)**: 300 samples, 5 numerical features, two classes, no built-in label flips. First smoke test: 45/15/20 train/validation/test, k=3, seed 42. Artificial training-label noise is applied after splitting.
2. **Breast Cancer Wisconsin Diagnostic (`load_breast_cancer`)**: 569 samples, 30 numerical features, two classes. Useful real-world benchmark, not an actual medical label-audit tool. [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html).
3. **Digits 3 vs 8 (`load_digits`)**: binary subset of the 1,797-sample, 10-class handwritten-digit dataset, 64 pixel features. Visually interpretable false positives. [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html).

## Shared experiment rules

- Create a clean, held-out final test set **before** any label corruption.
- Use the **same** train/validation/test indices and noisy training labels across all three methods.
- The utility-based methods use validation labels to compute contributions, but never access test labels.
- Keep true labels and a corruption mask for evaluation only; do not feed them into the methods.
- Record random seed, number of examples, noise fraction, k, distance metric, and software environment.
- Larger final experiments require cross-seed evaluation; one small demonstration alone cannot support broad comparative claims.
