
"""Preliminary comparison after filtering suspicious training points."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from project.datasets import prepare_dataset
from project.methods.banzhaf_knn import compute_banzhaf_knn
from project.methods.banzhaf_svm import compute_banzhaf_svm
from project.methods.svm_dual import compute_svm_dual_scores
from project.filtering import filter_training_data
from project.models import evaluate_models


data = prepare_dataset(
    name="synthetic",
    n_train=45,
    n_val=15,
    n_test=20,
    seed=42,
    noise_rate=0.1,
)

scores = {
    "KNN Banzhaf": compute_banzhaf_knn(
        data.X_train, data.y_train,
        data.X_val, data.y_val, k=3
    ),
    "SVM Banzhaf": compute_banzhaf_svm(
        data.X_train, data.y_train,
        data.X_val, data.y_val,
        n_samples=1000, C=1.0,
        kernel="linear", seed=42
    ),
    "SVM alpha": compute_svm_dual_scores(
        data.X_train, data.y_train,
        C=1.0, kernel="linear"
    ),
}

n_remove = int(data.corruption_mask.sum())
results = {}

# Original noisy training data
results["Noisy baseline"] = evaluate_models(
    data.X_train, data.y_train,
    data.X_test, data.y_test
)

# Original clean training labels: reference only
results["Clean reference"] = evaluate_models(
    data.X_train, data.y_train_clean,
    data.X_test, data.y_test
)

# Random removal baseline
rng = np.random.default_rng(42)
random_removed = rng.choice(
    len(data.y_train), n_remove, replace=False
)
keep = np.ones(len(data.y_train), dtype=bool)
keep[random_removed] = False

results["Random removal"] = evaluate_models(
    data.X_train[keep], data.y_train[keep],
    data.X_test, data.y_test
)

# Oracle removal baseline: remove known corrupted labels
oracle_keep = ~data.corruption_mask

results["Oracle removal"] = evaluate_models(
    data.X_train[oracle_keep],
    data.y_train[oracle_keep],
    data.X_test, data.y_test
)

# Filter using each scoring method
for name, values in scores.items():
    X_filtered, y_filtered, removed = filter_training_data(
        data.X_train,
        data.y_train,
        values,
        n_remove=n_remove,
        ascending=(name != "SVM alpha"),
    )

    results[name] = evaluate_models(
        X_filtered, y_filtered,
        data.X_test, data.y_test
    )

# Display results
print("\nFINAL CLASSIFICATION COMPARISON\n")

print(
    f"{'Training strategy':<22}"
    f"{'KNN Accuracy':>15}"
    f"{'SVM Accuracy':>15}"
)

print("-" * 52)

for name, metrics in results.items():
    print(
        f"{name:<22}"
        f"{metrics['KNN']['accuracy']:>15.3f}"
        f"{metrics['SVM']['accuracy']:>15.3f}"
    )
