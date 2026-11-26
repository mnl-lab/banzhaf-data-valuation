
"""Initial comparison of the three training-point scoring methods."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from project.datasets import prepare_dataset
from project.methods.banzhaf_knn import compute_banzhaf_knn
from project.methods.banzhaf_svm import compute_banzhaf_svm
from project.methods.svm_dual import compute_svm_dual_scores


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
        data.X_val, data.y_val,
        k=3,
    ),
    "SVM Banzhaf": compute_banzhaf_svm(
        data.X_train, data.y_train,
        data.X_val, data.y_val,
        n_samples=1000,
        C=1.0,
        kernel="linear",
        seed=42,
    ),
    "SVM alpha": compute_svm_dual_scores(
        data.X_train,
        data.y_train,
        C=1.0,
        kernel="linear",
    ),
}

n_corrupted = int(data.corruption_mask.sum())

print(f"\nTraining observations: {len(data.y_train)}")
print(f"Corrupted observations: {n_corrupted}\n")

for name, values in scores.items():
    # Low Banzhaf = suspicious; high alpha = candidate suspicious.
    suspiciousness = values if name == "SVM alpha" else -values

    ranking = np.argsort(-suspiciousness, kind="stable")
    flagged = ranking[:n_corrupted]

    hits = int(data.corruption_mask[flagged].sum())
    precision = hits / n_corrupted if n_corrupted else float("nan")

    print(f"{name}")
    print(f"  Precision@{n_corrupted}: {precision:.3f}")
    print(f"  Flagged indices: {flagged.tolist()}")
    print(f"  Corrupted among flagged: {hits}")
    print()
