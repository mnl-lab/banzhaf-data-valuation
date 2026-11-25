"""Milestone 3: measure MSR convergence against exact SVM-Banzhaf.

Run from repository root:
    python scripts/study_msr_convergence.py

Optional chart dependency: matplotlib.
"""

from itertools import product
from pathlib import Path
import csv
import sys
import time

import numpy as np
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from project.methods.banzhaf_svm import compute_banzhaf_svm

# Same six-observation problem as tests/test_banzhaf_svm.py.
X_train = np.array([
    [-2.0, 0.0], [-1.0, -1.0], [0.4, 0.3],
    [0.5, -0.4], [1.2, 0.9], [2.0, -0.8],
])
y_train = np.array([0, 0, 0, 1, 1, 1])
X_val = np.array([
    [-1.5, -0.4], [-0.2, 0.1], [0.8, -0.2],
    [1.5, 0.5], [-0.9, 1.5],
])
y_val = np.array([0, 0, 1, 1, 0])

BUDGETS = [50, 100, 250, 500, 1000, 2000]
SEEDS = [11, 23, 37, 51, 71]


def exact_banzhaf():
    """Independent brute-force reference using the original Banzhaf formula."""
    n = len(y_train)
    coalitions = list(product((False, True), repeat=n))
    utilities = {}

    for coalition in coalitions:
        mask = np.array(coalition, dtype=bool)
        labels = y_train[mask]
        if np.unique(labels).size < 2:
            utilities[coalition] = 0.0
        else:
            model = SVC(kernel="linear", C=1.0)
            model.fit(X_train[mask], labels)
            utilities[coalition] = float(
                np.mean(model.predict(X_val) == y_val)
            )

    exact = np.zeros(n)
    for i in range(n):
        for coalition in coalitions:
            if coalition[i]:
                continue
            with_i = list(coalition)
            with_i[i] = True
            exact[i] += utilities[tuple(with_i)] - utilities[coalition]
    return exact / (2 ** (n - 1))


def main():
    exact = exact_banzhaf()
    print("Exact Banzhaf values:", np.round(exact, 6))

    rows = []
    for budget in BUDGETS:
        for seed in SEEDS:
            start = time.perf_counter()
            estimated = compute_banzhaf_svm(
                X_train, y_train, X_val, y_val,
                n_samples=budget, C=1.0, kernel="linear", seed=seed,
            )
            elapsed = time.perf_counter() - start
            errors = np.abs(estimated - exact)
            rows.append({
                "n_samples": budget,
                "seed": seed,
                "mae": float(errors.mean()),
                "max_error": float(errors.max()),
                "seconds": elapsed,
            })

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    csv_path = out_dir / "svm_msr_convergence.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\n   B | Mean MAE | SD of MAE | Mean max error")
    print("-" * 47)
    mean_maes = []
    mean_max_errors = []
    for budget in BUDGETS:
        current = [r for r in rows if r["n_samples"] == budget]
        maes = np.array([r["mae"] for r in current])
        max_errors = np.array([r["max_error"] for r in current])
        mean_maes.append(maes.mean())
        mean_max_errors.append(max_errors.mean())
        print(f"{budget:4d} | {maes.mean():8.5f} | "
              f"{maes.std(ddof=1):9.5f} | {max_errors.mean():14.5f}")

    print(f"\nCSV saved to {csv_path}")

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("For a plot, install matplotlib: python -m pip install matplotlib")
        return

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(BUDGETS, mean_maes, marker="o", label="Mean absolute error")
    ax.plot(BUDGETS, mean_max_errors, marker="s", label="Mean maximum error")
    ax.set(xlabel="Number of sampled coalitions (B)",
           ylabel="Absolute Banzhaf estimation error",
           title="SVM-Banzhaf: MSR convergence (5 sampling seeds)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    plot_path = out_dir / "svm_msr_convergence.png"
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)
    print(f"Plot saved to {plot_path}")


if __name__ == "__main__":
    main()

