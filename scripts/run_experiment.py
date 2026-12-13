
"""Run reproducible comparisons of three data-valuation methods.

Run from repository root:
    python scripts/run_experiment.py --dataset synthetic
"""

import argparse
import csv
import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from project.datasets import prepare_dataset
from project.methods.banzhaf_knn import compute_banzhaf_knn
from project.methods.banzhaf_svm import compute_banzhaf_svm
from project.methods.svm_dual import (
    compute_svm_dual_scores,
    compute_svm_margin_scores,
    compute_svm_alpha_tiebroken,
)
from project.filtering import filter_training_data
from project.models import evaluate_models
from project.metrics import evaluate_detection, evaluate_agreement


def save_csv(path, rows):
    """Save a list of dictionaries as a CSV file."""
    if not rows:
        return

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        choices=["synthetic", "moons", "breast_cancer", "digits38"],
        default="synthetic",
    )
    parser.add_argument("--train-size", type=int, default=45)
    parser.add_argument("--val-size", type=int, default=15)
    parser.add_argument("--test-size", type=int, default=20)

    parser.add_argument(
        "--noise-rates",
        type=float,
        nargs="+",
        default=[0.1],
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42],
    )

    parser.add_argument("--removal-rate", type=float, default=0.1)
    parser.add_argument("--knn-k", type=int, default=3)
    parser.add_argument("--svm-C", type=float, default=1.0)
    parser.add_argument(
        "--svm-kernel",
        choices=["linear", "rbf"],
        default="linear",
    )
    parser.add_argument("--msr-samples", type=int, default=1000)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "experiments",
    )

    args = parser.parse_args()

    # Validate experiment parameters before running models.
    if not np.isfinite(args.removal_rate) or not 0 < args.removal_rate < 1:
        parser.error("removal-rate must be between 0 and 1")

    if any(not np.isfinite(r) or not 0 <= r <= 1
           for r in args.noise_rates):
        parser.error("noise rates must be between 0 and 1")

    if args.knn_k < 1:
        parser.error("knn-k must be positive")

    detection_rows = []
    agreement_rows = []
    classification_rows = []
    score_rows = []

    for noise in args.noise_rates:
        for seed in args.seeds:
            print(
                f"\nDataset={args.dataset} | "
                f"noise={noise:.2f} | seed={seed}"
            )

            data = prepare_dataset(
                name=args.dataset,
                n_train=args.train_size,
                n_val=args.val_size,
                n_test=args.test_size,
                seed=seed,
                noise_rate=noise,
            )

            n = len(data.y_train)

            # Fixed removal budget; does not use corruption_mask.
            n_remove = int(round(n * args.removal_rate))
            if not 1 <= n_remove < n:
                raise ValueError(
                    "Removal budget must remove at least 1 point "
                    "and leave at least 1 point"
                )

            # Keep downstream KNN feasible.
            if args.knn_k > n - n_remove:
                raise ValueError("knn-k exceeds remaining training size")

            # Compute all three scores on the same data.
            methods = {}

            start = time.perf_counter()
            knn_values = compute_banzhaf_knn(
                data.X_train,
                data.y_train,
                data.X_val,
                data.y_val,
                k=args.knn_k,
            )
            methods["KNN Banzhaf"] = {
                "scores": -knn_values,
                "runtime": time.perf_counter() - start,
            }

            start = time.perf_counter()
            svm_values = compute_banzhaf_svm(
                data.X_train,
                data.y_train,
                data.X_val,
                data.y_val,
                n_samples=args.msr_samples,
                C=args.svm_C,
                kernel=args.svm_kernel,
                seed=seed,
            )
            methods["SVM Banzhaf"] = {
                "scores": -svm_values,
                "runtime": time.perf_counter() - start,
            }

            start = time.perf_counter()
            alpha_values = compute_svm_dual_scores(
                data.X_train,
                data.y_train,
                C=args.svm_C,
                kernel=args.svm_kernel,
            )
            methods["SVM alpha"] = {
                "scores": alpha_values,
                "runtime": time.perf_counter() - start,
            }

            start = time.perf_counter()
            alpha_tb_values = compute_svm_alpha_tiebroken(
                data.X_train,
                data.y_train,
                C=args.svm_C,
                kernel=args.svm_kernel,
            )
            methods["SVM alpha (tie-broken)"] = {
                "scores": alpha_tb_values,
                "runtime": time.perf_counter() - start,
            }

            start = time.perf_counter()
            margin_values = compute_svm_margin_scores(
                data.X_train,
                data.y_train,
                C=args.svm_C,
                kernel=args.svm_kernel,
            )
            methods["SVM margin"] = {
                # Small margin = suspicious, so negate (higher = suspicious).
                "scores": -margin_values,
                "runtime": time.perf_counter() - start,
            }

            common = {
                "dataset": args.dataset,
                "noise_rate": noise,
                "seed": seed,
                "n_train": n,
                "n_corrupted": int(data.corruption_mask.sum()),
                "n_remove": n_remove,
            }

            # 1. Evaluate mislabel detection.
            for name, result in methods.items():
                scores = result["scores"]

                metrics = evaluate_detection(
                    data.corruption_mask,
                    scores,
                    k=n_remove,
                )

                detection_rows.append({
                    **common,
                    "method": name,
                    **metrics,
                    "runtime_seconds": result["runtime"],
                })

                # Save all observation scores for later analysis.
                for i, value in enumerate(scores):
                    score_rows.append({
                        **common,
                        "method": name,
                        "train_index": i,
                        "source_id": int(data.train_ids[i]),
                        "is_corrupted": int(data.corruption_mask[i]),
                        "suspiciousness": float(value),
                    })

                print(
                    f"  {name}: AP={metrics['average_precision']:.3f}, "
                    f"P@{n_remove}={metrics['precision_at_k']:.3f}, "
                    f"time={result['runtime']:.2f}s"
                )

            # 2. Compare the three rankings.
            for name_a, name_b in combinations(methods, 2):
                metrics = evaluate_agreement(
                    methods[name_a]["scores"],
                    methods[name_b]["scores"],
                    k=n_remove,
                )

                agreement_rows.append({
                    **common,
                    "method_a": name_a,
                    "method_b": name_b,
                    **metrics,
                })

            # 3. Evaluate downstream classifiers.
            strategies = {
                "Noisy baseline": (
                    data.X_train,
                    data.y_train,
                ),
                "Clean reference": (
                    data.X_train,
                    data.y_train_clean,
                ),
            }

            # Random-removal baseline.
            rng = np.random.default_rng(seed + 5000)
            random_removed = rng.choice(
                n,
                size=n_remove,
                replace=False,
            )
            random_keep = np.ones(n, dtype=bool)
            random_keep[random_removed] = False

            strategies["Random removal"] = (
                data.X_train[random_keep],
                data.y_train[random_keep],
            )

            # Oracle-budget removal: diagnostic reference only.
            # Remove exactly n_remove points, prioritizing known
            # corrupted labels, then clean points if necessary.
            corrupted_idx = np.flatnonzero(data.corruption_mask)
            clean_idx = np.flatnonzero(~data.corruption_mask)

            rng = np.random.default_rng(seed + 6000)
            oracle_removed = list(
                rng.choice(
                    corrupted_idx,
                    size=min(n_remove, len(corrupted_idx)),
                    replace=False,
                )
            )

            if len(oracle_removed) < n_remove:
                extra = rng.choice(
                    clean_idx,
                    size=n_remove - len(oracle_removed),
                    replace=False,
                )
                oracle_removed.extend(extra.tolist())

            oracle_keep = np.ones(n, dtype=bool)
            oracle_keep[oracle_removed] = False

            strategies["Oracle removal"] = (
                data.X_train[oracle_keep],
                data.y_train[oracle_keep],
            )

            for name, result in methods.items():
                # Every score is already oriented so higher = suspicious.
                X_filtered, y_filtered, removed = filter_training_data(
                    data.X_train,
                    data.y_train,
                    result["scores"],
                    n_remove=n_remove,
                    ascending=False,
                )
                strategies[name] = (X_filtered, y_filtered)

            for strategy, (X_fit, y_fit) in strategies.items():
                # Very aggressive filtering can leave one class.
                if len(np.unique(y_fit)) < 2:
                    print(
                        f"  Skipping {strategy}: only one class remains"
                    )
                    continue

                metrics = evaluate_models(
                    X_fit,
                    y_fit,
                    data.X_test,
                    data.y_test,
                    knn_k=args.knn_k,
                    svm_C=args.svm_C,
                    svm_kernel=args.svm_kernel,
                    random_state=seed,
                )

                for model_name, values in metrics.items():
                    classification_rows.append({
                        **common,
                        "strategy": strategy,
                        "model": model_name,
                        **values,
                    })

    # Write all results after completing the experiments.
    args.output_dir.mkdir(parents=True, exist_ok=True)

    save_csv(args.output_dir / "detection.csv", detection_rows)
    save_csv(args.output_dir / "agreement.csv", agreement_rows)
    save_csv(args.output_dir / "classification.csv", classification_rows)
    save_csv(args.output_dir / "scores.csv", score_rows)

    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }

    (args.output_dir / "config.json").write_text(
        json.dumps(config, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nExperiments completed.")
    print(f"Results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
