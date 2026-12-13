"""Exact k-NN Banzhaf robustness study. Run with --mode pilot or --mode full."""

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
from collections import defaultdict
from importlib.metadata import version
from itertools import product
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from project.datasets import prepare_dataset
from project.filtering import filter_training_data
from project.methods.banzhaf_knn import compute_banzhaf_knn
from project.metrics import evaluate_detection
from project.models import evaluate_models


DATASETS = ("synthetic", "breast_cancer", "digits38")
FULL = dict(seeds=(42, 43, 44, 45, 46), noise_rates=(.05, .10, .20),
            valuation_ks=(1, 3, 5, 7), budgets=(.05, .10, .20))
PILOT = dict(seeds=(42,), noise_rates=(.20,), valuation_ks=(1, 5), budgets=(.05, .10))
SPLIT = dict(n_train=180, n_val=60, n_test=60)
DOWNSTREAM_K = 5
KEY = ("dataset", "noise_rate", "valuation_k", "removal_rate")
DETECTION = ("average_precision", "precision_at_k", "recall_at_k",
             "mislabeled_removed", "correctly_labeled_removed", "valuation_seconds")
DOWNSTREAM = ("mislabeled_removed", "correctly_labeled_removed", "knn_accuracy",
              "svm_accuracy", "knn_gain_vs_noisy", "svm_gain_vs_noisy")


def reference_removals(mask, size, seed):
    """Use the shared runner's equal-budget random and corruption-first oracle draws."""
    random = np.random.default_rng(seed + 5000).choice(len(mask), size, replace=False)
    rng = np.random.default_rng(seed + 6000)
    corrupted = np.flatnonzero(mask)
    oracle = rng.choice(corrupted, min(size, len(corrupted)), replace=False)
    if len(oracle) < size:
        extra = rng.choice(np.flatnonzero(~mask), size - len(oracle), replace=False)
        oracle = np.concatenate((oracle, extra))
    return {"random": random, "oracle": oracle}


def accuracies(data, X, y):
    scores = evaluate_models(X, y, data.X_test, data.y_test, knn_k=DOWNSTREAM_K,
                             svm_C=1.0, svm_kernel="linear")
    return scores["KNN"]["accuracy"], scores["SVM"]["accuracy"]


def split_rows(dataset, noise, seed, valuation_ks, budgets):
    data = prepare_dataset(name=dataset, **SPLIT, seed=seed, noise_rate=noise)
    n = len(data.y_train)
    mask = data.corruption_mask
    noisy = accuracies(data, data.X_train, data.y_train)
    budgets_by_rate = {rate: round(n * rate) for rate in budgets}
    references = {}
    for rate, count in budgets_by_rate.items():
        strategies = {"noisy": (0, 0, noisy)}
        for name, removed in reference_removals(mask, count, seed).items():
            keep = np.ones(n, dtype=bool)
            keep[removed] = False
            accuracy = accuracies(data, data.X_train[keep], data.y_train[keep])
            strategies[name] = (count, int(mask[removed].sum()), accuracy)
        references[rate] = strategies

    detection_rows, downstream_rows = [], []
    for k in valuation_ks:
        start = perf_counter()
        values = compute_banzhaf_knn(data.X_train, data.y_train, data.X_val, data.y_val, k=k)
        seconds = perf_counter() - start
        for rate, count in budgets_by_rate.items():
            key = dict(dataset=dataset, noise_rate=noise, valuation_k=k, removal_rate=rate,
                       seed=seed, n_corrupted=int(mask.sum()), budget_points=count)
            detection = evaluate_detection(mask, -values, k=count)
            X, y, removed = filter_training_data(data.X_train, data.y_train, values, count)
            hits = int(mask[removed].sum())
            if hits != detection["true_positives_at_k"]:
                raise RuntimeError("Detection and filtering selected inconsistent points")
            detection_rows.append({
                **key, **{field: detection[field] for field in DETECTION[:3]},
                "mislabeled_removed": hits, "correctly_labeled_removed": count - hits,
                "valuation_seconds": seconds,
            })
            strategies = {**references[rate], "banzhaf": (count, hits, accuracies(data, X, y))}
            for name, (n_removed, corrupted, (knn, svm)) in strategies.items():
                downstream_rows.append({
                    **key, "strategy": name, "mislabeled_removed": corrupted,
                    "correctly_labeled_removed": n_removed - corrupted,
                    "knn_accuracy": knn, "svm_accuracy": svm,
                    "knn_gain_vs_noisy": knn - noisy[0], "svm_gain_vs_noisy": svm - noisy[1],
                })
    return detection_rows, downstream_rows


def summarize(rows, keys, fields, seeds):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    summaries = []
    for key, group in sorted(groups.items()):
        if sorted(row["seed"] for row in group) != sorted(seeds):
            raise ValueError(f"Incomplete or repeated seeds for {key}")
        summary = {**dict(zip(keys, key)), "seed_count": len(group)}
        for field in fields:
            values = [row[field] for row in group]
            summary[field + "_mean"] = mean(values)
            summary[field + "_sd"] = stdev(values) if len(values) > 1 else None
        summaries.append(summary)
    return summaries


def write_rows(file, rows):
    writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
    if file.tell() == 0:
        writer.writeheader()
    writer.writerows(rows)
    file.flush()


def run(mode, out):
    grid = PILOT if mode == "pilot" else FULL
    out.mkdir(parents=True, exist_ok=False)
    metadata = {
        "mode": mode, "datasets": DATASETS, **grid, **SPLIT, "downstream_k": DOWNSTREAM_K,
        "svm_C": 1.0, "svm_kernel": "linear", "distance_metric": "l2",
        "python": platform.python_version(), "platform": platform.platform(),
        "versions": {pkg: version(pkg) for pkg in ("numpy", "scipy", "scikit-learn")},
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    for field, repo in (("project_head", ROOT), ("upstream_head", ROOT / "third_party/knn-banzhaf-code")):
        metadata[field] = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                                  text=True).strip()
    (out / "config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    detections, downstream = [], []
    with (out / "detection_by_seed.csv").open("x", newline="") as det_file, (
        out / "downstream_by_seed.csv"
    ).open("x", newline="") as model_file:
        for dataset, noise, seed in product(DATASETS, grid["noise_rates"], grid["seeds"]):
            det, models = split_rows(dataset, noise, seed, grid["valuation_ks"], grid["budgets"])
            write_rows(det_file, det)
            write_rows(model_file, models)
            detections.extend(det)
            downstream.extend(models)
            print(f"{dataset}, noise={noise:.0%}, seed={seed}: saved {len(det)} configurations", flush=True)

    for filename, rows, keys, fields in (
        ("detection_summary.csv", detections, KEY, DETECTION),
        ("downstream_summary.csv", downstream, (*KEY, "strategy"), DOWNSTREAM),
    ):
        with (out / filename).open("x", newline="") as file:
            write_rows(file, summarize(rows, keys, fields, grid["seeds"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("pilot", "full"), required=True)
    parser.add_argument("--output-dir", type=Path, help="New directory for this run")
    args = parser.parse_args()
    directory = args.output_dir or ROOT / "experiments" / "knn_generalization" / args.mode
    if directory.exists():
        parser.error(f"{directory} already exists. Supply a new --output-dir.")
    run(args.mode, directory)
