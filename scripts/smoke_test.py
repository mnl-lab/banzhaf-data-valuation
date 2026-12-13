"""Milestone 1: compute exact unweighted Banzhaf-kNN on reproducible datasets."""
import argparse
import csv
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from project.datasets import prepare_dataset
from project.methods.banzhaf_knn import compute_banzhaf_knn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="synthetic", choices=["synthetic", "moons", "breast_cancer", "digits38"])
    parser.add_argument("--train-size", type=int, default=45)
    parser.add_argument("--val-size", type=int, default=15)
    parser.add_argument("--test-size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()

    data = prepare_dataset(
        args.dataset, args.train_size, args.val_size, args.test_size,
        args.seed, args.noise,
    )
    start = time.perf_counter()
    scores = compute_banzhaf_knn(data.X_train, data.y_train, data.X_val, data.y_val, k=args.k)
    elapsed = time.perf_counter() - start
    flagged = scores.argsort()[:min(5, len(scores))]

    print(f"Dataset: {args.dataset} | train={len(data.y_train)} val={len(data.y_val)} test={len(data.y_test)}")
    print(f"Labels intentionally flipped: {data.corruption_mask.sum()}")
    print(f"Banzhaf scores: {scores.shape}; min={scores.min():.6g}; max={scores.max():.6g}")
    print(f"Runtime: {elapsed:.3f} s")
    print("Five lowest-scoring rows (training index, score, corrupted?):")
    for i in flagged:
        print(f"  {i:>3}  {scores[i]:+.8f}  {bool(data.corruption_mask[i])}")

    outdir = ROOT / "results"
    outdir.mkdir(exist_ok=True)
    outpath = outdir / f"knn_{args.dataset}_seed{args.seed}_noise{args.noise:g}_k{args.k}.csv"
    with outpath.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["train_index", "source_dataset_index", "label_noisy", "label_original", "is_corrupted", "banzhaf_knn"])
        for i, score in enumerate(scores):
            writer.writerow([i, data.train_ids[i], data.y_train[i], data.y_train_clean[i], int(data.corruption_mask[i]), float(score)])
    print("Scores saved:", outpath)


if __name__ == "__main__":
    main()
