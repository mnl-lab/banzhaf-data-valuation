"""Milestone 4: run SVM-Banzhaf and export reproducible, row-aligned scores.

Use --prepared-npz for the exact shared arrays exported by export_datasets.py.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from project.datasets import prepare_dataset
from project.methods.banzhaf_svm import compute_banzhaf_svm


def load_data(args):
    """Load exported shared arrays or generate a repository-standard split."""
    if args.prepared_npz is None:
        data = prepare_dataset(
            args.dataset, args.train_size, args.val_size, args.test_size,
            args.seed, args.noise,
        )
        stem = (
            f"{args.dataset}_train{args.train_size}_val{args.val_size}"
            f"_test{args.test_size}_seed{args.seed}_noise{args.noise:g}"
        )
        source = {"type": "generated", "dataset": args.dataset,
                  "dataset_seed": args.seed, "requested_noise": args.noise}
        return data, stem, source

    path = args.prepared_npz
    metadata_path = path.with_suffix(".json")
    if not metadata_path.is_file():
        raise FileNotFoundError(
            f"Missing shared dataset metadata: {metadata_path}. "
            "Export and share the .npz and .json pair."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected_hash = metadata.get("archive_sha256")
    if expected_hash and hashlib.sha256(path.read_bytes()).hexdigest() != expected_hash:
        raise ValueError("Prepared dataset SHA-256 does not match its metadata")

    required = (
        "X_train", "y_train", "X_val", "y_val", "train_ids",
        "y_train_clean", "corruption_mask",
    )
    with np.load(path, allow_pickle=False) as archive:
        missing = [name for name in required if name not in archive.files]
        if missing:
            raise ValueError(f"Prepared dataset is missing arrays: {missing}")
        data = SimpleNamespace(**{name: archive[name] for name in required})

    source = {"type": "prepared_npz", "path": str(path),
              "dataset": metadata.get("dataset"),
              "configuration": metadata.get("configuration"),
              "archive_sha256": expected_hash}
    return data, path.stem, source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["synthetic", "breast_cancer", "digits38"],
                        default="synthetic")
    parser.add_argument("--train-size", type=int, default=45)
    parser.add_argument("--val-size", type=int, default=15)
    parser.add_argument("--test-size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42,
                        help="Dataset split seed; also the default Monte Carlo seed")
    parser.add_argument("--noise", type=float, default=0.1)
    parser.add_argument("--prepared-npz", type=Path,
                        help="Use exact shared dataset archive instead of regenerating it")
    parser.add_argument("--n-samples", type=int, default=1000)
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--kernel", choices=["linear", "rbf"], default="linear")
    parser.add_argument("--mc-seed", type=int, default=None)
    args = parser.parse_args()

    mc_seed = args.seed if args.mc_seed is None else args.mc_seed
    data, stem, source = load_data(args)

    start = time.perf_counter()
    scores = compute_banzhaf_svm(
        data.X_train, data.y_train, data.X_val, data.y_val,
        n_samples=args.n_samples, C=args.C, kernel=args.kernel,
        seed=mc_seed,
    )
    elapsed = time.perf_counter() - start

    n = len(data.y_train)
    if scores.shape != (n,) or not np.isfinite(scores).all():
        raise RuntimeError("SVM-Banzhaf returned invalid scores")
    if not (len(data.train_ids) == len(data.y_train_clean)
            == len(data.corruption_mask) == n):
        raise RuntimeError("Prepared dataset row identifiers are inconsistent")

    order = np.argsort(scores, kind="stable")
    corrupted = np.flatnonzero(data.corruption_mask)
    k = len(corrupted)
    flagged = order[:k]
    detected = np.intersect1d(flagged, corrupted)
    precision_at_k = len(detected) / k if k else None
    recall_at_k = len(detected) / len(corrupted) if k else None

    outdir = ROOT / "results"
    outdir.mkdir(parents=True, exist_ok=True)
    name = (
        f"svm_{stem}_kernel{args.kernel}_C{args.C:g}"
        f"_B{args.n_samples}_mcseed{mc_seed}"
    )
    csv_path = outdir / f"{name}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "train_index", "source_dataset_index", "label_noisy",
            "label_original", "is_corrupted", "banzhaf_svm",
        ])
        for i, score in enumerate(scores):
            writer.writerow([
                i, int(data.train_ids[i]), int(data.y_train[i]),
                int(data.y_train_clean[i]), int(data.corruption_mask[i]),
                float(score),
            ])

    metadata = {
        "method": "svm_banzhaf_msr",
        "data_source": source,
        "n_train": n,
        "n_val": len(data.y_val),
        "n_corrupted": k,
        "svm_kernel": args.kernel,
        "svm_C": args.C,
        "coalition_samples": args.n_samples,
        "monte_carlo_seed": mc_seed,
        "invalid_coalition_utility": 0.0,
        "elapsed_seconds": elapsed,
        "score_min": float(scores.min()),
        "score_max": float(scores.max()),
        "precision_at_corruption_count": precision_at_k,
        "recall_at_corruption_count": recall_at_k,
    }
    json_path = csv_path.with_suffix(".json")
    json_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"Dataset: {source['dataset']} | train={n} val={len(data.y_val)}")
    print(f"SVM: kernel={args.kernel}, C={args.C:g}; MSR samples={args.n_samples}, seed={mc_seed}")
    print(f"Runtime: {elapsed:.3f} seconds")
    print(f"Scores: min={scores.min():+.6f}, max={scores.max():+.6f}")
    print(f"Labels flipped: {k}")
    if k:
        print(f"Precision@{k}: {precision_at_k:.3f} | Recall@{k}: {recall_at_k:.3f}")
    else:
        print("Precision/Recall: N/A (no corrupted labels)")
    print("Five lowest-scoring observations:")
    for i in order[:5]:
        print(f"  index={i:>3} score={scores[i]:+.6f} corrupted={bool(data.corruption_mask[i])}")
    print("Scores saved:", csv_path)
    print("Metadata saved:", json_path)


if __name__ == "__main__":
    main()

