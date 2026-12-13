"""Export shared, prepared splits; no valuation or model selection is performed."""
import argparse
from dataclasses import fields
import hashlib
import json
from pathlib import Path
import platform
import sys

import numpy as np
import scipy
import sklearn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from project.datasets import NOISE_TYPES, PreparedData, prepare_dataset


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["synthetic", "moons", "breast_cancer", "digits38"], default="synthetic")
    parser.add_argument("--train-size", type=int, default=45)
    parser.add_argument("--val-size", type=int, default=15)
    parser.add_argument("--test-size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--noise-type", choices=list(NOISE_TYPES), default="uniform")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "prepared")
    args = parser.parse_args(argv)
    try:
        data = prepare_dataset(args.dataset, args.train_size, args.val_size,
                               args.test_size, args.seed, args.noise,
                               noise_type=args.noise_type)
    except ValueError as exc:
        parser.error(str(exc))
    arrays = {f.name: getattr(data, f.name) for f in fields(PreparedData) if f.name != "name"}
    stem = (f"{args.dataset}_train{args.train_size}_val{args.val_size}"
            f"_test{args.test_size}_seed{args.seed}_noise{args.noise!r}"
            + ("" if args.noise_type == "uniform" else f"_{args.noise_type}"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    archive = args.output_dir / f"{stem}.npz"
    np.savez_compressed(archive, **arrays)
    metadata = {
        "schema_version": 1,
        "dataset": args.dataset,
        "configuration": {"n_train": args.train_size, "n_val": args.val_size,
                          "n_test": args.test_size, "seed": args.seed, "noise_rate": args.noise,
                          "noise_type": args.noise_type},
        "source": {
            "synthetic": {"loader": "sklearn.datasets.make_classification", "n_samples": 300,
                          "n_features": 5, "n_informative": 3, "n_redundant": 0,
                          "n_classes": 2, "class_sep": 1.5, "flip_y": 0.0, "random_state": args.seed},
            "moons": {"loader": "sklearn.datasets.make_moons", "n_samples": 300,
                      "noise": 0.2, "random_state": args.seed},
            "breast_cancer": {"loader": "sklearn.datasets.load_breast_cancer", "n_samples": 569},
            "digits38": {"loader": "sklearn.datasets.load_digits", "n_samples": 1797,
                         "filtered_samples": 357, "classes": [3, 8]},
        }[args.dataset],
        "label_encoding": {"synthetic": {"0": "class 0", "1": "class 1"},
                           "moons": {"0": "upper moon", "1": "lower moon"},
                           "breast_cancer": {"0": "malignant", "1": "benign"},
                           "digits38": {"0": "digit 3", "1": "digit 8"}}[args.dataset],
        "feature_count": int(data.X_train.shape[1]),
        "actual_corrupted_label_count": int(data.corruption_mask.sum()),
        "actual_noise_rate": float(data.corruption_mask.mean()),
        "corruption_rule": ("round(n_train * noise_rate), ties to even; distinct training labels flipped; "
                            + ("chosen uniformly at random" if args.noise_type == "uniform" else
                               "sampled with probability proportional to exp(-|d|/tau), d = distance "
                               "to a logistic-regression boundary on clean training data")),
        "preprocessing": "StandardScaler fitted on X_train only, before label corruption",
        "source_ids": "Zero-based original sklearn rows, before class filtering",
        "split_seeds": {"test": args.seed, "train": args.seed + 1, "validation": args.seed + 2},
        "usage": "Value/select models with train and validation only; reserve test for final evaluation",
        "software_versions": {"python": platform.python_version(), "numpy": np.__version__,
                              "scipy": scipy.__version__, "scikit-learn": sklearn.__version__},
        "arrays": {key: {"shape": list(value.shape), "dtype": str(value.dtype)}
                   for key, value in arrays.items()},
        "archive": archive.name,
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
    }
    metadata_path = archive.with_suffix(".json")
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {archive}")
    print(f"Saved {metadata_path} (corrupted labels: {metadata['actual_corrupted_label_count']})")


if __name__ == "__main__":
    main()
