from dataclasses import fields
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from project.datasets import prepare_dataset

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name,features", [("synthetic", 5), ("breast_cancer", 30), ("digits38", 64)])
def test_export_matches_prepared_data(tmp_path, name, features):
    subprocess.run([
        sys.executable, str(ROOT / "scripts" / "export_datasets.py"),
        "--dataset", name, "--train-size", "30", "--val-size", "10",
        "--test-size", "10", "--seed", "11", "--noise", "0.2",
        "--output-dir", str(tmp_path),
    ], check=True, capture_output=True, text=True, cwd=tmp_path)
    data = prepare_dataset(name, 30, 10, 10, 11, .2)
    archive, = tmp_path.glob("*.npz")
    expected_keys = {f.name for f in fields(data)} - {"name"}
    with np.load(archive, allow_pickle=False) as saved:
        assert set(saved.files) == expected_keys
        for key in saved.files:
            np.testing.assert_array_equal(saved[key], getattr(data, key))
            assert saved[key].dtype == getattr(data, key).dtype
    metadata = json.loads(archive.with_suffix(".json").read_text(encoding="utf-8"))
    assert metadata["dataset"] == name
    assert metadata["configuration"] == dict(n_train=30, n_val=10, n_test=10, seed=11, noise_rate=.2, noise_type="uniform")
    assert metadata["actual_corrupted_label_count"] == 6
    assert metadata["actual_noise_rate"] == .2
    assert metadata["feature_count"] == features
    assert set(metadata["software_versions"]) == {"python", "numpy", "scipy", "scikit-learn"}
    assert metadata["archive_sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()
    assert set(metadata["arrays"]) == expected_keys


def test_invalid_export_writes_no_files(tmp_path):
    result = subprocess.run([
        sys.executable, str(ROOT / "scripts" / "export_datasets.py"),
        "--train-size", "301", "--output-dir", str(tmp_path / "invalid"),
    ], capture_output=True, text=True)
    assert result.returncode == 2
    assert "Requested split sizes exceed dataset size" in result.stderr
    assert not (tmp_path / "invalid").exists()
