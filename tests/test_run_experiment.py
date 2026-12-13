"""End-to-end checks for scripts/run_experiment.py (SVM methods only, fast)."""

import csv
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "run_experiment", ROOT / "scripts" / "run_experiment.py",
)
run_experiment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_experiment)

FAST = [
    "--dataset", "synthetic", "--train-size", "45", "--val-size", "15",
    "--test-size", "20", "--noise-rates", "0.2", "--seeds", "42",
    "--msr-samples", "30",
    "--methods", "svm_banzhaf", "svm_alpha", "svm_margin",
]


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_every_budget_is_evaluated_and_config_is_recorded(tmp_path):
    run_experiment.main(FAST + [
        "--removal-rates", "0.1", "0.2", "--svm-kernel", "rbf",
        "--svm-gamma", "0.1xscale", "--svm-utility", "hinge",
        "--noise-type", "boundary", "--output-dir", str(tmp_path),
    ])
    detection = read(tmp_path / "detection.csv")
    # 3 methods x 2 budgets
    assert len(detection) == 6
    assert {r["removal_rate"] for r in detection} == {"0.1", "0.2"}
    row = detection[0]
    assert row["svm_kernel"] == "rbf" and row["svm_utility"] == "hinge"
    assert row["noise_type"] == "boundary" and row["svm_gamma_spec"] == "0.1xscale"
    assert float(row["svm_gamma"]) > 0
    # 3 pairs x 2 budgets
    assert len(read(tmp_path / "agreement.csv")) == 6
    # Scores are computed once, not once per budget.
    assert len(read(tmp_path / "scores.csv")) == 3 * 45


def test_multiple_budgets_give_the_same_scores_as_single_runs(tmp_path):
    run_experiment.main(FAST + ["--removal-rates", "0.1", "0.2",
                                "--output-dir", str(tmp_path / "both")])
    run_experiment.main(FAST + ["--removal-rates", "0.2",
                                "--output-dir", str(tmp_path / "one")])
    both = [r for r in read(tmp_path / "both" / "detection.csv") if r["removal_rate"] == "0.2"]
    one = read(tmp_path / "one" / "detection.csv")
    for a, b in zip(both, one):
        assert a["method"] == b["method"]
        assert a["average_precision"] == b["average_precision"]
        assert a["precision_at_k"] == b["precision_at_k"]


def test_downstream_models_do_not_follow_detector_svm_settings(tmp_path):
    # Detector uses C=100; downstream SVM must still be the fixed linear C=1.
    run_experiment.main(FAST + ["--svm-C", "100", "--output-dir", str(tmp_path / "a")])
    run_experiment.main(FAST + ["--svm-C", "0.01", "--output-dir", str(tmp_path / "b")])
    base_a = [r for r in read(tmp_path / "a" / "classification.csv") if r["strategy"] == "Noisy baseline"]
    base_b = [r for r in read(tmp_path / "b" / "classification.csv") if r["strategy"] == "Noisy baseline"]
    assert {r["model"] for r in base_a} == {"KNN", "SVM", "LogReg", "RandomForest"}
    for a, b in zip(base_a, base_b):
        assert a["accuracy"] == b["accuracy"]


def test_no_downstream_skips_classification(tmp_path):
    run_experiment.main(FAST + ["--no-downstream", "--output-dir", str(tmp_path)])
    assert not (tmp_path / "classification.csv").exists()
    assert (tmp_path / "detection.csv").exists()


def test_msr_seed_offset_changes_only_svm_banzhaf(tmp_path):
    run_experiment.main(FAST + ["--output-dir", str(tmp_path / "a")])
    run_experiment.main(FAST + ["--msr-seed-offset", "1", "--output-dir", str(tmp_path / "b")])
    a = {r["method"]: r["average_precision"] for r in read(tmp_path / "a" / "detection.csv")}
    b = {r["method"]: r["average_precision"] for r in read(tmp_path / "b" / "detection.csv")}
    assert a["SVM margin"] == b["SVM margin"] and a["SVM alpha"] == b["SVM alpha"]
    assert a["SVM Banzhaf"] != b["SVM Banzhaf"]


def test_bad_removal_rate_is_rejected(tmp_path):
    with pytest.raises(SystemExit):
        run_experiment.main(FAST + ["--removal-rates", "1.5", "--output-dir", str(tmp_path)])
