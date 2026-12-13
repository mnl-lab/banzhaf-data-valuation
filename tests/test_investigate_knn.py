import csv
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import investigate_knn as study


@pytest.mark.parametrize("budget", [1, 3, 6])
def test_reference_removals_are_seeded_and_budget_matched(budget):
    mask = np.array([True, False, False, True, True, False, False, False])
    draws = study.reference_removals(mask, budget, 42)
    repeated = study.reference_removals(mask, budget, 42)
    for strategy, indices in draws.items():
        assert len(np.unique(indices)) == budget
        np.testing.assert_array_equal(indices, repeated[strategy])
    assert mask[draws["oracle"]].sum() == min(budget, mask.sum())
    expected = np.random.default_rng(5042).choice(len(mask), budget, replace=False)
    np.testing.assert_array_equal(draws["random"], expected)


def test_fixed_design_and_pilot_subset():
    def keys(grid):
        return set(product(study.DATASETS, grid["noise_rates"], grid["valuation_ks"],
                           grid["budgets"], grid["seeds"]))

    assert len(keys(study.FULL)) == 540
    assert len(keys(study.PILOT)) == 12
    assert keys(study.PILOT) < keys(study.FULL)


def test_multiple_budgets_reuse_scores_and_remove_lowest(monkeypatch):
    monkeypatch.setattr(study, "SPLIT", dict(n_train=20, n_val=6, n_test=6))
    seen = []

    def ordered_scores(X, y, X_val, y_val, k):
        seen.append(k)
        # Both cutoffs fall inside a tie. Stable ranking picks earlier training rows.
        return np.where(np.arange(len(y)) < 6, 1., -1.)

    monkeypatch.setattr(study, "compute_banzhaf_knn", ordered_scores)
    data = study.prepare_dataset("synthetic", **study.SPLIT, seed=42, noise_rate=.2)
    detection, downstream = study.split_rows("synthetic", .2, 42, (1, 7), (.1, .2))
    assert seen == [1, 7]
    assert len(detection) == 4 and len(downstream) == 16
    for row in detection:
        count = row["budget_points"]
        hits = int(data.corruption_mask[6:6 + count].sum())
        assert row["mislabeled_removed"] == hits
        assert row["correctly_labeled_removed"] == count - hits
        assert row["precision_at_k"] == hits / count
        assert row["recall_at_k"] == hits / data.corruption_mask.sum()
    for row in downstream:
        count = row["budget_points"]
        if row["strategy"] == "banzhaf":
            keep = np.ones(len(data.y_train), dtype=bool)
            keep[6:6 + count] = False
            expected = study.accuracies(data, data.X_train[keep], data.y_train[keep])
            assert (row["knn_accuracy"], row["svm_accuracy"]) == expected
        if row["strategy"] == "noisy":
            assert row["knn_gain_vs_noisy"] == row["svm_gain_vs_noisy"] == 0
            count = 0
        assert row["mislabeled_removed"] + row["correctly_labeled_removed"] == count


def test_seed_summary_uses_sample_sd_and_rejects_missing_or_repeated_seeds():
    rows = [dict(k=1, seed=42, accuracy=.5), dict(k=1, seed=43, accuracy=1.)]
    keys, fields = ("k",), ("accuracy",)
    group, = study.summarize(rows, keys, fields, (42, 43))
    assert group["accuracy_mean"] == .75
    assert group["accuracy_sd"] == pytest.approx(np.std([.5, 1], ddof=1))
    for incomplete in ([rows[0]], [rows[0], rows[0]]):
        with pytest.raises(ValueError, match="seeds"):
            study.summarize(incomplete, keys, fields, (42, 43))


def test_run_writes_summaries_and_refuses_overwrite(tmp_path, monkeypatch):
    if not (study.ROOT / "third_party/knn-banzhaf-code/knnbv/bv.py").is_file():
        pytest.skip("Run bash scripts/setup_upstream.sh first")
    monkeypatch.setattr(study, "DATASETS", ("synthetic",))
    monkeypatch.setattr(study, "SPLIT", dict(n_train=20, n_val=6, n_test=6))
    monkeypatch.setattr(study, "PILOT", dict(seeds=(42,), noise_rates=(.2,),
                                            valuation_ks=(1,), budgets=(.1,)))
    out = tmp_path / "pilot"
    study.run("pilot", out)
    with (out / "detection_summary.csv").open() as file:
        row, = csv.DictReader(file)
        assert row["seed_count"] == "1" and row["average_precision_sd"] == ""
    with (out / "downstream_by_seed.csv").open() as file:
        assert {r["strategy"] for r in csv.DictReader(file)} == {"banzhaf", "noisy", "random", "oracle"}
    original = (out / "config.json").read_bytes()
    with pytest.raises(FileExistsError):
        study.run("pilot", out)
    assert (out / "config.json").read_bytes() == original
