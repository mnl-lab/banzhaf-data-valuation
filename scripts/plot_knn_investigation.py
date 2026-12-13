"""Plot the full k-NN investigation from its two seed-summary CSVs."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


LABELS = {"synthetic": "Synthetic", "breast_cancer": "Breast cancer", "digits38": "Digits 3 vs 8"}
NOISE = (.05, .10, .20)
KS = (1, 3, 5, 7)
BUDGETS = (.05, .10, .20)
COLORS = ("#275F9D", "#A0470C", "#217552", "#8B4288")


def read_summary(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def detection_plot(rows, out):
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2), sharey=True, layout="constrained")
    for ax, (dataset, label) in zip(axes, LABELS.items()):
        for i, noise in enumerate(NOISE):
            # AP uses the full ranking and is identical for every removal budget.
            series = sorted((r for r in rows if r["dataset"] == dataset
                             and float(r["noise_rate"]) == noise and float(r["removal_rate"]) == .10),
                            key=lambda r: int(r["valuation_k"]))
            ax.errorbar(KS, [float(r["average_precision_mean"]) for r in series],
                        yerr=[float(r["average_precision_sd"]) for r in series],
                        label=f"{noise:.0%} flips", color=COLORS[i], marker="o", capsize=3)
        ax.set(title=label, xlabel="Valuation k", xticks=KS, ylim=(-.02, 1.08))
        ax.grid(axis="y", alpha=.23)
    axes[0].set_ylabel("Average precision")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Label-error detection across five seeds (mean ± sample SD)")
    fig.savefig(out / "detection_vs_k.png", dpi=160)
    plt.close(fig)


def accuracy_plot(rows, model, out):
    fig, axes = plt.subplots(3, 3, figsize=(11, 8), sharex=True, sharey=True, layout="constrained")
    for i, (dataset, label) in enumerate(LABELS.items()):
        for j, noise in enumerate(NOISE):
            ax = axes[i, j]
            facet = [r for r in rows if r["dataset"] == dataset and float(r["noise_rate"]) == noise]
            series = [(f"Banzhaf k={k}", "banzhaf", k, color, "-") for k, color in zip(KS, COLORS)]
            # Reference selections and fixed downstream models are identical for every valuation k.
            series.extend([("No removal", "noisy", 1, "#262626", "--"),
                           ("Random", "random", 1, "#676767", ":"),
                           ("Oracle", "oracle", 1, "#775C21", "-.")])
            for legend, strategy, k, color, style in series:
                data = sorted((r for r in facet if r["strategy"] == strategy and int(r["valuation_k"]) == k),
                              key=lambda r: float(r["removal_rate"]))
                ax.plot(BUDGETS, [float(r[model + "_accuracy_mean"]) for r in data],
                        label=legend, color=color, linestyle=style, marker="." if strategy == "banzhaf" else None)
            if i == 0:
                ax.set_title(f"{noise:.0%} training labels flipped")
            if j == 0:
                ax.set_ylabel(label + "\nTest accuracy")
            if i == 2:
                ax.set_xlabel("Removal budget")
            ax.set_xticks(BUDGETS)
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.grid(axis="y", alpha=.23)
    title = "5-nearest neighbors" if model == "knn" else "linear SVM"
    fig.suptitle(f"Downstream {title} accuracy across removal budgets (five-seed means)")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncol=4, frameon=False)
    fig.savefig(out / f"{model}_accuracy_vs_budget.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Completed full-grid directory")
    args = parser.parse_args()
    detection = read_summary(args.run_dir / "detection_summary.csv")
    downstream = read_summary(args.run_dir / "downstream_summary.csv")
    output = args.run_dir / "figures"
    output.mkdir(exist_ok=False)
    detection_plot(detection, output)
    for model in ("knn", "svm"):
        accuracy_plot(downstream, model, output)
