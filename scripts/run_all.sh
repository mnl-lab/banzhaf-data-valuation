#!/usr/bin/env bash
# Run every study of the project. See docs/experiments.md for what each one answers.
#
# Usage (from the repository root, environment activated):
#   bash scripts/run_all.sh            # all studies
#   bash scripts/run_all.sh main       # one study: main | svm | msr | utility
#   SEEDS="$(seq -s ' ' 42 61)" bash scripts/run_all.sh main   # 20 seeds
#
# Approximate times on a laptop with 5 seeds:
#   main ~35 min, svm ~25 min, msr ~40 min, utility ~10 min.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SEEDS="${SEEDS:-42 43 44 45 46}"
DATASETS="${DATASETS:-synthetic moons breast_cancer digits38}"
SPLIT="--train-size 180 --val-size 60 --test-size 60"
OUT="${OUT:-results}"
STUDY="${1:-all}"

run() {  # run <output-dir> <extra arguments...>
    local out="$1"; shift
    echo ">>> $out"
    # shellcheck disable=SC2086
    python scripts/run_experiment.py $SPLIT --seeds $SEEDS --knn-k 5 \
        --output-dir "$out" "$@"
}

# ---------------------------------------------------------------------------
# 1. MAIN: all methods, both noise types, all noise rates and removal budgets.
#    Defaults: linear SVM, C=1, accuracy utility, 1000 MSR samples.
#    Answers RQ1 (detection), RQ2 (agreement), RQ3 (downstream), RQ4 (runtime).
# ---------------------------------------------------------------------------
if [[ "$STUDY" == "all" || "$STUDY" == "main" ]]; then
    for noise_type in uniform boundary; do
        for d in $DATASETS; do
            run "$OUT/main/$noise_type/$d" --dataset "$d" \
                --noise-type "$noise_type" \
                --noise-rates 0.05 0.1 0.2 0.3 \
                --removal-rates 0.05 0.1 0.2 0.3
        done
    done
fi

# ---------------------------------------------------------------------------
# 2. SVM SENSITIVITY: C, kernel and gamma. SVM-based methods only
#    (kNN-Banzhaf does not use them). Downstream classifiers stay fixed.
# ---------------------------------------------------------------------------
SVM_METHODS="svm_banzhaf svm_alpha svm_alpha_tiebroken svm_margin"
if [[ "$STUDY" == "all" || "$STUDY" == "svm" ]]; then
    for d in $DATASETS; do
        for C in 0.01 0.1 1 10 100; do
            # shellcheck disable=SC2086
            run "$OUT/svm/$d/linear_C$C" --dataset "$d" \
                --noise-rates 0.2 --removal-rates 0.1 \
                --methods $SVM_METHODS --svm-kernel linear --svm-C "$C"
            for g in 0.1xscale scale 10xscale; do
                # shellcheck disable=SC2086
                run "$OUT/svm/$d/rbf_C${C}_g$g" --dataset "$d" \
                    --noise-rates 0.2 --removal-rates 0.1 \
                    --methods $SVM_METHODS --svm-kernel rbf --svm-C "$C" --svm-gamma "$g"
            done
        done
    done
fi

# ---------------------------------------------------------------------------
# 3. MSR SAMPLES: does SVM-Banzhaf improve with more samples? Two sampling
#    seeds per setting measure how stable the estimate is.
# ---------------------------------------------------------------------------
if [[ "$STUDY" == "all" || "$STUDY" == "msr" ]]; then
    for d in $DATASETS; do
        for B in 1000 5000 10000 20000; do
            for offset in 0 1; do
                run "$OUT/msr/$d/B${B}_offset$offset" --dataset "$d" \
                    --noise-rates 0.2 --removal-rates 0.1 \
                    --methods svm_banzhaf --msr-samples "$B" \
                    --msr-seed-offset "$offset" --no-downstream
            done
        done
    done
fi

# ---------------------------------------------------------------------------
# 4. UTILITY: accuracy vs hinge vs logistic loss for SVM-Banzhaf.
#    (kNN-Banzhaf's exact algorithm only supports accuracy.)
# ---------------------------------------------------------------------------
if [[ "$STUDY" == "all" || "$STUDY" == "utility" ]]; then
    for d in $DATASETS; do
        for u in accuracy hinge logistic; do
            run "$OUT/utility/$d/$u" --dataset "$d" \
                --noise-rates 0.1 0.2 --removal-rates 0.1 \
                --methods svm_banzhaf --svm-utility "$u"
        done
    done
fi

echo "All requested studies finished. Results are in $OUT/"
