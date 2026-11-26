# Project Progress & Handoff — Banzhaf-Based Data Valuation

**Last updated:** 2026-11-26  
**Status:** Three scoring methods implemented; first end-to-end pipeline working; synthetic random-label-noise experiment executed (15 runs). Boundary noise and real-dataset studies remain pending.

> **For teammates and future work:** This document records what was implemented, how to reproduce it on Windows PowerShell, which results were observed, what they do and do not establish, and the next implementation steps. The numerical results below come today's runs.

## 1. Research objective

Compare **three training-example suspiciousness methods**:

1. **Exact KNN Banzhaf:** exact dynamic-programming implementation integrated from the pinned upstream paper code; smaller values are more suspicious.
2. **SVM Banzhaf using Maximum Sample Reuse (MSR):** estimate each point's mean marginal contribution to SVM validation accuracy by fitting SVMs on random coalitions; smaller values are more suspicious.
3. **SVM dual coefficient alpha:** train one SVM and use the magnitude of its binary dual coefficient as a baseline; larger values are treated as more suspicious, but do *not* prove a mislabeled point.

We ask: (a) Which ranking detects deliberately corrupted training labels? (b) Do the three methods flag the same points? (c) Does removing their flagged points improve downstream KNN and SVM test performance? (d) What are the computational costs?

## 2. Files and responsibilities

| File | Role / status |
|---|---|
<!-- | `src/project/datasets.py` | Load/generate fixed binary datasets; stratified splits; standardize using training features only; random training-label flips; keep clean labels and corruption mask for evaluation. Existing team code. |
| `docs/datasets.md` | Detailed preparation contract and ID conventions. Existing team documentation. |
| `scripts/export_datasets.py` | Export reproducible `.npz` arrays plus `.json` metadata/hash. Existing team code. |
| `scripts/setup_upstream.sh` | Clone and pin original KNN-Banzhaf source into ignored `third_party/` directory. Existing team code. |
| `src/project/methods/banzhaf_knn.py` | Wrapper calling upstream `dp_unweighted` for exact unweighted KNN Banzhaf. Existing team code. |
| `src/project/methods/banzhaf_svm.py` | Coalition sampling, SVM validation utility, MSR estimates. Teammate's completed implementation. |
| `scripts/smoke_test.py` | Small KNN Banzhaf demonstration, saves scores. Existing team code. |
| `scripts/smoke_test_svm.py` | Small SVM Banzhaf demonstration, Precision@k and CSV/JSON outputs. Existing team code. |
| `scripts/study_msr_convergence.py` | Validates MSR estimates against exact enumeration on a 6-point toy problem. Existing team code. | -->
| `src/project/methods/svm_dual.py` | fit one binary `SVC`; extract |alpha| into a length-`n_train` array, zero for non-support vectors. |
| `tests/test_svm_dual.py` | five tests for coefficient alignment, linear/RBF, deterministic behavior and bad inputs; 5 passed. |
| `scripts/compare_three_methods.py` | compare all three methods on identical prepared data using Precision@k. |
| `src/project/filtering.py` | remove same number of lowest Banzhaf / highest alpha scored points, preserve retained input order. |
| `src/project/models.py` | train downstream `KNeighborsClassifier` and `SVC`; report accuracy, balanced accuracy, macro F1. |
| `scripts/compare_after_filtering.py` | initial one-configuration filtering/retraining demo and reference baselines. |
| `src/project/metrics.py` | AP, ROC-AUC, Precision@k, Recall@k, Spearman, top-k overlap. |
| `tests/test_metrics.py` | metrics checks incl. perfect/opposite rankings and zero-noise edge case. |
| `scripts/run_experiment.py` | configurable multi-seed/noise runner; writes detection, agreement, classification, scores, and config. |
<!-- | `README.md` | Needs status and usage updates (it still describes SVM Banzhaf as future work in the inspected version). | -->


<!-- ## 3. Datasets and data discipline

| Dataset | Source | Size / features | Current status |
|---|---|---|---|
| Synthetic | scikit-learn `make_classification` | 300 rows, 5 features | Main random-noise study completed |
| Breast Cancer Wisconsin | scikit-learn `load_breast_cancer` | 569 rows, 30 features | Not yet run in complete pipeline |
| Digits 3 vs 8 | scikit-learn `load_digits`, **not MNIST** | 357 filtered rows, 64 features (8×8) | Not yet run in complete pipeline | -->

<!-- `prepare_dataset` creates clean, disjoint training/validation/test splits; fits `StandardScaler` on training features only; then flips training labels only. `y_train_clean` and `corruption_mask` must be used **only for evaluation/oracle reference**, never for valuation or choosing suspicious observations. Validation data is used for Banzhaf utility; holdout test data is used in downstream evaluation. Prepared exports under `data/prepared/` are optional and Git-ignored. -->

## 4. What we ran and observed

### Milestone A — Initial smoke tests

- Synthetic train/validation/test = **45/15/20**, seed 42, 10% noise = **4** flipped training labels.
- KNN Banzhaf: 45 scores in **0.124 s**; Precision@4 = **0.25** (from lowest-four scores).
- SVM Banzhaf: 1,000 coalition samples, linear kernel, C=1; **3.235 s**; Precision@4 = **0.25**.
- SVM alpha: 45 scores; **17 support vectors**, coefficients between 0 and 1, Precision@4 = **0.50**. Caution: many SVM coefficients can tie at C or zero.
- Toy SVM MSR convergence study over five sampling seeds: mean MAE vs exact Banzhaf decreased from **0.07907** at B=50 to **0.01182** at B=2000. This supports convergence on the toy example, not a universal guarantee for larger datasets.
- The one-seed 45-point downstream demonstration showed no improvement over the noisy baseline after filtering; hence we moved to a larger study.

### Milestone B — Larger synthetic random-noise study

**Configuration:** 180 train, 60 validation, 60 test; noise rates 5%, 10%, 20%; seeds 42–46; fixed 10% removal = **18 points**; kNN k=5; linear SVM C=1; 1,000 MSR coalition samples. **15 configurations;** each has seven training strategies evaluated using both downstream classifiers.

Important budget distinction: **9**, **18**, and **36** training labels are corrupted at 5%, 10%, and 20% noise respectively, while **18** observations are removed regardless of noise rate. `Oracle removal` in the current runner removes up to 18 known corrupted observations, then fills with other observations if fewer are corrupted; at 20% corruption it removes only 18 of the 36 corrupted points.

#### Detection results (mean across 5 seeds)

| Noise rate | KNN Banzhaf AP | SVM Banzhaf AP | SVM alpha AP | Random-ranking AP baseline |
|---|---:|---:|---:|---:|
| 5% | 0.204 | 0.120 | 0.158 | 0.05 |
| 10% | 0.395 | 0.280 | 0.234 | 0.10 |
| 20% | 0.628 | 0.385 | 0.334 | 0.20 |

| Noise rate | KNN Banzhaf Precision@18 | SVM Banzhaf Precision@18 | SVM alpha Precision@18 |
|---|---:|---:|---:|
| 5% | 14.4% | 11.1% | 17.8% |
| 10% | 41.1% | 34.4% | 24.4% |
| 20% | 70.0% | 45.6% | 40.0% |

KNN Banzhaf had the highest mean AP at all three noise rates and the best Precision@18 at 10% and 20%; SVM alpha had the highest Precision@18 at 5%. AP has a different random-ranking baseline as prevalence changes; higher AP at higher noise does not in itself mean a method has improved in prevalence-adjusted terms.

#### Agreement results (mean across 5 seeds)

| Noise | Pair | Spearman rho | Top-18 overlap |
|---|---|---:|---:|
| 5% | KNN Banzhaf vs SVM Banzhaf | 0.132 | 27.8% |
| 5% | KNN Banzhaf vs SVM alpha | 0.076 | 16.7% |
| 5% | SVM Banzhaf vs SVM alpha | 0.005 | 25.6% |
| 10% | KNN Banzhaf vs SVM Banzhaf | 0.275 | 37.8% |
| 10% | KNN Banzhaf vs SVM alpha | 0.157 | 21.1% |
| 10% | SVM Banzhaf vs SVM alpha | 0.024 | 22.2% |
| 20% | KNN Banzhaf vs SVM Banzhaf | 0.381 | 23.3% |
| 20% | KNN Banzhaf vs SVM alpha | 0.212 | 12.2% |
| 20% | SVM Banzhaf vs SVM alpha | 0.125 | 17.8% |

The two Banzhaf methods correlate more strongly than either does with SVM alpha, but their top-18 flagged sets often differ substantially. Random independent top-18 sets from 180 points overlap by **10% on average**; tied alpha scores make exact top-k sets partly sensitive to the tie-breaking rule.

### Downstream KNN test accuracy (mean ± sample SD; %, 5 seeds)

| Training strategy | 5% noise | 10% noise | 20% noise |
|---|---:|---:|---:|
| Noisy baseline | 91.00 ± 5.08 | 86.67 ± 5.40 | 79.00 ± 7.51 |
| Clean reference | 89.33 ± 6.08 | 89.33 ± 6.08 | 89.33 ± 6.08 |
| Random removal | 90.33 ± 4.62 | 86.33 ± 5.45 | 78.67 ± 9.16 |
| Oracle removal | 90.00 ± 5.65 | 88.33 ± 5.77 | 85.67 ± 7.60 |
| KNN Banzhaf | 90.33 ± 6.60 | 89.33 ± 4.94 | 89.00 ± 7.23 |
| SVM Banzhaf | 90.67 ± 5.96 | 86.67 ± 6.56 | 81.00 ± 6.73 |
| SVM alpha | 89.33 ± 3.65 | 84.67 ± 7.58 | 81.00 ± 6.93 |

### Downstream SVM test accuracy (mean ± sample SD; %, 5 seeds)

| Training strategy | 5% noise | 10% noise | 20% noise |
|---|---:|---:|---:|
| Noisy baseline | 90.67 ± 9.76 | 88.67 ± 11.63 | 88.67 ± 9.96 |
| Clean reference | 90.33 ± 10.17 | 90.33 ± 10.17 | 90.33 ± 10.17 |
| Random removal | 90.33 ± 10.57 | 88.00 ± 13.04 | 89.00 ± 11.88 |
| Oracle removal | 90.33 ± 9.89 | 90.33 ± 9.23 | 90.00 ± 10.61 |
| KNN Banzhaf | 89.00 ± 9.02 | 89.00 ± 9.32 | 88.67 ± 10.63 |
| SVM Banzhaf | 87.00 ± 9.68 | 88.33 ± 9.43 | 89.00 ± 9.55 |
| SVM alpha | 90.33 ± 9.53 | 87.67 ± 10.97 | 87.33 ± 12.83 |

### Change in mean test accuracy relative to noisy baseline (percentage points)

| Noise | Method used for filtering | KNN Δ | SVM Δ |
|---|---|---:|---:|
| 5% | KNN Banzhaf | -0.67 | -1.67 |
| 5% | SVM Banzhaf | -0.33 | -3.67 |
| 5% | SVM alpha | -1.67 | -0.33 |
| 5% | Oracle removal | -1.00 | -0.33 |
| 10% | KNN Banzhaf | +2.67 | +0.33 |
| 10% | SVM Banzhaf | +0.00 | -0.33 |
| 10% | SVM alpha | -2.00 | -1.00 |
| 10% | Oracle removal | +1.67 | +1.67 |
| 20% | KNN Banzhaf | +10.00 | -0.00 |
| 20% | SVM Banzhaf | +2.00 | +0.33 |
| 20% | SVM alpha | +2.00 | -1.33 |
| 20% | Oracle removal | +6.67 | +1.33 |

## 5. Interpretation of downstream classification

- **20% noise, downstream KNN:** noisy baseline **79.0%** vs KNN-Banzhaf-filtered **89.0%** (mean improvement **+10.0 percentage points**). The same method improved downstream KNN by **+2.67 pp** at 10% noise and slightly reduced it at 5% noise (**−0.67 pp**).
- **20% noise, downstream SVM:** noisy baseline **88.67%** vs KNN-Banzhaf-filtered **88.67%** (no average gain). Linear SVM was much less affected by corruption than KNN in this dataset, so there was less scope to improve accuracy.
- **20% noise, KNN oracle removal:** **85.67%**; KNN Banzhaf yielded **89.0%**, even though oracle removal had perfect knowledge of which removed points were corrupted. The comparison is against a *fixed removal budget* of 18; this may mean some correctly labeled points are also harmful or redundant for KNN. It is not proof the valuation method knows labels better than the oracle.
- **5% noise:** the noisy KNN baseline **91.0%** slightly exceeded the clean-label reference **89.33%**. A small amount of random corruption can sometimes coincidentally improve finite-sample test accuracy; do **not** assume noisy training always underperforms clean training on every split.
- **Do not conflate detection with downstream utility.** AP/Precision@18 quantify injected-label identification; test accuracy quantifies classifier behavior after removal. The latter can change even if flagged examples are correctly labeled.
- **Variability:** five seeds is a useful start, but standard deviations are nontrivial for some configurations (especially with the 60-point test set). Report per-seed uncertainty and do not assert statistical significance or generalization yet.

