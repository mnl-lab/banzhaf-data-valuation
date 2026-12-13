# Exact k-NN Banzhaf under training-label corruption

At the earlier study's settings (20% corruption, 10% removal, valuation k = 5), filtering increased mean downstream k-NN accuracy on all three datasets. The synthetic gain reproduced at 10.00 percentage points. The corresponding gains were 4.00 points on breast cancer and 7.33 on digits. At 5% corruption, the same filter reduced mean k-NN accuracy on all three datasets.

## Study design

We compared exact k-NN Banzhaf on synthetic data, Wisconsin breast cancer, and handwritten digits 3 vs 8. Each run used 180 training, 60 validation, and 60 test examples. The shared data pipeline stratified the splits, standardized features using training data, and flipped 9, 18, or 36 training labels (5%, 10%, or 20%). Validation and test labels retained their original values.

For each valuation neighborhood size (k = 1, 3, 5, 7), we computed one exact ranking using noisy training labels and validation labels. We then removed the lowest-valued 9, 18, or 36 points. In Precision@K and Recall@K, uppercase **K** is the number removed. Average precision (AP) uses the entire ranking. Downstream classifiers were fixed in advance at 5-nearest neighbors and linear SVM with C = 1. Holding them fixed isolates the effect of changing the training subset.

The controls were unfiltered noisy training, one seeded random removal at each budget, and an equal-budget oracle. The oracle samples flipped labels first and fills any remaining places with correctly labeled points. It gives a reference for how many flips could be removed. Downstream accuracy can exceed its accuracy. All strategies retain the original order of surviving training points.

## Detection across neighborhood sizes

Each cell is mean AP over five seeds. Compare the four columns within a row, since the prevalence of flipped labels affects AP. The [detection figure](full/figures/detection_vs_k.png) shows the corresponding sample SDs.

| Dataset | Flipped | k = 1 | k = 3 | k = 5 | k = 7 |
|---|---:|---:|---:|---:|---:|
| Synthetic | 5% | .490 | .307 | .204 | .200 |
| Synthetic | 10% | .561 | .508 | .396 | .339 |
| Synthetic | 20% | .733 | .670 | .628 | .541 |
| Breast cancer | 5% | .607 | .358 | .214 | .183 |
| Breast cancer | 10% | .775 | .639 | .461 | .411 |
| Breast cancer | 20% | .855 | .812 | .795 | .752 |
| Digits 3 vs 8 | 5% | .727 | .531 | .394 | .258 |
| Digits 3 vs 8 | 10% | .775 | .650 | .533 | .395 |
| Digits 3 vs 8 | 20% | .907 | .902 | .856 | .820 |

Mean AP decreased as valuation k increased in each of the nine comparisons. The size of that difference varied. On digits at 20% corruption, k = 1 and k = 3 gave similar means (.907 and .902). On the same dataset at 5% corruption, the gap was .196. Mean exact computation time per ranking, across 45 dataset/noise/seed combinations, was 0.16, 0.72, 1.73, and 3.26 seconds for k = 1, 3, 5, and 7 respectively. Each timing covers the valuation call once and repeats across its three budget rows.

## What removal changed

The comparison below uses the original 20%-noise, 10%-removal, k = 5 settings. Each strategy removed 18 of 180 training examples, except the unfiltered baseline. Accuracies are five-seed means. The final column gives the mean paired Banzhaf change and its sample SD, in percentage points.

| Dataset | Downstream model | Unfiltered | Random | Oracle | Banzhaf | Paired change ± SD |
|---|---|---:|---:|---:|---:|---:|
| Synthetic | k-NN | 79.00% | 78.67% | 85.67% | 89.00% | +10.00 ± 6.35 |
| Breast cancer | k-NN | 90.00% | 89.67% | 94.67% | 94.00% | +4.00 ± 3.03 |
| Digits 3 vs 8 | k-NN | 86.33% | 86.67% | 95.33% | 93.67% | +7.33 ± 1.49 |
| Synthetic | SVM | 88.67% | 89.00% | 90.00% | 88.67% | 0.00 ± 1.67 |
| Breast cancer | SVM | 92.00% | 91.67% | 94.33% | 94.33% | +2.33 ± 1.90 |
| Digits 3 vs 8 | SVM | 80.67% | 77.33% | 85.00% | 82.00% | +1.33 ± 8.11 |

Of the 18 removed, Banzhaf identified an average of 12.6, 15.6, and 17.0 flipped labels on synthetic, breast cancer, and digits respectively. That left 5.4, 2.4, and 1.0 correctly labeled removals. Precision@18 was 70.0%, 86.7%, and 94.4%. Recall@18 was 35.0%, 43.3%, and 47.2%, with a maximum possible recall of 50% because 36 labels had been flipped.

The budget affected the datasets differently. At 20% corruption and valuation k = 5, moving from 5% to 10% to 20% removal gave k-NN gains of **5.00, 10.00, and 10.67** points on synthetic, **3.33, 4.00, and 3.67** on breast cancer, and **4.33, 7.33, and 11.00** on digits. At 5% corruption, the 10% budget removed more points than the total number of flips. Mean k-NN accuracy fell by 0.67, 2.33, and 0.67 points respectively. The figures show every budget, valuation k, noise level, and control for [downstream k-NN](full/figures/knn_accuracy_vs_budget.png) and [downstream SVM](full/figures/svm_accuracy_vs_budget.png).

## Interpretation limits

The conclusions concern deliberately introduced uniform random flips in these binary datasets. The five real-data splits can share observations across seeds. On synthetic data the seed also changes the generated dataset, and the comparison to the earlier result reuses its splits. Each held-out test set contains 60 examples, so one prediction changes per-seed accuracy by 1.67 points. The reported SDs describe variation across seeds. Only one random-removal draw was used per seed and budget. All settings were specified before examining holdout accuracy and all are included.

## Reproduction and outputs

From the repository root, use the project dependencies and pinned upstream checkout described in the [README](../../README.md). The following commands write to new directories. The first two require only the project dependencies. The figure command also requires Matplotlib (3.10.0 used here).

```bash
python scripts/investigate_knn.py --mode pilot --output-dir results/knn_repeat/pilot
python scripts/investigate_knn.py --mode full --output-dir results/knn_repeat/full
python scripts/plot_knn_investigation.py results/knn_repeat/full
python -m pytest -q
```

The [pilot](pilot/) used all three datasets, seed 42, 20% corruption, valuation k of 1 and 5, and 5% and 10% removal. The [full run](full/) retained all 540 requested configurations and 2,160 strategy evaluations. The two per-seed files record [detection and valuation time](full/detection_by_seed.csv) and [downstream accuracy and removal counts](full/downstream_by_seed.csv). The [detection summary](full/detection_summary.csv) and [downstream summary](full/downstream_summary.csv) give the mean and sample SD across seeds 42–46 for each setting. Accuracy gains are paired within seed and recorded as fractions. Multiply by 100 for percentage points. The [configuration](full/config.json) records split sizes, parameter values, software versions, source revisions, and the investigation script hash.
