# Team roles and PR conventions

- Person A: exact Banzhaf-kNN method, independent verification, runtime benchmark.
- Person B: SVM Banzhaf via MSR, estimator validation.
- Person C: SVM dual coefficients, shared experiment integration, metrics and plots.

Work on branches (`feat/banzhaf-knn`, `feat/banzhaf-svm`, `feat/svm-evaluation`) and open pull requests to `main`. Don't regenerate splits inside methods; all scoring functions consume the shared data bundle. Commit source and tests, not virtual environments, upstream copies, raw datasets, or generated results. Include a command to reproduce results in PR descriptions.
