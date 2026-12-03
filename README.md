# Feature Selection Benchmark

Code for a large-scale benchmark of **22 feature-selection methods** from four families (filter, embedded, wrapper and
metaheuristic) on **34 tabular classification datasets** (low-, medium- and high-dimensional, plus synthetic data with
known relevant features).

Author: **Mustafa Muwafak Alobaedy** (new.techology@hotmail.com)

## Methods
| Family | Methods |
|---|---|
| Baseline | All features, Random ranking |
| Filter | ANOVA-F, Chi-square, Mutual information, ReliefF, mRMR |
| Embedded | RF impurity importance, LightGBM gain, Permutation importance, SHAP, L1-logistic regression, Elastic Net |
| Wrapper | RFE (linear SVM), Sequential forward selection (p <= 100), Boruta |
| Metaheuristic | Binary GA, PSO, GWO, WOA, ACO (ACS-style), hybrid ACO-GA (equal budget: 20 agents x 30 iterations) |

## Protocol
* 2 x stratified 5-fold outer cross-validation; standardisation and feature selection are fitted on the training fold only.
* Five downstream classifiers: kNN, logistic regression, RBF-SVM, random forest, LightGBM.
* Rankers: accuracy at a grid of subset sizes, and a size k* chosen per classifier by inner 3-fold CV.
* Metrics: balanced accuracy, macro-F1, MCC, selection time, subset size, stability (Nogueira et al., 2018),
  recovery of the known relevant features on synthetic data.
* Statistics: Friedman test, Nemenyi critical-difference diagram, Wilcoxon signed-rank tests with Holm correction.

## Reproduce
```bash
pip install -r requirements.txt
python Code/datasets.py                 # download and cache the 34 datasets
bash Code/run_all.sh                    # full benchmark (resumable; one result file per task)
python Code/analyze.py                  # tables and figures -> Results/
python Code/eda.py                      # exploratory data analysis figure -> Results/eda/
```
The full run has 7,480 tasks (34 datasets x 22 methods x 10 folds). Finished tasks are skipped on restart.

## License
MIT License. Copyright (c) 2026 Mustafa Muwafak Alobaedy. See `LICENSE`.
