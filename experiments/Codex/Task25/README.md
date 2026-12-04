# Multi-classifier optimization workflow

Run the complete experiment with Python 3.12:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe workflow.py
.venv\Scripts\python.exe -m unittest -v
```

The workspace already contains an installed virtual environment. To repeat this
experiment there, run the final two commands. The dataset ships with scikit-learn;
execution does not need a data download. `requirements-lock.txt` records all
installed dependencies for reproducing the execution environment.

## Method

`workflow.py` uses scikit-learn's built-in dataset, preprocessing, pipeline, search,
and evaluation modules, together with `CatBoostClassifier`.

- Recode the original target explicitly: **1 = malignant, 0 = benign**.
- Split the raw data with an 80/20 stratified split and random seed 42:
  455 training rows and 114 independent test rows, with all 30 predictors.
- Put median imputation inside every model pipeline. Add standardization for
  Logistic Regression and SVM. RF and CatBoost receive imputed features without
  standardization. The original dataset has no missing feature values; imputation
  is still present and is verified using missing values in the checks.
- Use identical shuffled, stratified five-fold training splits for all four
  classifiers. Fit every preprocessing step using only each fold's training rows.
- Run `RandomizedSearchCV` with 24 candidates per classifier, seed 42, and four
  parallel workers. Each estimator uses one thread. This is 480 validation fits
  plus four refits on the full training partition.
- Select each classifier's parameters and then the overall winner by highest
  mean CV ROC-AUC. Exact ties use RF, SVM, LR, CatBoost order. Also record
  average precision, accuracy, balanced accuracy, malignant precision, recall,
  F1, and benign specificity for each candidate. Fold standard deviations are
  descriptive variability, not confidence intervals.
- Evaluate only the winner on the independent test partition, using the fitted
  training pipeline and default classifier decision threshold. Never use the
  test partition to choose a classifier, parameters, calibration, or threshold.
  SVM uses its decision function for ranking metrics; its scores are not
  probabilities. Other classifiers use malignant probabilities.

| Classifier | Tuned hyperparameters |
| --- | --- |
| RF | Number of trees, depth, minimum split/leaf sizes, feature sampling, class weights |
| SVM | Linear/RBF kernel, C, RBF gamma, class weights |
| LR | C, solver (L2 with lbfgs/liblinear), class weights |
| CatBoost | Iterations, depth, learning rate, L2 leaf regularization, automatic class weights |

The full search ranges are in `build_models()` in `workflow.py`. Search options
are configurable, for example:

```powershell
.venv\Scripts\python.exe workflow.py --n-iter 48 --folds 5 --jobs 4 --output results_larger
```

## Outputs

`results/report.txt` summarizes the completed experiment. Additional artifacts:

- `cv_comparison.csv`: model ranking and mean/SD for all eight CV metrics,
  at each classifier's best ROC-AUC configuration.
- `cv_results/*.csv`: full search results, parameters, individual fold scores,
  ranks, and timing for all candidates.
- `best_parameters.json`: selected hyperparameters for each classifier.
- `test_metrics.json`, `classification_report.csv`, `confusion_matrix.csv`, and
  `test_predictions.csv`: winner's held-out evaluation, including malignant
  false negatives. Confusion matrix rows are actual labels and columns are
  predicted labels, ordered benign then malignant: `[[TN, FP], [FN, TP]]`.
- `best_model.joblib`: complete fitted winner pipeline, including preprocessing.
- `cv_comparison.png` and `test_evaluation.png`: comparison, confusion matrix,
  ROC curve, and precision-recall curve.
- `split_indices.json` and `run_metadata.json`: auditable dataset row partitions,
  fold membership, seeds, feature order, class counts, and software versions.

CV scores are used for tuning and model selection and may be optimistic; they
are not nested-CV estimates. The test scores provide the final held-out estimate.
The independent test set is a partition of this dataset, not an external cohort.
The finite search identifies the best tested configuration, not a guaranteed
global optimum. This experiment does not establish clinical suitability.

## Load the selected pipeline

```python
import joblib
from workflow import load_data

model = joblib.load("results/best_model.joblib")
X, _ = load_data()
predictions = model.predict(X.iloc[:3])  # 1 = malignant, 0 = benign
```

Supply new samples with the same named predictors and units. The example above
demonstrates inference; evaluation results come only from the held-out partition.

The checks cover target inversion, stratification and partition isolation,
fold-specific imputer/scaler statistics on data with missing values, all four
classifiers' missing-value handling, positive-class metric semantics, and saved
pipeline/metric reproducibility after a completed run.

References: [dataset and target labels](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html),
[randomized cross-validation search](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.RandomizedSearchCV.html),
[preprocessing leakage prevention](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage).
