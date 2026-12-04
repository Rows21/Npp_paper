# Breast cancer classifier optimization

An executable workflow using scikit-learn and CatBoost. The target is **1 = malignant, 0 = benign**, explicitly reversed from `load_breast_cancer`'s original encoding.

## Recorded results

All four searches completed with 24 candidates and five folds each (480 validation fits plus four training-set refits). Seven verification tests passed.

| Classifier | Mean CV ROC-AUC | Fold standard deviation |
|---|---:|---:|
| Logistic regression (selected) | 0.995769 | 0.004666 |
| SVM | 0.995562 | 0.003772 |
| CatBoost | 0.994634 | 0.004781 |
| Random forest | 0.990299 | 0.005049 |

The selected logistic regression uses `C=1.4024971326600353`, `solver="lbfgs"`, L2 regularization, and no class weighting. On the independent 114-row test set, ROC-AUC is **0.994709**, accuracy **97.37%**, malignant precision **97.56%**, malignant recall **95.24%**, F1 **0.963855**, and specificity **98.61%**. The confusion matrix is `[[71, 1], [2, 40]]`: 71 true negatives, 1 false positive, 2 false negatives, and 40 true positives.

## Run

Python 3.12 was used for the recorded execution. From this directory in PowerShell:

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe workflow.py
.\.venv\Scripts\python.exe -m pytest -q
```

Alternatively, create a Python virtual environment with `python -m venv .venv` and install with `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`.

The workflow accepts `--seed`, `--n-iter`, `--folds`, `--jobs`, and `--output`. Defaults are seed 42, 24 search candidates per model, five folds, four concurrent fits, and `results/`. A fresh run overwrites artifacts in its output directory; use a distinct `--output` to retain earlier runs. For all recorded transitive dependency versions, install from `results/environment.txt` instead of `requirements.txt`.

## Method

1. Load 569 observations and 30 predictors; recode the target and make one reproducible stratified 80/20 split (455 training, 114 test).
2. Put median imputation inside **every** estimator pipeline. Add `StandardScaler` inside the LR and SVM pipelines. There are no missing values in this dataset, but imputation is included and verified on missing-valued data.
3. Run `RandomizedSearchCV` for RF, SVM, LR, and CatBoost on identical shuffled, stratified five-fold training partitions. Every candidate refits its entire pipeline separately on each fold's training portion. Estimators use one thread each to avoid nested parallelism.
4. Optimize mean validation ROC-AUC. Also record accuracy, balanced accuracy, malignant precision, malignant recall, malignant F1, and average precision. Exact ROC-AUC ties are broken by mean malignant recall and then model name.
5. Select the classifier using training CV results only. `refit="roc_auc"` fits each classifier's best configuration on all 455 training rows; retain the selected classifier's refitted pipeline. Save the selection before test prediction.
6. Evaluate only the selected classifier on the untouched test partition. Report ROC-AUC, average precision, accuracy, balanced accuracy, malignant precision/recall/F1, specificity, a classification report, and the confusion matrix. Rows of the confusion matrix are actual classes and columns are predicted classes, both ordered `[benign, malignant]`.

No early stopping, probability calibration, feature selection, or decision-threshold tuning uses the test partition. SVM uses its decision function for ROC-AUC and average precision; those scores are not probabilities. Other classifiers use malignant probabilities. Predicted labels use the estimators' default decision rules.

CV numbers are **tuning/selection scores**, and can be optimistic because they select hyperparameters and the classifier. They are not nested-CV estimates. Fold standard deviations describe variability across these five folds and are not confidence intervals. The independent test result is the final generalization check for this split; no further tuning follows it.

## Hyperparameter search

Each classifier receives 24 reproducible random candidates. Continuous ranges are log-uniform.

| Classifier | Parameters searched |
|---|---|
| RF | 200/400/600 trees; depth None/4/8/12; leaf minimum 1/2/4; features sqrt/log2/0.5; class weighting None/balanced |
| SVM | linear or RBF kernel; C 0.001–1000; RBF gamma 0.00001–1; class weighting None/balanced |
| LR | C 0.0001–1000; lbfgs/liblinear solver; class weighting None/balanced; L2 penalty |
| CatBoost | 150/300/500 iterations; depth 3/4/5/6/7; learning rate 0.02–0.2; L2 leaf regularization 1–10; automatic weighting None/Balanced |

## Outputs

The executed results are in `results/`:

- `results.json`: complete metrics, configuration, winning parameters, feature order, class counts, and package versions.
- `model_comparison.csv`: ranked CV comparison of all four optimized classifiers.
- `search_RF.csv`, `search_SVM.csv`, `search_LR.csv`, `search_CatBoost.csv`: every candidate, all fold scores, and fit timings.
- `selection.json`: classifier selection recorded before evaluating the test data.
- `split.json`, `cv_folds.json`: original dataset row IDs for split and fold auditing.
- `test_predictions.csv`: test row IDs, actual labels, predictions, and malignant scores.
- `best_pipeline.joblib`: fitted imputation, scaling when applicable, and winning classifier.
- `cv_comparison.png`, `test_evaluation.png`: classifier comparison and final confusion matrix/ROC/precision-recall plots.
- `environment.txt`: exact installed packages for the recorded run.

To use the persisted pipeline with raw features in the original 30-column order:

```python
import joblib
from sklearn.datasets import load_breast_cancer

model = joblib.load("results/best_pipeline.joblib")
X = load_breast_cancer(as_frame=True).data
labels = model.predict(X.iloc[:3])  # 1 = malignant, 0 = benign
```

Tests verify label semantics and stratification, exercise missing values in all four actual estimators, inspect fitted fold imputers/scalers against only their training rows, and audit the executed run's split, candidates, winner, serialized model, and predictions.

CatBoost 1.2.8 emits a scikit-learn estimator-tags deprecation warning with the pinned scikit-learn 1.7.2; training and scoring still work. Keep the supplied versions together when reproducing this run.

Implementation references: [scikit-learn's leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage), [RandomizedSearchCV](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.RandomizedSearchCV.html), and [CatBoost training parameters](https://catboost.ai/docs/en/references/training-parameters/common).
