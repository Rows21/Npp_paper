# Multi-classifier breast cancer workflow

`classification_workflow.py` loads the Wisconsin Diagnostic dataset directly
from scikit-learn, maps **malignant to 1** and **benign to 0**, and reserves a
stratified 20% test split before model fitting. Seed 42 gives 455 training and
114 test records. All 30 predictors are used.

Every classifier has median imputation inside its scikit-learn `Pipeline`.
SVM and logistic regression also have `StandardScaler` inside the pipeline.
During search, these transformations are fitted separately on each fold's
training subset. The source dataset contains no missing values, but imputation
supports missing values at prediction time. This follows scikit-learn's
[guidance on preventing preprocessing leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage).

Five-fold shuffled stratified `GridSearchCV` uses the same folds for all four
classifiers, with mean ROC AUC as the selection metric:

| Model | Hyperparameter grid | Candidates |
|---|---|---:|
| Random Forest | trees: 200; depth: unlimited, 10; minimum leaf size: 1, 2 | 4 |
| SVM | RBF kernel; C: 0.1, 1, 10; gamma: scale, auto | 6 |
| Logistic Regression | L2 regularization, lbfgs solver; C: 0.01, 0.1, 1, 10 | 4 |
| CatBoost | iterations: 200, 400; depth: 4, 6; learning rate: 0.03, 0.1 | 8 |

The run performs 110 validation fits and four refits on the full training
partition. The highest mean CV ROC AUC wins; exact ties follow the table order.
Accuracy, precision, malignant recall, and F1 are also recorded for every
candidate. Search parallelism defaults to two jobs; each tree model uses one
internal worker to avoid nested parallelism. Failures raise an error.

Only the selected classifier is evaluated on the held-out test set, using its
default prediction rule. The test set never determines hyperparameters, model
selection, or a decision threshold. Reported metrics include accuracy,
malignant precision/recall/F1, specificity, ROC AUC, a classification report,
and a confusion matrix with actual rows and predicted columns ordered
`[benign, malignant]`.

CV results are tuning scores and can be optimistic after selection; the
held-out test set provides the final evaluation. Fold standard deviations are
descriptive, not confidence intervals. This small benchmark does not establish
clinical validity. No nested CV or threshold tuning is performed.

## Execute

From this directory in PowerShell:

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe classification_workflow.py
.\.venv\Scripts\python.exe -m pytest -q
```

Options: `--random-state 42`, `--n-jobs 2`, `--output-dir results`.
Alternatively create a virtual environment with Python's `venv` module and
install `requirements.txt` with pip.

## Saved artifacts

- `results/model_comparison.csv`: sorted CV means, AUC standard deviations,
  winning hyperparameters, candidate counts, and elapsed search times.
- `results/cv_results_*.csv`: every candidate's per-fold scores and aggregate
  statistics for each classifier.
- `results/evaluation.json`: final metrics, confusion matrix, classification
  report, split indices/counts, feature order, seed, and package versions.
- `results/test_predictions.csv`: original dataset index, true label,
  prediction, and probability of malignancy for each held-out record.
- `results/best_model.joblib`: fitted preprocessing and selected classifier.
- `results/test_evaluation.png`: test ROC, precision-recall, and confusion plots.
- `requirements-lock.txt`: exact package versions used for the executed run.

To predict with the saved pipeline in the same package environment:

```python
import joblib
from classification_workflow import load_data

model = joblib.load("results/best_model.joblib")
X, _ = load_data()
labels = model.predict(X.iloc[:2])
probability_malignant = model.predict_proba(X.iloc[:2])[:, 1]
```

The example demonstrates loading and prediction, not additional evaluation.

## Executed results (seed 42)

| Classifier | Mean CV ROC AUC | Fold SD |
|---|---:|---:|
| Logistic Regression | 0.995769 | 0.004666 |
| SVM | 0.994943 | 0.004964 |
| CatBoost | 0.994014 | 0.004482 |
| Random Forest | 0.988854 | 0.006954 |

Logistic Regression won with `C=1` and `solver="lbfgs"`. The 114-record test set
contained 72 benign and 42 malignant samples. Test accuracy was 0.964912,
precision 0.975000, malignant recall 0.928571, specificity 0.986111,
F1 0.951220, and ROC AUC 0.996032. The confusion matrix was
`[[71, 1], [3, 39]]`: 71 true negatives, 1 false positive, 3 false negatives,
and 39 true positives. Four focused tests passed.

The installed scikit-learn 1.9.1 warns that `SVC(probability=True)` is deprecated
but still supported. The exact environment is pinned in `requirements-lock.txt`;
use that file in place of `requirements.txt` to reproduce this run.
