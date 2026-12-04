# Multi-classifier breast cancer optimization

Executable Python workflow using existing scikit-learn, SciPy, and CatBoost modules to
compare Random Forest, SVM, Logistic Regression, and CatBoost on
`sklearn.datasets.load_breast_cancer`. The target is explicitly recoded as
**1 = malignant, 0 = benign**.

## Run

Use Python 3.12 and the pinned packages in `requirements.txt`:

```powershell
python -m pip install -r requirements.txt
python run_workflow.py --output results --seed 42 --n-iter 16 --jobs 4
python -m unittest discover -s tests -v
```

The available interpreter used for the supplied execution is:

```powershell
& 'C:\Users\RW\AppData\Local\Programs\Orange\python.exe' -u run_workflow.py --output results --seed 42 --n-iter 16 --jobs 4
```

Open `results/report.html` for the full executed report, tables, plots, and final
hyperparameters. Images are embedded, so this report can be shared as one file.
Default runs take a few minutes on this machine. `--n-iter` changes search effort;
use a separate output directory for additional experiments. Changing the seed or
search configuration can change the winner. Do not choose configurations using
the held-out test scores.

## Design

1. Load all 569 observations and 30 numeric features. Reverse sklearn's original
   target mapping. Reserve a stratified 20% test set (114 observations) before fitting.
2. On the 455 training observations, use the same five outer stratified folds for
   all algorithms. Within each outer training fold, tune 16 randomly sampled
   hyperparameter candidates using three inner stratified folds and ROC-AUC.
3. Fit median imputation inside every pipeline; standardize features inside the
   SVM and LR pipelines. RF and CatBoost use unscaled features. The data have no
   missing values; the imputer supports missing values in future inputs.
4. Compare outer validation metrics. Select the classifier with the highest mean
   outer ROC-AUC, breaking exact ties by lower SD and then model name. Report
   accuracy, balanced accuracy, malignant precision/recall/F1, specificity and
   average precision alongside ROC-AUC.
5. Tune the selected classifier again with the same 16-candidate, three-fold search
   on all training data. Refit the winning pipeline on the full training partition.
6. Evaluate this single selected classifier on the test partition, using default
   prediction thresholds. Save ROC/precision–recall curves, confusion matrix,
   classification report, metrics, and a stratified bootstrap ROC-AUC interval.

All random states are fixed. Search candidates and inner splits use seed 42 in
each outer fold for consistent candidate comparisons. Outer test observations
are never provided to inner searches. The held-out test set never selects a
classifier, hyperparameter, stopping iteration, or threshold. SVM uses decision
scores directly for ROC-AUC, so probability calibration is not needed. LR also
uses decision scores; probability outputs are saved separately when available.
All decision scores increase toward malignant. CatBoost uses numeric features
and CPU training; boosting iterations are tuned rather than early-stopped.

Each search uses four worker processes and one native thread per worker. RF and
CatBoost also restrict training to one thread per fit. No new ML algorithms or
optimization algorithms are implemented from scratch.

## Search spaces

| Classifier | Tuned hyperparameters |
| --- | --- |
| RF | trees: 150/250/400; depth: unrestricted/3/5/8/12; minimum split size: 2–10; minimum leaf size: 1–4; feature fraction: sqrt/log2/0.5; weights: none/balanced |
| SVM | linear or RBF kernel; C: log-uniform 0.001–1000; RBF gamma: log-uniform 0.00001–0.1; weights: none/balanced |
| LR | C: log-uniform 0.0001–1000; L1 or L2 penalty; weights: none/balanced; liblinear solver |
| CatBoost | iterations: 150/300/500; depth: 3/4/5/6; learning rate: log-uniform 0.015–0.2; L2 leaf regularization: log-uniform 1–20; random strength: uniform 0–2; weights: none/Balanced |

The default run executes 960 inner validation fits across the four algorithms,
20 outer-training refits, 48 final-search validation fits and one final refit:
1,029 total fits. The randomized search explores a bounded subset of each search
space; it does not prove a global optimum. Outer-fold SD is descriptive, not a
confidence interval. Selecting among four mean outer scores introduces selection
effects, so close scores do not establish statistical superiority. Final test
estimates are based on only 114 samples. The bootstrap interval conditions on
the trained model and does not include training or model-selection uncertainty.

## Files

- `run_workflow.py`: orchestration, nested CV, final evaluation, and report generation.
- `ml_workflow/data.py`: data loading, explicit target conversion, holdout split.
- `ml_workflow/models.py`: pipelines, estimators, search spaces and search factory.
- `ml_workflow/evaluation.py`: positive-class scores, metrics, bootstrap interval.
- `tests/test_workflow.py`: target/split/preprocessing tests plus executed-artifact checks.
- `results/report.html`: self-contained executed report.
- `results/summary.json`: winner, configuration, final parameters, test metrics,
  class counts, feature schema, dataset fingerprint, runtime, package versions.
- `results/model_comparison.csv`: mean and sample SD for every outer metric.
- `results/outer_fold_metrics.csv`: all 20 validation-fold results and best parameters.
- `results/outer_fold_predictions.csv`: one held-out training prediction per row per model.
- `results/search_*_fold*.csv`: complete candidate scores for all 20 searches.
- `results/final_search.csv`: candidate scores for final winner tuning.
- `results/data_split.csv`: original sample IDs, targets, and partition membership.
- `results/test_predictions.csv`: independent test predictions and malignant scores.
- `results/test_probabilities.csv`: malignant probabilities when the winner supports them.
- `results/best_model.joblib`: fitted pipeline, including preprocessing.
- `results/cv_comparison.png`, `results/test_evaluation.png`: exportable figures.

Load the saved pipeline with the same package versions, and supply all 30 original
feature columns in the order stored in `summary.json`:

```python
import joblib
from ml_workflow.data import load_data

model = joblib.load('results/best_model.joblib')
X, _ = load_data()
predictions = model.predict(X.iloc[:3])  # 1 = malignant, 0 = benign
```

The persisted model remains trained only on the training partition. This small
historical dataset benchmark does not establish clinical suitability.

## References

- [Dataset and original target labels](https://scikit-learn.org/1.5/modules/generated/sklearn.datasets.load_breast_cancer.html)
- [Preprocessing and data leakage](https://scikit-learn.org/1.5/common_pitfalls.html)
- [Nested cross-validation](https://scikit-learn.org/1.5/auto_examples/model_selection/plot_nested_cross_validation_iris.html)
- [CatBoost parameter tuning](https://catboost.ai/docs/en/concepts/parameter-tuning)
