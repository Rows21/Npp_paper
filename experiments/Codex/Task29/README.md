# Breast Cancer Wisconsin classification workflow

An executable Python workflow using scikit-learn and CatBoost. The target is recoded to **1 = malignant, 0 = benign**.

The stratified 80/20 split reserves 114 of 569 observations for final evaluation. All four classifiers use median imputation inside a scikit-learn pipeline. Logistic Regression and SVM also standardize inside their pipelines. Thus, preprocessing is fitted using only each fold's training observations during search.

Each model uses `RandomizedSearchCV` with 24 candidates, the same five shuffled stratified folds, and seed 42. The search tunes RF tree count, depth, split/leaf size, feature sampling and class weights; SVM kernel, C, gamma and class weights; LR C and class weights; and CatBoost iterations, depth, learning rate, L2 regularization, random strength and class weights. LR uses the default L2 regularization with the lbfgs solver.

The winning pipeline has the highest mean validation ROC AUC. Accuracy, balanced accuracy, precision, malignant recall, F1 and average precision are also collected. The search automatically refits each best pipeline on all training data. Only the selected classifier is evaluated on the test set, using the default decision threshold. SVM uses decision scores for ROC AUC and average precision; these scores are not probabilities.

These are non-nested CV searches, so the best CV scores can be optimistic after model selection. The separate test evaluation is the final independent estimate. No test-based hyperparameter, model or threshold selection is performed.

## Run

Use Python 3.12 and the dependencies pinned in `requirements.txt` (the exact versions used for this execution):

```powershell
python -m pip install -r requirements.txt
python -m unittest -v
python classification_workflow.py --iterations 24 --folds 5 --jobs 4
```

In this workspace, the existing environment already contains all dependencies:

```powershell
& 'E:\NPP\.venv\Scripts\python.exe' -m unittest -v
& 'E:\NPP\.venv\Scripts\python.exe' classification_workflow.py
```

Use `--output`, `--iterations`, `--folds`, `--jobs` and `--seed` to customize execution. A rerun performs a new experiment and overwrites files in the output directory; do not repeatedly select settings based on the held-out test results.

## Outputs

- `artifacts/report.md`: readable comparison, parameters, test metrics and confusion matrix.
- `artifacts/results.json`: full metrics, selected parameters, class counts, configuration and package versions.
- `artifacts/model_comparison.csv`: all classifiers' best validation means and standard deviations.
- `artifacts/*_search_results.csv`: every configuration, its parameters, fold metrics and rankings.
- `artifacts/split_indices.json`: original dataset row indices for the train/test split and validation folds.
- `artifacts/test_predictions.csv`: held-out labels, predictions and malignant scores.
- `artifacts/best_pipeline.joblib`: fitted preprocessing and winning classifier; load only trusted joblib files.
- `artifacts/evaluation.png`: model comparison, test ROC and precision-recall curves, and confusion matrix.

The unit tests check label semantics, reproducibility, disjoint stratified splitting, required pipeline structure and fold-specific imputation/scaling with synthetic missing values. The full run also verifies that saved and reloaded model predictions and scores match exactly.
