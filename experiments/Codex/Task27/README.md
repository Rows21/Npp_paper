# Breast cancer classifier optimization

This project trains and tunes Random Forest, SVM, Logistic Regression, and CatBoost on `sklearn.datasets.load_breast_cancer`. The target is explicitly recoded to **1 = malignant, 0 = benign**.

## Run

Use Python 3.12 and the pinned packages in `requirements.txt`:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe classification_workflow.py --output-dir results
```

In this workspace, the installed environment is available at `E:\NPP\.venv\Scripts\python.exe`.

## Method

- A reproducible, stratified 80/20 split (seed 42) reserves 114 samples for final testing and 455 for training.
- Each classifier has its own scikit-learn `Pipeline` with median imputation. LR and SVM also have standardization. Every preprocessing step is fitted only to the training portion of each fold.
- `RandomizedSearchCV` evaluates 20 parameter combinations per classifier over the same five shuffled stratified folds: 400 validation fits in total, plus refits. It tunes tree structure and class weights for RF; kernel, C, gamma, and class weights for SVM; regularization strength/type and class weights for LR; and iterations, depth, learning rate, regularization, randomness, and class weights for CatBoost. LR uses `l1_ratio=0` or `1` for L2 or L1 regularization with liblinear.
- Mean validation ROC-AUC selects hyperparameters and the winning family. Ties are broken alphabetically by family name. Precision, recall, specificity, F1, accuracy, balanced accuracy, and average precision are also recorded. All positive-class metrics refer to malignant.
- Each search refits its best pipeline on the full training split. Only the winning pipeline is evaluated on the independent test split. Default prediction thresholds stay fixed; no test labels influence preprocessing, model choice, hyperparameters, or thresholds.
- SVM ROC-AUC and average precision use decision scores; these are not probabilities. Other classifiers use malignant probabilities.

The dataset contains no missing predictor values, but imputation remains part of every pipeline. Tests introduce missing values and extreme observations to verify fold-local fitting. The holdout is independent of training and selection, but comes from the same source dataset rather than an external cohort. Tuned CV scores can be optimistic; this is not nested cross-validation. Fold standard deviations are not confidence intervals. The finite randomized search does not establish a globally optimal classifier.

## Results and reproducibility

`results/report.txt` summarizes the executed comparison and final metrics. `model_comparison.csv` records all comparison metrics; `search_*.csv` records every searched configuration and fold score; `best_params_*.json` records each family's chosen parameters. `split_assignments.csv` records exact train/test membership and validation folds.

`test_metrics.json`, `test_predictions.csv`, `cv_comparison.png`, and `test_evaluation.png` provide final evaluation details. `run_metadata.json` includes seeds, dataset hash, class counts, feature names, package versions, and timings. `requirements-used.txt` records the executed package versions.

`best_pipeline.joblib` contains the trained winner and its fitted preprocessing. Load it only from a trusted source, with the recorded package versions, and pass the original 30 feature columns in the recorded order:

```python
import joblib
pipeline = joblib.load('results/best_pipeline.joblib')
prediction = pipeline.predict(new_feature_dataframe)  # 1 = malignant
```

Options include `--seed`, `--n-iter`, `--folds`, `--jobs`, and `--output-dir`. Defaults use two search workers and one thread per individual model to limit resource contention. Use a different output directory for each experiment to retain prior results.
