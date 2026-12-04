BREAST CANCER CLASSIFICATION WORKFLOW

Uses existing scikit-learn and CatBoost modules for preprocessing, randomized
hyperparameter search, nested cross-validation, selection, and test evaluation.

Environment: Python 3.12. Install dependencies in an isolated environment:
    python -m pip install -r requirements.txt

Run checks:
    python -m unittest -v test_workflow

Run the full experiment (uses four concurrent search trials):
    python classification_workflow.py --output results

Audit outputs and reproduce saved-model test predictions:
    python verify_results.py results

The execution environment already includes the dependencies. Its Python is:
    C:\Users\RW\AppData\Local\Programs\Orange\python.exe
PowerShell example:
    & 'C:\Users\RW\AppData\Local\Programs\Orange\python.exe' classification_workflow.py --output results

Defaults: seed 42, stratified 80/20 holdout, 5 outer folds, 3 inner folds,
16 sampled hyperparameter configurations per search, and 5-fold final retuning.
Each search refits the best configuration by ROC-AUC. Four algorithms receive
the same number of candidates and matching validation partitions. Selection
uses mean outer-fold ROC-AUC, then average precision, then model name for ties.
There are 960 inner validation fits, 20 outer refits, 80 final validation fits,
and one final refit: 1,061 fits total at the default settings.

Target: 1=malignant and 0=benign, reversing the sklearn source encoding.
Training: 455 samples (170 malignant). Test: 114 samples (42 malignant).
Median imputation is inside every model pipeline. LR and SVM also standardize
inside the pipeline. The original dataset contains no missing feature values;
imputation makes the saved pipeline usable with missing future feature values.

Only the selected model is evaluated on the held-out test set. Thresholds are
not optimized. All estimators use their default predict rule: probability 0.5
for RF/LR/CatBoost and decision margin zero for SVM. SVM ROC-AUC and AP use its
decision margin consistently with sklearn scoring; probability metrics use its
Platt probabilities. The test split is independent within this dataset, not a
separately collected external cohort.

Open results/report.html for the complete comparison and test figures.
Other outputs: best_model.joblib (entire fitted pipeline), best_parameters.json,
model_comparison.csv, nested_cv_folds.csv, nested_cv_predictions.csv,
nested_cv_best_parameters.json, search_*_outer_*.csv, final_search.csv,
test_metrics.json, test_predictions.csv, classification_report.txt,
split_assignments.csv, experiment.json, run.log, and PNG figures.

Inference (feature columns and order must match experiment.json):
    import joblib
    model = joblib.load('results/best_model.joblib')
    predictions = model.predict(new_features)
    probabilities = model.predict_proba(new_features)[:, list(model.classes_).index(1)]

New runs require a new output directory, e.g. --output results_repeat.
--jobs controls parallel searches; underlying estimators use one thread.
Versions, data fingerprint, seed, and split assignments are recorded.
CV standard deviations describe five outer folds, not confidence intervals.
Treat very small differences between classifiers cautiously.
