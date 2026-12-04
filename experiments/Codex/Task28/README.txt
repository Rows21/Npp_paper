Breast Cancer Wisconsin classification workflow

Run from this directory using Python 3.12 or later:

    python -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements.txt
    .venv\Scripts\python.exe -m unittest -v test_workflow
    .venv\Scripts\python.exe classification_workflow.py --jobs 4

The executed environment in this workspace was created with uv. If using uv:

    uv venv --python 3.12 .venv
    uv pip install --python .venv\Scripts\python.exe -r requirements.txt

To reproduce the completed run with exact versions, install from
results/environment.lock.txt instead of requirements.txt. The lock records
transitive dependencies as well as the direct dependencies.

Method

* Load sklearn.datasets.load_breast_cancer and explicitly recode its original
  malignant label 0 to 1; benign becomes 0.
* Split raw data 80/20 with stratification and random_state=42: 455 training
  samples and 114 held-out test samples. No preprocessing is fitted here.
* Use one shared shuffled StratifiedKFold with five folds and seed 42.
* Each classifier has a Pipeline containing median imputation. SVM and Logistic
  Regression additionally contain StandardScaler. GridSearchCV fits the whole
  pipeline on each fold's training partition. No holdout or validation data are
  used to fit transformations.
* Search 16 Random Forest, 50 SVM, 24 Logistic Regression and 16 CatBoost
  configurations: 106 candidates and 530 fold fits, plus four training refits.
  Complete grids are in the script and results/metrics.json.
* Optimize and compare mean training CV ROC-AUC. Record average precision,
  accuracy, balanced accuracy, malignant precision, recall and F1 as secondary
  metrics. Cross-classifier exact ties use mean F1 and then model name.
* GridSearchCV refits each classifier's best pipeline on all training data.
  Select the winning algorithm from CV results and evaluate only that pipeline
  on the untouched test partition. Use default class decision rules without
  tuning a threshold against test labels.

SVM and Logistic Regression use decision scores for ranking metrics. Tree
classifiers use P(malignant). A decision score is not a probability. All positive
class metrics refer to malignant. Confusion matrix rows are actual labels,
columns predicted labels, in the order [benign (0), malignant (1)].

No missing values occur in the supplied dataset; median imputation is included
as requested and is exercised with synthetic missing data in the tests. The
training CV scores are tuning scores and may be optimistic. They are not nested
CV estimates. Fold standard deviations are not confidence intervals. The test
set is an independent held-out partition, not an external validation cohort.

Outputs

    results/report.html              Readable results, tables, charts and links
    results/metrics.json             Full metrics, grids, metadata and versions
    results/comparison.csv           Ranked CV comparison and best parameters
    results/cv_results/*.csv         Every candidate and its per-fold scores
    results/best_model.joblib        Fitted preprocessing and selected classifier
    results/test_predictions.csv     Row IDs, labels, predictions and scores
    results/split_and_folds.json     Exact dataset row IDs for each partition
    results/evaluation.png           Standalone comparison and evaluation figure
    results/environment.lock.txt    Exact installed dependencies for reproduction

Optional controls: --output-dir, --seed, --cv-folds, --jobs. The default run uses
four search workers with one thread per estimator and worker numerical library,
avoiding nested CPU oversubscription. CatBoost runs on CPU with file logging
disabled. The script raises on failed fits rather than silently omitting models.

Load the saved model and pass raw predictors in the original feature order:

    import joblib
    from sklearn.datasets import load_breast_cancer
    pipeline = joblib.load('results/best_model.joblib')
    data = load_breast_cancer(as_frame=True)
    predicted_malignant = pipeline.predict(data.data.iloc[:3])

The metrics.json feature_names field records the expected predictor schema.
