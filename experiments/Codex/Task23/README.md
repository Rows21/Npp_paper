# Multi-classifier optimization workflow

This project executes Random Forest, SVM, Logistic Regression and CatBoost using existing scikit-learn and CatBoost modules. It selects a classifier using training data and evaluates the selected pipeline on an independent test partition.

## Run

Python 3.12 was used. From this directory:

```powershell
python -m pip install -r requirements.txt
python -m unittest -v test_workflow
python classification_workflow.py
python verify_results.py
```

The existing environment on this machine already contains the required packages. Its executable is:

```powershell
& 'C:\Users\RW\AppData\Local\Programs\Orange\python.exe' classification_workflow.py
```

The default run uses seed 42, 12 randomized configurations, five outer folds, three inner folds, and eight parallel search workers. Each estimator uses one thread. A fresh output directory is required to keep earlier results intact:

```powershell
python classification_workflow.py --seed 42 --n-iter 12 --outer-folds 5 --inner-folds 3 --jobs 8 --output results_repeated
```

## Protocol

1. Load `sklearn.datasets.load_breast_cancer` and recode its original target to `1 = malignant`, `0 = benign`.
2. Reserve 20% of the 569 samples using stratified `train_test_split(random_state=42)`. This produces 455 training rows and 114 test rows.
3. Build a `Pipeline` for each classifier. All pipelines use median `SimpleImputer`; Logistic Regression and SVM also use `StandardScaler`. There are no preprocessing fits before splitting or outside the search pipeline.
4. On training data, compare the four classifiers with the same five stratified outer folds. Inside each outer training fold, `RandomizedSearchCV` evaluates 12 configurations with three stratified inner folds, maximizing ROC-AUC. It refits the chosen configuration on the outer training fold before scoring the untouched outer validation fold. Each inner validation fold receives transformations fitted on its inner training fold.
5. Rank classifiers by mean outer-fold ROC-AUC. Exact ties use mean malignant recall, then alphabetical classifier name. The metric and tie rules are specified before test evaluation.
6. Tune the selected classifier again on all training data with a fresh three-fold randomized search, and refit its best pipeline on all 455 training samples.
7. Evaluate that fixed pipeline on the held-out 114 samples. Report ROC-AUC, average precision, accuracy, balanced accuracy, malignant precision/recall/F1, specificity, and confusion counts. Use the estimator's default prediction rule. SVM provides decision scores, not calibrated probabilities. The test set is never supplied to an optimizer, early-stopping callback, or threshold tuner.

The default execution fits 20 outer-fold searches (five per classifier) and one final selected-model search: 756 inner candidate fits plus 21 best-estimator refits. Search budget is configurable; a randomized search does not exhaust the entire parameter space or guarantee a global optimum.

## Search spaces

| Classifier | Hyperparameters |
| --- | --- |
| Random Forest | trees: 100/200/350; depth: unlimited/4/6/10/16; minimum split: 2/5/10; minimum leaf: 1/2/4; feature fraction: sqrt/log2/0.75; class weighting: none/balanced |
| SVM | kernel: linear or RBF; C: log-uniform 0.001–1000; RBF gamma: log-uniform 0.00001–0.1; class weighting: none/balanced |
| Logistic Regression | liblinear solver; L1/L2 penalty; C: log-uniform 0.0001–1000; class weighting: none/balanced |
| CatBoost | iterations: 150/250/400; depth: 3/4/5/6; learning rate: log-uniform 0.01–0.2; L2 leaf regularization: log-uniform 1–20; Bernoulli subsample: 0.7/0.85/1; random strength: 0/0.5/1; automatic class weighting: none/balanced |

## Outputs

- `results/report.html`: self-contained report, comparison table, ROC and precision-recall curves, confusion matrix, parameters and method references.
- `results/results.json`: complete summary, metrics, package versions, dataset fingerprint and configuration.
- `results/model_comparison.csv`: ranked nested-CV scores, including mean and sample SD.
- `results/outer_fold_metrics.csv`: fold scores and best hyperparameters for every classifier.
- `results/searches/`: full candidate-level inner-CV results for all 21 searches.
- `results/out_of_fold_predictions.csv`: one outer-validation prediction per training row per classifier.
- `results/test_predictions.csv`: held-out labels, predictions, and malignant scores for the selected classifier.
- `results/split_indices.json` and `results/outer_splits.json`: sample identifiers for partition auditing.
- `results/best_model.joblib`: fitted pipeline including preprocessing.
- `results/classification_report.json`: per-class test precision, recall, F1 and support.
- `results/verification.json`: audit of partitions, scores, model selection, and saved pipeline statistics.
- `results/cv_comparison.png` and `results/test_evaluation.png`: standalone charts.

To reuse the fitted pipeline, supply a DataFrame with the original 30 feature names and order:

```python
import joblib
from sklearn.datasets import load_breast_cancer

pipeline = joblib.load("results/best_model.joblib")
features = load_breast_cancer(as_frame=True).data.iloc[:2]
predictions = pipeline.predict(features)  # 1 = malignant, 0 = benign
```

The packaged dataset has no missing values, but the imputation path is exercised by tests with synthetic missing entries. Tests also check target orientation, partition integrity, fold-specific imputation/scaling statistics, and malignant-class metrics.

Outer-fold SD measures variability across folds and is not a confidence interval. Selecting the highest outer-CV score can still introduce selection optimism; only the reserved test partition provides the final independent evaluation. Close scores do not demonstrate statistical superiority. This dataset split is not an external clinical validation cohort.

## Method references

- [scikit-learn dataset documentation and original target encoding](https://scikit-learn.org/1.5/modules/generated/sklearn.datasets.load_breast_cancer.html)
- [scikit-learn guidance on pipelines and data leakage](https://scikit-learn.org/1.5/common_pitfalls.html)
- [scikit-learn nested cross-validation example](https://scikit-learn.org/1.5/auto_examples/model_selection/plot_nested_cross_validation_iris.html)
- [CatBoost training parameters](https://catboost.ai/docs/en/references/training-parameters/)
