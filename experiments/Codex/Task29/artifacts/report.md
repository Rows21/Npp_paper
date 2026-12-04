# Breast Cancer Wisconsin classification results

Target: **1 = malignant; 0 = benign**. All results use random seed 42.

Split: 455 training samples and 114 independent test samples, stratified by target.
Median imputation is inside every pipeline. LR and SVM also use standardization inside the pipeline; each preprocessing step is fitted separately on each fold's training subset.

Each classifier searched 24 configurations using the same 5 stratified folds. The selection metric was mean validation ROC AUC; all other metrics are descriptive.

| Classifier | CV ROC AUC (mean ± SD) | CV accuracy | CV malignant recall | CV F1 |
| --- | ---: | ---: | ---: | ---: |
| SVM | 0.9958 ± 0.0041 | 0.9670 | 0.9353 | 0.9545 |
| LR | 0.9957 ± 0.0047 | 0.9736 | 0.9529 | 0.9640 |
| CatBoost | 0.9942 ± 0.0055 | 0.9714 | 0.9471 | 0.9612 |
| RF | 0.9886 ± 0.0055 | 0.9538 | 0.9529 | 0.9392 |

Selected classifier: **SVM**. It was refitted on the entire training set before the test set was evaluated once.

Selected hyperparameters:

```json
{
  "classifier__C": 897.9855655182433,
  "classifier__class_weight": null,
  "classifier__gamma": 0.00016480446427978953,
  "classifier__kernel": "rbf"
}
```

| Independent test metric | Value |
| --- | ---: |
| roc_auc | 0.9931 |
| average_precision | 0.9902 |
| accuracy | 0.9737 |
| balanced_accuracy | 0.9643 |
| precision | 1.0000 |
| recall_sensitivity | 0.9286 |
| specificity | 1.0000 |
| f1 | 0.9630 |

Confusion matrix (rows = actual; columns = predicted):

| | Predicted benign | Predicted malignant |
| --- | ---: | ---: |
| Actual benign | 72 | 0 |
| Actual malignant | 3 | 39 |

Score type: `malignant_decision_score`. Predictions use the estimator's default threshold (0.0); no test-based threshold tuning was performed.

The search scores were also used for hyperparameter and classifier selection, so these non-nested CV estimates can be optimistic. Fold SD describes fold variation, not a confidence interval. The untouched test set supplies the final independent estimate; its 114 observations limit precision. This is an educational benchmark, not clinical validation.

![Model comparison and held-out test diagnostics](evaluation.png)
