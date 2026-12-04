"""Reproducible, leakage-safe optimization of four breast-cancer classifiers."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import time

# Keep each fit single-threaded; parallelism belongs to the search layer.
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import catboost
from catboost import CatBoostClassifier
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.stats import loguniform
import sklearn
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    f1_score, make_scorer, precision_score, PrecisionRecallDisplay,
    recall_score, roc_auc_score, RocCurveDisplay,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


SEED = 42
SCORING = {
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "precision": make_scorer(precision_score, pos_label=1, zero_division=0),
    "recall": make_scorer(recall_score, pos_label=1, zero_division=0),
    "f1": make_scorer(f1_score, pos_label=1, zero_division=0),
}


def load_data():
    dataset = load_breast_cancer(as_frame=True)
    # sklearn's original coding is 0=malignant, 1=benign.
    malignant_code = list(dataset.target_names).index("malignant")
    target = (dataset.target == malignant_code).astype("int64").rename("malignant")
    return dataset.data, target


def split_data(features, target, seed=SEED):
    return train_test_split(
        features, target, test_size=0.20, random_state=seed, stratify=target,
    )


def build_candidates(seed=SEED):
    def pipeline(classifier, scale=False):
        steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale:
            steps.append(("scaler", StandardScaler()))
        return Pipeline(steps + [("classifier", classifier)])

    return {
        "RF": (
            pipeline(RandomForestClassifier(random_state=seed, n_jobs=1)),
            {
                "classifier__n_estimators": [150, 300, 500],
                "classifier__max_depth": [None, 3, 5, 8, 12],
                "classifier__min_samples_split": [2, 5, 10],
                "classifier__min_samples_leaf": [1, 2, 4],
                "classifier__max_features": ["sqrt", 0.5, 1.0],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        "SVM": (
            pipeline(SVC(cache_size=256, random_state=seed), scale=True),
            [
                {
                    "classifier__kernel": ["linear"],
                    "classifier__C": loguniform(1e-3, 1e3),
                    "classifier__class_weight": [None, "balanced"],
                },
                {
                    "classifier__kernel": ["rbf"],
                    "classifier__C": loguniform(1e-3, 1e3),
                    "classifier__gamma": loguniform(1e-5, 1e-1),
                    "classifier__class_weight": [None, "balanced"],
                },
            ],
        ),
        "LR": (
            pipeline(LogisticRegression(
                solver="lbfgs", max_iter=10000, random_state=seed,
            ), scale=True),
            {
                "classifier__C": loguniform(1e-4, 1e3),
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        "CatBoost": (
            pipeline(CatBoostClassifier(
                loss_function="Logloss", eval_metric="AUC", random_seed=seed,
                verbose=False, allow_writing_files=False, thread_count=1,
            )),
            {
                "classifier__iterations": [200, 400, 600],
                "classifier__depth": [3, 4, 5, 6, 8],
                "classifier__learning_rate": loguniform(0.02, 0.3),
                "classifier__l2_leaf_reg": loguniform(0.1, 30),
                "classifier__random_strength": [0.0, 0.5, 1.0],
                "classifier__auto_class_weights": ["None", "Balanced"],
            },
        ),
    }


def malignant_scores(model, features):
    if not np.array_equal(model.classes_, [0, 1]):
        raise ValueError("Expected classes [0=benign, 1=malignant].")
    if hasattr(model, "predict_proba"):
        return model.predict_proba(features)[:, 1], "malignant_probability", 0.5
    return model.decision_function(features), "malignant_decision_score", 0.0


def evaluate(model, features, target):
    predicted = model.predict(features)
    scores, score_kind, threshold = malignant_scores(model, features)
    tn, fp, fn, tp = confusion_matrix(target, predicted, labels=[0, 1]).ravel()
    metrics = {
        "roc_auc": roc_auc_score(target, scores),
        "average_precision": average_precision_score(target, scores),
        "accuracy": accuracy_score(target, predicted),
        "balanced_accuracy": balanced_accuracy_score(target, predicted),
        "precision": precision_score(target, predicted, zero_division=0),
        "recall_sensitivity": recall_score(target, predicted, zero_division=0),
        "specificity": float(tn / (tn + fp)),
        "f1": f1_score(target, predicted, zero_division=0),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "score_kind": score_kind,
        "default_decision_threshold": threshold,
        "classification_report": classification_report(
            target, predicted, labels=[0, 1], target_names=["benign", "malignant"],
            output_dict=True, zero_division=0,
        ),
    }
    predictions = pd.DataFrame({
        "sample_index": features.index,
        "actual_malignant": target.to_numpy(),
        "predicted_malignant": predicted,
        score_kind: scores,
    })
    return metrics, predictions, scores


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Not JSON serializable: {type(value)}")


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=json_default), encoding="utf-8")


def write_report(output, comparison, result):
    lines = [
        "# Breast Cancer Wisconsin classification results", "",
        "Target: **1 = malignant; 0 = benign**. All results use random seed "
        f"{result['configuration']['seed']}.", "",
        f"Split: {result['dataset']['train_samples']} training samples and "
        f"{result['dataset']['test_samples']} independent test samples, stratified by target.",
        "Median imputation is inside every pipeline. LR and SVM also use standardization "
        "inside the pipeline; each preprocessing step is fitted separately on each fold's training subset.",
        "",
        f"Each classifier searched {result['configuration']['search_iterations']} configurations "
        f"using the same {result['configuration']['cv_folds']} stratified folds. "
        "The selection metric was mean validation ROC AUC; all other metrics are descriptive.",
        "", "| Classifier | CV ROC AUC (mean ± SD) | CV accuracy | CV malignant recall | CV F1 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in comparison.to_dict("records"):
        lines.append(
            f"| {row['model']} | {row['mean_cv_roc_auc']:.4f} ± {row['std_cv_roc_auc']:.4f} "
            f"| {row['mean_cv_accuracy']:.4f} | {row['mean_cv_recall']:.4f} | {row['mean_cv_f1']:.4f} |"
        )
    test = result["test_evaluation"]
    lines += [
        "", f"Selected classifier: **{result['selected_model']}**. It was refitted on the "
        "entire training set before the test set was evaluated once.", "",
        "Selected hyperparameters:", "", "```json",
        json.dumps(result["best_parameters"][result["selected_model"]], indent=2, default=json_default),
        "```", "", "| Independent test metric | Value |", "| --- | ---: |",
    ]
    for name in ("roc_auc", "average_precision", "accuracy", "balanced_accuracy", "precision",
                 "recall_sensitivity", "specificity", "f1"):
        lines.append(f"| {name} | {test[name]:.4f} |")
    tn, fp = test["confusion_matrix"][0]
    fn, tp = test["confusion_matrix"][1]
    lines += [
        "", "Confusion matrix (rows = actual; columns = predicted):", "",
        "| | Predicted benign | Predicted malignant |", "| --- | ---: | ---: |",
        f"| Actual benign | {tn} | {fp} |", f"| Actual malignant | {fn} | {tp} |", "",
        f"Score type: `{test['score_kind']}`. Predictions use the estimator's default "
        f"threshold ({test['default_decision_threshold']}); no test-based threshold tuning was performed.",
        "", "The search scores were also used for hyperparameter and classifier selection, so these "
        "non-nested CV estimates can be optimistic. Fold SD describes fold variation, not a confidence "
        "interval. The untouched test set supplies the final independent estimate; its 114 observations "
        "limit precision. This is an educational benchmark, not clinical validation.",
        "", "![Model comparison and held-out test diagnostics](evaluation.png)", "",
    ]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run_workflow(output, iterations=24, folds=5, jobs=4, seed=SEED):
    if iterations < 1 or folds < 2 or jobs == 0:
        raise ValueError("iterations >= 1, folds >= 2, and jobs != 0 are required")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    features, target = load_data()
    x_train, x_test, y_train, y_test = split_data(features, target, seed)
    if folds > int(y_train.value_counts().min()):
        raise ValueError("CV folds exceed the minority-class training count")
    cv = list(StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed).split(x_train, y_train))
    save_json(output / "split_indices.json", {
        "train": x_train.index.tolist(), "test": x_test.index.tolist(),
        "cv_folds": [{"train": x_train.index[train].tolist(),
                      "validation": x_train.index[validation].tolist()}
                     for train, validation in cv],
    })
    rows, best_parameters, searches = [], {}, {}
    total_start = time.perf_counter()
    for name, (pipeline, space) in build_candidates(seed).items():
        print(f"Optimizing {name}: {iterations} candidates x {folds} folds", flush=True)
        started = time.perf_counter()
        search = RandomizedSearchCV(
            pipeline, space, n_iter=iterations, scoring=SCORING, refit="roc_auc",
            cv=cv, n_jobs=jobs, random_state=seed, error_score="raise",
            return_train_score=False, pre_dispatch="n_jobs",
        )
        search.fit(x_train, y_train)
        searches[name] = search
        best_parameters[name] = search.best_params_
        best_index = search.best_index_
        row = {"model": name, "search_seconds": time.perf_counter() - started}
        for metric in SCORING:
            for statistic in ("mean", "std"):
                row[f"{statistic}_cv_{metric}"] = float(
                    search.cv_results_[f"{statistic}_test_{metric}"][best_index]
                )
        rows.append(row)
        pd.DataFrame(search.cv_results_).to_csv(output / f"{name.lower()}_search_results.csv", index=False)
        print(f"  best CV ROC AUC = {search.best_score_:.6f}; {row['search_seconds']:.1f}s", flush=True)

    # Stable sort: an exact tie retains the fixed candidate order above.
    comparison = pd.DataFrame(rows).sort_values("mean_cv_roc_auc", ascending=False, kind="stable")
    comparison.to_csv(output / "model_comparison.csv", index=False)
    selected_name = str(comparison.iloc[0]["model"])
    selected_model = searches[selected_name].best_estimator_
    test_metrics, predictions, test_scores = evaluate(selected_model, x_test, y_test)
    predictions.to_csv(output / "test_predictions.csv", index=False)
    joblib.dump(selected_model, output / "best_pipeline.joblib")

    result = {
        "configuration": {"seed": seed, "test_size": 0.2, "cv_folds": folds,
                          "search_iterations": iterations, "n_jobs": jobs,
                          "selection_metric": "roc_auc", "nested_cv": False},
        "dataset": {
            "name": "Breast Cancer Wisconsin (Diagnostic)", "features": features.columns.tolist(),
            "samples": len(features), "feature_count": features.shape[1],
            "target_mapping": {"0": "benign", "1": "malignant"},
            "missing_values": int(features.isna().sum().sum()),
            "train_samples": len(x_train), "test_samples": len(x_test),
            "train_class_counts": {str(k): int(v) for k, v in y_train.value_counts().items()},
            "test_class_counts": {str(k): int(v) for k, v in y_test.value_counts().items()},
        },
        "selected_model": selected_name,
        "best_parameters": best_parameters,
        "comparison": comparison.to_dict("records"),
        "test_evaluation": test_metrics,
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "catboost": catboost.__version__, "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__,
                     "matplotlib": matplotlib.__version__, "joblib": joblib.__version__},
        "total_seconds": time.perf_counter() - total_start,
    }
    save_json(output / "results.json", result)

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes[0, 0].bar(comparison["model"], comparison["mean_cv_roc_auc"],
                   yerr=comparison["std_cv_roc_auc"], capsize=4, color="#236c98")
    axes[0, 0].set(ylim=(0.9, 1.01), ylabel="CV ROC AUC (mean ± fold SD)",
                   title="Optimized classifiers (training data)")
    RocCurveDisplay.from_predictions(y_test, test_scores, ax=axes[0, 1], name=selected_name)
    axes[0, 1].plot([0, 1], [0, 1], "--", color="gray")
    axes[0, 1].set_title("Independent test ROC curve")
    PrecisionRecallDisplay.from_predictions(y_test, test_scores, ax=axes[1, 0], name=selected_name)
    axes[1, 0].axhline(y_test.mean(), linestyle="--", color="gray", label="Malignant prevalence")
    axes[1, 0].set_title("Independent test precision-recall curve")
    ConfusionMatrixDisplay(np.array(test_metrics["confusion_matrix"]),
                           display_labels=["benign (0)", "malignant (1)"]).plot(
                               ax=axes[1, 1], colorbar=False, cmap="Blues")
    axes[1, 1].set_title(f"Independent test confusion matrix: {selected_name}")
    fig.tight_layout()
    fig.savefig(output / "evaluation.png", dpi=160)
    plt.close(fig)
    write_report(output, comparison, result)

    # Verify the persisted artifact, feature schema, and predictions round-trip exactly.
    restored = joblib.load(output / "best_pipeline.joblib")
    np.testing.assert_array_equal(restored.predict(x_test), predictions["predicted_malignant"])
    np.testing.assert_allclose(malignant_scores(restored, x_test)[0], test_scores, rtol=0, atol=0)
    assert set(x_train.index).isdisjoint(x_test.index)
    assert int(np.array(test_metrics["confusion_matrix"]).sum()) == len(y_test)
    print("\n" + comparison.to_string(index=False), flush=True)
    print(f"\nSelected: {selected_name}\nIndependent test metrics:\n"
          + json.dumps(test_metrics, indent=2), flush=True)
    print(f"\nArtifacts saved to {output.resolve()}", flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--iterations", type=int, default=24)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=SEED)
    options = parser.parse_args()
    run_workflow(options.output, options.iterations, options.folds, options.jobs, options.seed)
