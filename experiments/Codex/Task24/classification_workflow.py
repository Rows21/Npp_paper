"""Optimize four classifiers with fold-local preprocessing and a held-out test set."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RANDOM_STATE = 42
SCORING = "roc_auc"
METRICS = {name: name for name in ("roc_auc", "accuracy", "precision", "recall", "f1")}


@dataclass
class WorkflowResult:
    comparison: pd.DataFrame
    best_model_name: str
    best_model: Pipeline
    test_metrics: dict[str, float]
    X_test: pd.DataFrame
    y_test: pd.Series
    test_predictions: pd.DataFrame
    confusion: np.ndarray
    report: dict[str, Any]
    searches: dict[str, GridSearchCV]
    metadata: dict[str, Any]


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    """Invert sklearn's labels so that malignant is the positive class."""
    dataset = load_breast_cancer(as_frame=True)
    return dataset.data.copy(), (dataset.target == 0).astype(int).rename("malignant")


def build_searches(random_state: int = RANDOM_STATE, n_jobs: int = 2) -> dict[str, GridSearchCV]:
    """Each CV fit clones and fits the entire preprocessing/model pipeline."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    specifications = {
        "Random Forest": (
            RandomForestClassifier(random_state=random_state, n_jobs=1), False,
            {"n_estimators": [200], "max_depth": [None, 10], "min_samples_leaf": [1, 2]},
        ),
        "SVM": (
            SVC(probability=True, random_state=random_state), True,
            {"C": [0.1, 1, 10], "gamma": ["scale", "auto"], "kernel": ["rbf"]},
        ),
        "Logistic Regression": (
            LogisticRegression(max_iter=5000, random_state=random_state), True,
            {"C": [0.01, 0.1, 1, 10], "solver": ["lbfgs"]},
        ),
        "CatBoost": (
            CatBoostClassifier(verbose=False, random_seed=random_state,
                               allow_writing_files=False, thread_count=1), False,
            {"iterations": [200, 400], "depth": [4, 6], "learning_rate": [0.03, 0.1]},
        ),
    }
    searches = {}
    for name, (classifier, scale, grid) in specifications.items():
        steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale:
            steps.append(("scaler", StandardScaler()))
        steps.append(("classifier", classifier))
        searches[name] = GridSearchCV(
            Pipeline(steps), {f"classifier__{key}": values for key, values in grid.items()},
            scoring=METRICS, refit=SCORING, cv=cv, n_jobs=n_jobs,
            pre_dispatch="n_jobs", error_score="raise", return_train_score=False,
        )
    return searches


def _test_metrics(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    predictions = np.asarray(model.predict(X_test)).ravel()
    positive_column = int(np.flatnonzero(model.classes_ == 1)[0])
    probabilities = model.predict_proba(X_test)[:, positive_column]
    return _metrics(y_test, predictions, probabilities)


def _metrics(y_true, predictions, probabilities) -> dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "specificity": float(tn / (tn + fp)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
    }


def run_workflow(random_state: int = RANDOM_STATE, n_jobs: int = 2) -> WorkflowResult:
    """Select by training CV ROC AUC, then evaluate only the selected model."""
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=random_state,
    )
    searches = build_searches(random_state, n_jobs)
    rows = []
    for name, search in searches.items():
        print(f"Optimizing {name} with 5-fold stratified CV...", flush=True)
        start = perf_counter()
        search.fit(X_train, y_train)
        index = search.best_index_
        row = {
            "model": name,
            "cv_roc_auc": float(search.best_score_),
            "cv_roc_auc_std": float(search.cv_results_["std_test_roc_auc"][index]),
            "best_params": search.best_params_,
            "candidates": len(search.cv_results_["params"]),
            "search_seconds": perf_counter() - start,
        }
        for metric in ("accuracy", "precision", "recall", "f1"):
            row[f"cv_{metric}"] = float(search.cv_results_[f"mean_test_{metric}"][index])
        rows.append(row)
        print(f"  Best CV ROC AUC: {search.best_score_:.6f}", flush=True)

    # Stable sort gives deterministic insertion-order tie breaking.
    comparison = pd.DataFrame(rows).sort_values(
        "cv_roc_auc", ascending=False, kind="stable", ignore_index=True,
    )
    best_name = str(comparison.iloc[0]["model"])
    # GridSearchCV already refitted this pipeline on all 455 training records.
    best_model = searches[best_name].best_estimator_
    predictions = np.asarray(best_model.predict(X_test)).ravel().astype(int)
    positive_column = int(np.flatnonzero(best_model.classes_ == 1)[0])
    probabilities = best_model.predict_proba(X_test)[:, positive_column]
    test_predictions = pd.DataFrame({
        "sample_index": X_test.index, "actual": y_test.to_numpy(),
        "predicted": predictions, "probability_malignant": probabilities,
    })
    metadata = {
        "random_state": random_state, "test_size": 0.2, "cv_folds": 5,
        "selection_metric": SCORING, "positive_class": "malignant",
        "class_encoding": {"benign": 0, "malignant": 1},
        "n_features": X.shape[1], "feature_names": X.columns.tolist(),
        "n_train": len(X_train), "n_test": len(X_test),
        "train_class_counts": y_train.value_counts().sort_index().to_dict(),
        "test_class_counts": y_test.value_counts().sort_index().to_dict(),
        "missing_values": int(X.isna().sum().sum()),
        "train_indices": X_train.index.tolist(), "test_indices": X_test.index.tolist(),
        "python_version": platform.python_version(),
        "package_versions": {p: version(p) for p in
                             ("numpy", "pandas", "scikit-learn", "catboost", "joblib", "matplotlib")},
    }
    return WorkflowResult(
        comparison, best_name, best_model, _metrics(y_test, predictions, probabilities),
        X_test, y_test, test_predictions,
        confusion_matrix(y_test, predictions, labels=[0, 1]),
        classification_report(y_test, predictions, labels=[0, 1],
                              target_names=["benign", "malignant"], output_dict=True,
                              zero_division=0),
        searches, metadata,
    )


def save_results(result: WorkflowResult, output_dir: Path) -> None:
    """Persist the full pipeline, all search scores, and independent test outputs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    comparison = result.comparison.copy()
    comparison["best_params"] = comparison["best_params"].map(lambda x: json.dumps(x, sort_keys=True))
    comparison.to_csv(output_dir / "model_comparison.csv", index=False)
    result.test_predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    for name, search in result.searches.items():
        filename = name.lower().replace(" ", "_")
        pd.DataFrame(search.cv_results_).to_csv(output_dir / f"cv_results_{filename}.csv", index=False)
    summary = {
        **result.metadata, "best_model": result.best_model_name,
        "best_params": result.searches[result.best_model_name].best_params_,
        "test_metrics": result.test_metrics,
        "confusion_matrix_labels": ["benign (0)", "malignant (1)"],
        "confusion_matrix_rows": "actual", "confusion_matrix_columns": "predicted",
        "confusion_matrix": result.confusion.tolist(), "classification_report": result.report,
    }
    (output_dir / "evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    joblib.dump(result.best_model, output_dir / "best_model.joblib")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    scores = result.test_predictions["probability_malignant"]
    RocCurveDisplay.from_predictions(result.y_test, scores, ax=axes[0], name=result.best_model_name)
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    PrecisionRecallDisplay.from_predictions(result.y_test, scores, ax=axes[1], name=result.best_model_name)
    ConfusionMatrixDisplay(result.confusion, display_labels=["Benign", "Malignant"]).plot(
        ax=axes[2], colorbar=False,
    )
    fig.suptitle(f"Independent test set: {result.best_model_name} (n={len(result.y_test)})")
    fig.tight_layout()
    fig.savefig(output_dir / "test_evaluation.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument("--n-jobs", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    result = run_workflow(args.random_state, args.n_jobs)
    save_results(result, args.output_dir)
    print("\nCross-validation comparison (mean and standard deviation across folds):")
    print(result.comparison[["model", "cv_roc_auc", "cv_roc_auc_std", "cv_accuracy", "cv_recall"]].to_string(index=False))
    print(f"\nSelected classifier: {result.best_model_name}")
    print(f"Best parameters: {result.searches[result.best_model_name].best_params_}")
    print("Independent test metrics (positive class = malignant):")
    for metric, value in result.test_metrics.items():
        print(f"  {metric}: {value:.6f}")
    print(f"Confusion matrix, actual rows/predicted columns [benign, malignant]:\n{result.confusion}")
    print(f"Saved results to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
