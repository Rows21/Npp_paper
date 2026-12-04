"""Tune four classifiers without leaking preprocessing or held-out test data."""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import joblib

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".mplconfig"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from joblib import parallel_config
from scipy.stats import loguniform
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def load_data():
    data = load_breast_cancer(as_frame=True)
    malignant_label = int(np.flatnonzero(data.target_names == "malignant")[0])
    y = (data.target == malignant_label).astype(int).rename("malignant")
    return data.data, y


def split_data(X, y, seed=42):
    # Split raw features first: no fitted transformations precede this step.
    return train_test_split(X, y, test_size=0.20, stratify=y, random_state=seed)


def build_models(seed=42):
    def pipeline(model, scale=False):
        steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale:
            steps.append(("scaler", StandardScaler()))
        return Pipeline(steps + [("classifier", model)])

    # Estimators use one thread; the outer search parallelizes independent fits.
    return {
        "RF": (
            pipeline(RandomForestClassifier(random_state=seed, n_jobs=1)),
            {
                "classifier__n_estimators": [200, 400, 600],
                "classifier__max_depth": [None, 4, 8, 12],
                "classifier__min_samples_split": [2, 5, 10],
                "classifier__min_samples_leaf": [1, 2, 4],
                "classifier__max_features": ["sqrt", "log2", 0.5],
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
                    "classifier__gamma": loguniform(1e-4, 1e-1),
                    "classifier__class_weight": [None, "balanced"],
                },
            ],
        ),
        "LR": (
            # The default L2 regularization avoids deprecated penalty arguments.
            pipeline(LogisticRegression(max_iter=5000, random_state=seed), scale=True),
            {
                "classifier__C": loguniform(1e-4, 1e3),
                "classifier__class_weight": [None, "balanced"],
                "classifier__solver": ["lbfgs", "liblinear"],
            },
        ),
        "CatBoost": (
            pipeline(
                CatBoostClassifier(
                    loss_function="Logloss",
                    random_seed=seed,
                    verbose=False,
                    allow_writing_files=False,
                    thread_count=1,
                )
            ),
            {
                "classifier__iterations": [200, 400, 600],
                "classifier__depth": [3, 4, 5, 6],
                "classifier__learning_rate": loguniform(0.01, 0.2),
                "classifier__l2_leaf_reg": loguniform(1, 20),
                "classifier__auto_class_weights": ["None", "Balanced"],
            },
        ),
    }


SCORING = {
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "precision": make_scorer(precision_score, pos_label=1, zero_division=0),
    "recall": make_scorer(recall_score, pos_label=1, zero_division=0),
    "specificity": make_scorer(recall_score, pos_label=0, zero_division=0),
    "f1": make_scorer(f1_score, pos_label=1, zero_division=0),
}


def write_json(path, value):
    def convert(obj):
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"Cannot serialize {type(obj)}")

    path.write_text(json.dumps(value, indent=2, default=convert, allow_nan=False) + "\n", encoding="utf-8")


def positive_scores(model, X):
    if hasattr(model, "predict_proba"):
        column = int(np.flatnonzero(model.classes_ == 1)[0])
        return model.predict_proba(X)[:, column], "malignant_probability"
    # Binary SVC decision_function is oriented toward classes_[1] = malignant.
    if list(model.classes_) != [0, 1]:
        raise ValueError("Expected classes [0, 1] for decision scores")
    return model.decision_function(X), "malignant_decision_score"


def evaluate(model, X_test, y_test):
    prediction = np.asarray(model.predict(X_test)).ravel().astype(int)
    scores, score_kind = positive_scores(model, X_test)
    cm = confusion_matrix(y_test, prediction, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    metrics = {
        "roc_auc": roc_auc_score(y_test, scores),
        "average_precision": average_precision_score(y_test, scores),
        "accuracy": accuracy_score(y_test, prediction),
        "balanced_accuracy": balanced_accuracy_score(y_test, prediction),
        "precision": precision_score(y_test, prediction, zero_division=0),
        "recall": recall_score(y_test, prediction, zero_division=0),
        "specificity": tn / (tn + fp),
        "f1": f1_score(y_test, prediction, zero_division=0),
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_label_order": ["benign (0)", "malignant (1)"],
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "true_positives": tp,
        "score_kind": score_kind,
        "decision_rule": "Estimator default threshold; no threshold tuning on test data",
        "classification_report": classification_report(
            y_test, prediction, labels=[0, 1],
            target_names=["benign", "malignant"], output_dict=True, zero_division=0,
        ),
    }
    predictions = pd.DataFrame({
        "sample_index": X_test.index,
        "actual_malignant": np.asarray(y_test),
        "predicted_malignant": prediction,
        score_kind: scores,
    })
    return metrics, predictions, scores


def save_plots(comparison, y_test, predictions, scores, output):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(comparison["model"], comparison["mean_cv_roc_auc"],
            xerr=comparison["std_cv_roc_auc"], capsize=4)
    ax.invert_yaxis()
    ax.set(xlim=(0, 1.02), xlabel="Mean CV ROC-AUC (error bars: fold SD)",
           title="Model comparison on training folds")
    fig.tight_layout()
    fig.savefig(output / "cv_comparison.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions["predicted_malignant"], labels=[0, 1],
        display_labels=["Benign", "Malignant"], ax=axes[0], colorbar=False,
    )
    axes[0].set_title("Selected model: test confusion matrix")
    RocCurveDisplay.from_predictions(y_test, scores, pos_label=1, ax=axes[1])
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[1].set_title("Test ROC curve")
    PrecisionRecallDisplay.from_predictions(y_test, scores, pos_label=1, ax=axes[2])
    axes[2].axhline(np.mean(y_test), linestyle="--", color="gray", label="Prevalence")
    axes[2].legend()
    axes[2].set_title("Test precision-recall curve")
    fig.tight_layout()
    fig.savefig(output / "test_evaluation.png", dpi=160)
    plt.close(fig)


def run(output, seed=42, n_iter=24, folds=5, jobs=4):
    started = time.perf_counter()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "cv_results").mkdir(exist_ok=True)
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y, seed)
    cv = list(StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed).split(X_train, y_train))
    write_json(output / "split_indices.json", {
        "train_indices": X_train.index.tolist(),
        "test_indices": X_test.index.tolist(),
        "cv_folds": [
            {"train_indices": X_train.index[train].tolist(),
             "validation_indices": X_train.index[valid].tolist()}
            for train, valid in cv
        ],
    })
    print(f"Raw split: {len(X_train)} train / {len(X_test)} test; malignant=1", flush=True)
    searches, rows, parameters = {}, [], {}
    for name, (pipeline, space) in build_models(seed).items():
        print(f"\nTuning {name}: {n_iter} candidates x {folds} folds", flush=True)
        search = RandomizedSearchCV(
            pipeline, param_distributions=space, n_iter=n_iter, scoring=SCORING,
            refit="roc_auc", cv=cv, random_state=seed, n_jobs=jobs,
            pre_dispatch=jobs, error_score="raise", return_train_score=False, verbose=1,
        )
        with parallel_config(backend="loky", inner_max_num_threads=1):
            search.fit(X_train, y_train)
        searches[name] = search
        parameters[name] = search.best_params_
        pd.DataFrame(search.cv_results_).to_csv(output / "cv_results" / f"{name}.csv", index=False)
        row = {"model": name, "candidates": len(search.cv_results_["params"])}
        for metric in SCORING:
            for stat in ("mean", "std"):
                row[f"{stat}_cv_{metric}"] = float(
                    search.cv_results_[f"{stat}_test_{metric}"][search.best_index_]
                )
        rows.append(row)
        print(f"{name}: best mean CV ROC-AUC = {search.best_score_:.6f}", flush=True)

    # Stable tie handling preserves RF, SVM, LR, CatBoost order; test data is unused.
    comparison = pd.DataFrame(rows).sort_values("mean_cv_roc_auc", ascending=False, kind="stable")
    comparison.to_csv(output / "cv_comparison.csv", index=False)
    winner = comparison.iloc[0]["model"]
    best_model = searches[winner].best_estimator_  # Already refitted on all training rows.
    write_json(output / "best_parameters.json", parameters)
    print(f"\nSelected {winner} using CV only. Evaluating the independent test set.", flush=True)
    metrics, predictions, scores = evaluate(best_model, X_test, y_test)
    metrics["selected_model"] = winner
    metrics["n_test"] = len(y_test)
    write_json(output / "test_metrics.json", metrics)
    predictions.to_csv(output / "test_predictions.csv", index=False)
    pd.DataFrame(metrics["classification_report"]).T.to_csv(output / "classification_report.csv")
    pd.DataFrame(metrics["confusion_matrix"], index=["actual_benign", "actual_malignant"],
                 columns=["predicted_benign", "predicted_malignant"]).to_csv(output / "confusion_matrix.csv")
    joblib.dump(best_model, output / "best_model.joblib", compress=3)
    save_plots(comparison, y_test, predictions, scores, output)
    metadata = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed, "folds": folds, "candidates_per_model": n_iter, "parallel_jobs": jobs,
        "selection_metric": "mean_cv_roc_auc", "selected_model": winner,
        "selection_tie_break": "First in RF, SVM, LR, CatBoost order",
        "target_mapping": {"0": "benign", "1": "malignant"},
        "original_sklearn_target_mapping": {"0": "malignant", "1": "benign"},
        "n_samples": len(X), "n_features": X.shape[1],
        "n_train": len(X_train), "n_test": len(X_test),
        "train_class_counts": {str(k): int(v) for k, v in y_train.value_counts().items()},
        "test_class_counts": {str(k): int(v) for k, v in y_test.value_counts().items()},
        "missing_feature_values": int(X.isna().sum().sum()),
        "feature_names": X.columns.tolist(),
        "python_version": platform.python_version(),
        "package_versions": {p: version(p) for p in
                             ["numpy", "pandas", "scipy", "scikit-learn", "catboost", "matplotlib", "joblib"]},
        "elapsed_seconds": time.perf_counter() - started,
        "cv_interpretation": "CV scores were used for tuning and selection and can be optimistic; test scores are held out.",
    }
    write_json(output / "run_metadata.json", metadata)
    report = [
        "Breast Cancer Wisconsin classification experiment",
        "Target: 1 = malignant; 0 = benign",
        f"Split: {len(X_train)} training / {len(X_test)} test samples; random seed {seed}",
        f"Search: {n_iter} randomized candidates per model; {folds}-fold stratified CV",
        "All imputation and scaling fitted inside fold-specific pipelines.",
        "", comparison[["model", "mean_cv_roc_auc", "std_cv_roc_auc", "mean_cv_recall", "mean_cv_f1"]].to_string(index=False),
        "", f"Selected by mean CV ROC-AUC: {winner}",
        f"Best parameters: {json.dumps(parameters[winner])}", "", "Independent test results:",
        *[f"{name}: {metrics[name]:.6f}" for name in SCORING],
        f"Confusion matrix [[TN, FP], [FN, TP]]: {metrics['confusion_matrix']}",
        "", "CV results are tuning/selection scores, not unbiased generalization estimates.",
        "The independent test partition comes from the same dataset; no external cohort was evaluated.",
        f"Elapsed: {metadata['elapsed_seconds']:.1f} seconds",
    ]
    (output / "report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n" + "\n".join(report), flush=True)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-iter", type=int, default=24)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.n_iter < 1 or args.folds < 2 or args.jobs < 1:
        parser.error("n-iter and jobs must be positive; folds must be at least 2")
    run(args.output, args.seed, args.n_iter, args.folds, args.jobs)
