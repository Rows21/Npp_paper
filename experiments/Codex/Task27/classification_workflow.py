"""Reproducible four-family classification search with an untouched test split.

Run: python classification_workflow.py --output-dir results
All selection uses training-only cross-validation; only the winner sees test data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
import catboost
from catboost import CatBoostClassifier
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
from threadpoolctl import threadpool_limits


def load_data():
    """Explicitly reverse sklearn's labels: malignant=1, benign=0."""
    dataset = load_breast_cancer(as_frame=True)
    malignant_index = int(np.flatnonzero(dataset.target_names == "malignant")[0])
    y = (dataset.target == malignant_index).astype("int64").rename("malignant")
    return dataset.data, y


def split_indices(y, seed=42):
    return train_test_split(
        np.arange(len(y)), test_size=0.20, stratify=y, random_state=seed
    )


def build_candidates(seed=42):
    """Every learned preprocessing operation belongs inside the estimator."""
    def pipeline(model, scale=False):
        steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale:
            steps.append(("scaler", StandardScaler()))
        return Pipeline(steps + [("model", model)])

    return {
        "RF": (
            pipeline(RandomForestClassifier(random_state=seed, n_jobs=1)),
            {
                "model__n_estimators": [150, 300, 500],
                "model__max_depth": [None, 3, 5, 8],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": ["sqrt", 0.5, 1.0],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "SVM": (
            pipeline(SVC(random_state=seed, cache_size=256), scale=True),
            [
                {
                    "model__kernel": ["linear"],
                    "model__C": loguniform(1e-3, 1e3),
                    "model__class_weight": [None, "balanced"],
                },
                {
                    "model__kernel": ["rbf"],
                    "model__C": loguniform(1e-3, 1e3),
                    "model__gamma": loguniform(1e-5, 1),
                    "model__class_weight": [None, "balanced"],
                },
            ],
        ),
        "LR": (
            pipeline(
                LogisticRegression(solver="liblinear", max_iter=50000, random_state=seed),
                scale=True,
            ),
            {
                "model__C": loguniform(1e-4, 1e2),
                "model__l1_ratio": [0.0, 1.0],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "CatBoost": (
            pipeline(
                CatBoostClassifier(
                    loss_function="Logloss", random_seed=seed, verbose=False,
                    allow_writing_files=False, thread_count=1,
                )
            ),
            {
                "model__iterations": [150, 300, 500],
                "model__depth": [3, 4, 5, 6],
                "model__learning_rate": loguniform(0.01, 0.2),
                "model__l2_leaf_reg": loguniform(1, 20),
                "model__random_strength": [0, 0.5, 1],
                "model__auto_class_weights": ["None", "Balanced"],
            },
        ),
    }


def scorers():
    return {
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
        "accuracy": "accuracy",
        "balanced_accuracy": "balanced_accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "specificity": make_scorer(recall_score, pos_label=0, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
    }


def positive_scores(estimator, X):
    """A larger score always means more evidence for malignant (class 1)."""
    if hasattr(estimator, "predict_proba"):
        positive_column = int(np.flatnonzero(estimator.classes_ == 1)[0])
        return estimator.predict_proba(X)[:, positive_column], "malignant_probability"
    if not np.array_equal(estimator.classes_, [0, 1]):
        raise ValueError("Expected binary classes [0, 1] for decision_function.")
    return estimator.decision_function(X), "malignant_decision_function"


def evaluate(estimator, X_test, y_test):
    predictions = np.asarray(estimator.predict(X_test)).ravel().astype(int)
    scores, score_kind = positive_scores(estimator, X_test)
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    metrics = {
        "roc_auc": roc_auc_score(y_test, scores),
        "average_precision": average_precision_score(y_test, scores),
        "accuracy": accuracy_score(y_test, predictions),
        "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall_sensitivity": recall_score(y_test, predictions, zero_division=0),
        "specificity": float(tn / (tn + fp)),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_order": ["benign (0)", "malignant (1)"],
        "classification_report": classification_report(
            y_test, predictions, labels=[0, 1],
            target_names=["benign", "malignant"], output_dict=True, zero_division=0,
        ),
        "score_kind": score_kind,
    }
    return metrics, predictions, scores


def save_json(path, value):
    def convert(item):
        if isinstance(item, np.generic):
            return item.item()
        if isinstance(item, np.ndarray):
            return item.tolist()
        raise TypeError(f"Cannot serialize {type(item)}")
    path.write_text(json.dumps(value, indent=2, default=convert, allow_nan=False) + "\n", encoding="utf-8")


def save_plots(comparison, winner, y_test, predictions, scores, output):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(
        comparison["model"], comparison["cv_roc_auc_mean"],
        yerr=comparison["cv_roc_auc_std"], capsize=5, color="#386e9f",
    )
    ax.set(ylim=(0.85, 1.01), ylabel="Validation ROC-AUC (mean ± fold SD)",
           title="Training-only cross-validation: tuned candidates")
    fig.tight_layout()
    fig.savefig(output / "cv_comparison.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    RocCurveDisplay.from_predictions(y_test, scores, ax=axes[0], name=winner)
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    PrecisionRecallDisplay.from_predictions(y_test, scores, ax=axes[1], name=winner)
    axes[1].axhline(np.mean(y_test), color="black", linestyle="--", alpha=0.4)
    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, labels=[0, 1], display_labels=["Benign (0)", "Malignant (1)"],
        ax=axes[2], colorbar=False, cmap="Blues",
    )
    fig.suptitle(f"Independent test set — {winner}; positive class = malignant")
    fig.tight_layout()
    fig.savefig(output / "test_evaluation.png", dpi=180)
    plt.close(fig)


def run(output_dir="results", seed=42, n_iter=20, folds=5, jobs=2):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    X, y = load_data()
    train_ids, test_ids = split_indices(y, seed)
    assert not np.intersect1d(train_ids, test_ids).size
    X_train, X_test = X.iloc[train_ids], X.iloc[test_ids]
    y_train, y_test = y.iloc[train_ids], y.iloc[test_ids]
    cv = list(StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed).split(X_train, y_train))
    scoring = scorers()

    # Preserve exact split assignments and folds for an auditable run.
    assignments = pd.DataFrame({"sample_id": np.arange(len(y)), "target": y, "split": "test", "cv_fold": -1})
    assignments.loc[train_ids, "split"] = "train"
    for fold_id, (fit_ids, valid_ids) in enumerate(cv):
        assert not np.intersect1d(fit_ids, valid_ids).size
        assignments.loc[train_ids[valid_ids], "cv_fold"] = fold_id
    assignments.to_csv(output / "split_assignments.csv", index=False)

    searches, rows = {}, []
    print(f"Train: {len(train_ids)}; test: {len(test_ids)}; positive class: malignant", flush=True)
    for name, (pipeline, parameters) in build_candidates(seed).items():
        print(f"Optimizing {name}: {n_iter} candidates × {folds} folds", flush=True)
        model_started = time.perf_counter()
        search = RandomizedSearchCV(
            pipeline, parameters, n_iter=n_iter, scoring=scoring, refit="roc_auc",
            cv=cv, random_state=seed, n_jobs=jobs, pre_dispatch=jobs,
            error_score="raise", return_train_score=False,
        )
        with threadpool_limits(limits=1):
            search.fit(X_train, y_train)
        searches[name] = search
        pd.DataFrame(search.cv_results_).to_csv(output / f"search_{name}.csv", index=False)
        save_json(output / f"best_params_{name}.json", search.best_params_)
        row = {"model": name, "search_seconds": time.perf_counter() - model_started}
        for metric in scoring:
            row[f"cv_{metric}_mean"] = float(search.cv_results_[f"mean_test_{metric}"][search.best_index_])
            row[f"cv_{metric}_std"] = float(search.cv_results_[f"std_test_{metric}"][search.best_index_])
        rows.append(row)
        print(f"  {name}: CV ROC-AUC {row['cv_roc_auc_mean']:.6f} ± {row['cv_roc_auc_std']:.6f}", flush=True)

    # Fixed alphabetical tie-break; absolutely no test-set input to selection.
    comparison = pd.DataFrame(rows).sort_values(
        ["cv_roc_auc_mean", "model"], ascending=[False, True], kind="stable"
    ).reset_index(drop=True)
    comparison.to_csv(output / "model_comparison.csv", index=False)
    winner = comparison.iloc[0]["model"]
    # RandomizedSearchCV already refitted each best pipeline on all training rows.
    best_model = searches[winner].best_estimator_
    metrics, predictions, scores = evaluate(best_model, X_test, y_test)
    joblib.dump(best_model, output / "best_pipeline.joblib")
    save_json(output / "test_metrics.json", {"selected_model": winner, **metrics})
    pd.DataFrame({
        "sample_id": test_ids, "true_malignant": y_test.to_numpy(),
        "predicted_malignant": predictions, "score": scores,
        "score_kind": metrics["score_kind"],
    }).to_csv(output / "test_predictions.csv", index=False)
    save_plots(comparison, winner, y_test, predictions, scores, output)

    versions = {
        "python": platform.python_version(), "numpy": np.__version__,
        "pandas": pd.__version__, "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__, "catboost": catboost.__version__,
        "matplotlib": matplotlib.__version__, "joblib": joblib.__version__,
    }
    metadata = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "sklearn.datasets.load_breast_cancer",
        "dataset_sha256": hashlib.sha256(X.to_numpy().tobytes() + y.to_numpy().tobytes()).hexdigest(),
        "features": list(X.columns), "target_mapping": {"benign": 0, "malignant": 1},
        "samples": len(X), "predictors": X.shape[1],
        "missing_values": int(X.isna().sum().sum()),
        "train_size": len(train_ids), "test_size": len(test_ids),
        "train_class_counts": {str(k): int(v) for k, v in y_train.value_counts().sort_index().items()},
        "test_class_counts": {str(k): int(v) for k, v in y_test.value_counts().sort_index().items()},
        "seed": seed, "cv_folds": folds, "search_candidates_per_model": n_iter,
        "search_jobs": jobs, "selection_metric": "mean CV ROC-AUC",
        "tie_break": "alphabetical model name", "selected_model": winner,
        "selected_parameters": searches[winner].best_params_,
        "threshold": "Estimator default: probability 0.5 or SVM decision score 0; not tuned",
        "cv_caveat": "CV scores were used for tuning and selection and can be optimistic; test data were held out until final evaluation.",
        "versions": versions, "total_seconds": time.perf_counter() - started,
    }
    save_json(output / "run_metadata.json", metadata)
    (output / "requirements-used.txt").write_text(
        "\n".join(f"{name}=={version}" for name, version in versions.items() if name != "python") + "\n",
        encoding="utf-8",
    )

    report = [
        "Breast cancer classification workflow", "",
        "Target: 1 = malignant, 0 = benign.",
        f"Stratified 80/20 split: {len(train_ids)} training and {len(test_ids)} independent test samples.",
        f"Search: {n_iter} candidates per family, {folds} identical stratified folds, seed {seed}.",
        "Median imputation in every pipeline; standardization in LR and SVM pipelines.",
        "Preprocessing is refitted on each fold's training subset.",
        "Selection: maximum mean CV ROC-AUC, alphabetical tie-break.", "",
        comparison[["model", "cv_roc_auc_mean", "cv_roc_auc_std", "cv_accuracy_mean", "cv_recall_mean", "cv_f1_mean"]].to_string(index=False),
        "", f"Selected model: {winner}",
        "Selected hyperparameters: " + json.dumps(searches[winner].best_params_, default=float),
        "", "Independent test performance (malignant is positive):",
    ]
    for metric in ["roc_auc", "average_precision", "accuracy", "balanced_accuracy", "precision", "recall_sensitivity", "specificity", "f1"]:
        report.append(f"  {metric}: {metrics[metric]:.6f}")
    report += [
        f"Confusion matrix [[TN, FP], [FN, TP]]: {metrics['confusion_matrix']}", "",
        "CV scores are tuning estimates and may be optimistic, not nested-CV estimates.",
        "The held-out 20% comes from the same dataset; it is not an external clinical cohort.",
        "Default prediction thresholds were fixed; no threshold tuning used test labels.",
        "Fold standard deviations describe fold variability, not confidence intervals.",
        f"Elapsed: {metadata['total_seconds']:.1f} seconds.",
    ]
    report_text = "\n".join(report) + "\n"
    (output / "report.txt").write_text(report_text, encoding="utf-8")
    print(report_text, flush=True)
    return metadata, comparison, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-iter", type=int, default=20)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.n_iter < 1 or args.folds < 2 or args.jobs < 1:
        parser.error("n-iter and jobs must be positive; folds must be at least 2")
    run(args.output_dir, args.seed, args.n_iter, args.folds, args.jobs)


if __name__ == "__main__":
    main()
