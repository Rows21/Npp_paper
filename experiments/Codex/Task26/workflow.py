"""Tune four classifiers without exposing the held-out test set to selection."""

from __future__ import annotations

import argparse
import json
import platform
import time
from importlib.metadata import distributions, version
from pathlib import Path

import joblib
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


SCORING = {
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
}


def load_data(seed: int = 42):
    data = load_breast_cancer(as_frame=True)
    X = data.data
    # sklearn encodes malignant as 0. Explicitly reverse it for this task.
    malignant_code = list(data.target_names).index("malignant")
    y = (data.target == malignant_code).astype("int64").rename("malignant")
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)


def build_models(seed: int = 42):
    def pipeline(model, scale=False):
        steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale:
            steps.append(("scaler", StandardScaler()))
        return Pipeline(steps + [("classifier", model)])

    return {
        "RF": (
            pipeline(RandomForestClassifier(random_state=seed, n_jobs=1)),
            {
                "classifier__n_estimators": [200, 400, 600],
                "classifier__max_depth": [None, 4, 8, 12],
                "classifier__min_samples_leaf": [1, 2, 4],
                "classifier__max_features": ["sqrt", "log2", 0.5],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        "SVM": (
            pipeline(SVC(random_state=seed), scale=True),
            [
                {
                    "classifier__kernel": ["linear"],
                    "classifier__C": loguniform(1e-3, 1e3),
                    "classifier__class_weight": [None, "balanced"],
                },
                {
                    "classifier__kernel": ["rbf"],
                    "classifier__C": loguniform(1e-3, 1e3),
                    "classifier__gamma": loguniform(1e-5, 1),
                    "classifier__class_weight": [None, "balanced"],
                },
            ],
        ),
        "LR": (
            pipeline(LogisticRegression(max_iter=10000, random_state=seed), scale=True),
            {
                "classifier__C": loguniform(1e-4, 1e3),
                "classifier__solver": ["lbfgs", "liblinear"],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        "CatBoost": (
            pipeline(CatBoostClassifier(
                loss_function="Logloss", random_seed=seed, verbose=False,
                thread_count=1, allow_writing_files=False,
            )),
            {
                "classifier__iterations": [150, 300, 500],
                "classifier__depth": [3, 4, 5, 6, 7],
                "classifier__learning_rate": loguniform(0.02, 0.2),
                "classifier__l2_leaf_reg": loguniform(1, 10),
                "classifier__auto_class_weights": ["None", "Balanced"],
            },
        ),
    }


def optimize(X_train, y_train, *, seed=42, n_iter=24, folds=5, jobs=4, output):
    """Fit all candidate pipelines on training folds; never accept test data."""
    cv = list(StratifiedKFold(
        n_splits=folds, shuffle=True, random_state=seed
    ).split(X_train, y_train))
    # Persist original dataset row IDs so fold disjointness is reviewable.
    fold_manifest = [
        {"fold": i, "train_ids": X_train.index[tr].tolist(),
         "validation_ids": X_train.index[val].tolist()}
        for i, (tr, val) in enumerate(cv)
    ]
    write_json(output / "cv_folds.json", fold_manifest)
    summaries, searches = [], {}
    for name, (pipeline, space) in build_models(seed).items():
        print(f"Tuning {name}: {n_iter} candidates x {folds} folds", flush=True)
        start = time.perf_counter()
        search = RandomizedSearchCV(
            estimator=pipeline, param_distributions=space, n_iter=n_iter,
            scoring=SCORING, refit="roc_auc", cv=cv, random_state=seed,
            n_jobs=jobs, pre_dispatch=jobs, error_score="raise",
            return_train_score=False,
        )
        # Parallelize fits, with one thread inside each worker/estimator.
        with parallel_config(backend="loky", inner_max_num_threads=1):
            search.fit(X_train, y_train)
        elapsed = time.perf_counter() - start
        pd.DataFrame(search.cv_results_).to_csv(output / f"search_{name}.csv", index=False)
        idx = search.best_index_
        row = {"model": name, "seconds": elapsed,
               "best_params": json.dumps(search.best_params_, sort_keys=True)}
        for metric in SCORING:
            for statistic in ("mean", "std"):
                key = f"{statistic}_test_{metric}"
                row[f"cv_{metric}_{statistic}"] = float(search.cv_results_[key][idx])
        summaries.append(row)
        searches[name] = search
        print(f"  {name}: CV ROC-AUC {search.best_score_:.6f} ({elapsed:.1f}s)", flush=True)
    # Tie handling is declared in advance and uses only training CV metrics.
    comparison = pd.DataFrame(summaries).sort_values(
        ["cv_roc_auc_mean", "cv_recall_mean", "model"],
        ascending=[False, False, True], kind="stable",
    ).reset_index(drop=True)
    comparison.insert(0, "rank", np.arange(1, len(comparison) + 1))
    comparison.to_csv(output / "model_comparison.csv", index=False)
    winner = comparison.iloc[0]["model"]
    # RandomizedSearchCV has already refitted the winning parameters on all training rows.
    return winner, searches[winner], comparison


def evaluate(model, X_test, y_test):
    predictions = np.asarray(model.predict(X_test)).reshape(-1).astype(int)
    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(X_test)).reshape(-1)
        score_type = "decision_function"
    else:
        positive_idx = list(model.classes_).index(1)
        scores = model.predict_proba(X_test)[:, positive_idx]
        score_type = "malignant_probability"
    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()
    metrics = {
        "roc_auc": roc_auc_score(y_test, scores),
        "average_precision": average_precision_score(y_test, scores),
        "accuracy": accuracy_score(y_test, predictions),
        "balanced_accuracy": balanced_accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall_sensitivity": recall_score(y_test, predictions, zero_division=0),
        "specificity": float(tn / (tn + fp)),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "classification_report": classification_report(
            y_test, predictions, labels=[0, 1], target_names=["benign", "malignant"],
            output_dict=True, zero_division=0,
        ),
        "score_type": score_type,
    }
    prediction_table = pd.DataFrame({
        "sample_id": X_test.index, "y_true": y_test.to_numpy(),
        "y_pred": predictions, "malignant_score": scores,
    })
    return metrics, prediction_table


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_figures(comparison, metrics, predictions, winner, output, folds):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.errorbar(
        comparison["cv_roc_auc_mean"], comparison["model"],
        xerr=comparison["cv_roc_auc_std"], fmt="o", capsize=5,
    )
    ax.invert_yaxis()
    ax.set(xlabel="Mean validation ROC-AUC +/- fold standard deviation",
           title=f"Best candidate per classifier ({folds}-fold training CV)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output / "cv_comparison.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    ConfusionMatrixDisplay(
        np.array(metrics["confusion_matrix"]), display_labels=["benign (0)", "malignant (1)"]
    ).plot(ax=axes[0], colorbar=False, cmap="Blues")
    RocCurveDisplay.from_predictions(
        predictions.y_true, predictions.malignant_score, name=winner, ax=axes[1],
        plot_chance_level=True,
    )
    PrecisionRecallDisplay.from_predictions(
        predictions.y_true, predictions.malignant_score, name=winner, ax=axes[2],
        plot_chance_level=True,
    )
    fig.suptitle(f"{winner}: independent held-out test set; positive class = malignant")
    fig.tight_layout()
    fig.savefig(output / "test_evaluation.png", dpi=160)
    plt.close(fig)


def run(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    installed = sorted(f"{dist.metadata['Name']}=={dist.version}" for dist in distributions())
    (output / "environment.txt").write_text("\n".join(installed) + "\n", encoding="utf-8")
    started = time.perf_counter()
    X_train, X_test, y_train, y_test = load_data(args.seed)
    write_json(output / "split.json", {
        "train_ids": X_train.index.tolist(), "test_ids": X_test.index.tolist(),
        "target_mapping": {"0": "benign", "1": "malignant"},
    })
    print(f"Training: {len(y_train)}; independent test: {len(y_test)}; features: {X_train.shape[1]}", flush=True)
    winner, search, comparison = optimize(
        X_train, y_train, seed=args.seed, n_iter=args.n_iter,
        folds=args.folds, jobs=args.jobs, output=output,
    )
    # Freeze the selection before the first held-out prediction/evaluation.
    write_json(output / "selection.json", {
        "winner": winner, "criterion": "highest mean training CV ROC-AUC",
        "tie_breakers": ["highest mean CV malignant recall", "alphabetical model name"],
        "best_params": search.best_params_, "best_cv_roc_auc": search.best_score_,
        "test_used_for_selection": False,
    })
    metrics, predictions = evaluate(search.best_estimator_, X_test, y_test)
    predictions.to_csv(output / "test_predictions.csv", index=False)
    joblib.dump(search.best_estimator_, output / "best_pipeline.joblib")
    save_figures(comparison, metrics, predictions, winner, output, args.folds)
    report = {
        "winner": winner,
        "configuration": {"seed": args.seed, "test_fraction": 0.2,
                          "cv_folds": args.folds, "candidates_per_model": args.n_iter,
                          "search_jobs": args.jobs, "selection_metric": "roc_auc"},
        "dataset": {"samples": len(y_train) + len(y_test), "features": X_train.shape[1],
                    "feature_names": X_train.columns.tolist(),
                    "training_size": len(y_train), "test_size": len(y_test),
                    "training_class_counts": y_train.value_counts().sort_index().to_dict(),
                    "test_class_counts": y_test.value_counts().sort_index().to_dict(),
                    "training_missing_values": int(X_train.isna().sum().sum()),
                    "test_missing_values": int(X_test.isna().sum().sum())},
        "target_mapping": {"0": "benign", "1": "malignant"},
        "best_params": search.best_params_,
        "cv_comparison": comparison.to_dict(orient="records"),
        "test_metrics": metrics,
        "elapsed_seconds": time.perf_counter() - started,
        "versions": {"python": platform.python_version(), **{
            pkg: version(pkg) for pkg in ["numpy", "scipy", "pandas", "scikit-learn",
                                          "catboost", "matplotlib", "joblib"]}},
        "notes": [
            "All imputers and scalers are fitted inside CV pipelines, then on all training rows for refit.",
            "Only the selected model is evaluated on the independent 20% test set.",
            "CV scores are tuning/selection scores, not unbiased nested-CV generalization estimates.",
            "Fold standard deviations are descriptive, not confidence intervals.",
            "Recall, precision, F1 and average precision use malignant (1) as the positive class.",
            "Default estimator decision thresholds are retained; no test-based threshold tuning.",
            "SVM decision scores are not calibrated probabilities.",
            "This built-in dataset has no missing values; median imputation remains in every pipeline.",
        ],
    }
    write_json(output / "results.json", report)
    print(comparison[["model", "cv_roc_auc_mean", "cv_roc_auc_std", "cv_recall_mean"]].to_string(index=False))
    print(f"\nSelected: {winner}\nTest metrics:\n{json.dumps(metrics, indent=2)}", flush=True)
    print(f"\nArtifacts: {output}", flush=True)
    return report


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-iter", type=int, default=24)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.n_iter < 1 or args.folds < 2 or args.jobs < 1:
        parser.error("n-iter and jobs must be positive; folds must be at least 2")
    if args.folds > 170:
        parser.error("folds cannot exceed the minority training class size (170)")
    return args


if __name__ == "__main__":
    run(parse_args())
