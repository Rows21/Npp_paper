"""Tune four leakage-safe classifiers and evaluate the CV winner on a holdout."""

from __future__ import annotations

import argparse
import html
import importlib.metadata
import json
import platform
from pathlib import Path
from time import perf_counter

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from joblib import parallel_backend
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
from sklearn.model_selection import GridSearchCV, ParameterGrid, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


SCORING = {
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "precision": make_scorer(precision_score, pos_label=1, zero_division=0),
    "recall": make_scorer(recall_score, pos_label=1, zero_division=0),
    "f1": make_scorer(f1_score, pos_label=1, zero_division=0),
}
PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "catboost", "matplotlib", "joblib")


def load_split(seed: int = 42):
    """Return raw predictors and a stratified split; do not fit preprocessing here."""
    data = load_breast_cancer(as_frame=True)
    malignant_code = int(np.flatnonzero(data.target_names == "malignant")[0])
    X = data.data
    y = (data.target == malignant_code).astype("int64").rename("malignant")
    train_ids, test_ids = train_test_split(
        np.arange(len(y)), test_size=0.2, random_state=seed, stratify=y
    )
    return X, y, train_ids, test_ids


def build_search_spaces(seed: int = 42):
    """Every estimator receives its own, initially unfitted preprocessing pipeline."""
    def pipeline(classifier, scale=False):
        steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale:
            steps.append(("scaler", StandardScaler()))
        return Pipeline(steps + [("classifier", classifier)])

    return {
        "Random Forest": (
            pipeline(RandomForestClassifier(random_state=seed, n_jobs=1)),
            {
                "classifier__n_estimators": [200, 400],
                "classifier__max_depth": [None, 6],
                "classifier__min_samples_leaf": [1, 3],
                "classifier__max_features": ["sqrt", 0.7],
            },
        ),
        "SVM": (
            pipeline(SVC(random_state=seed), scale=True),
            [
                {
                    "classifier__kernel": ["linear"],
                    "classifier__C": [0.01, 0.1, 1, 10, 100],
                    "classifier__class_weight": [None, "balanced"],
                },
                {
                    "classifier__kernel": ["rbf"],
                    "classifier__C": [0.01, 0.1, 1, 10, 100],
                    "classifier__gamma": ["scale", 0.001, 0.01, 0.1],
                    "classifier__class_weight": [None, "balanced"],
                },
            ],
        ),
        "Logistic Regression": (
            pipeline(
                LogisticRegression(solver="liblinear", max_iter=10000, random_state=seed, n_jobs=1),
                scale=True,
            ),
            {
                "classifier__C": [0.001, 0.01, 0.1, 1, 10, 100],
                "classifier__penalty": ["l1", "l2"],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        "CatBoost": (
            pipeline(
                CatBoostClassifier(
                    loss_function="Logloss", random_seed=seed, verbose=False,
                    thread_count=1, allow_writing_files=False, task_type="CPU",
                )
            ),
            {
                "classifier__iterations": [200, 400],
                "classifier__depth": [4, 6],
                "classifier__learning_rate": [0.03, 0.1],
                "classifier__l2_leaf_reg": [3, 7],
            },
        ),
    }


def evaluate(estimator, X, y):
    """Positive class is always malignant; scores increase toward malignancy."""
    predictions = np.asarray(estimator.predict(X)).reshape(-1).astype(int)
    if hasattr(estimator, "decision_function"):
        scores = np.asarray(estimator.decision_function(X)).reshape(-1)
        score_type = "decision_function"
    else:
        positive_column = int(np.flatnonzero(estimator.classes_ == 1)[0])
        scores = estimator.predict_proba(X)[:, positive_column]
        score_type = "malignant_probability"
    matrix = confusion_matrix(y, predictions, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    metrics = {
        "roc_auc": roc_auc_score(y, scores),
        "average_precision": average_precision_score(y, scores),
        "accuracy": accuracy_score(y, predictions),
        "balanced_accuracy": balanced_accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, pos_label=1, zero_division=0),
        "recall_sensitivity": recall_score(y, predictions, pos_label=1, zero_division=0),
        "specificity": float(tn / (tn + fp)),
        "f1": f1_score(y, predictions, pos_label=1, zero_division=0),
        "confusion_matrix": matrix.tolist(),
        "confusion_matrix_order": ["benign (0)", "malignant (1)"],
        "true_negative": int(tn), "false_positive": int(fp),
        "false_negative": int(fn), "true_positive": int(tp),
        "score_type": score_type,
        "classification_report": classification_report(
            y, predictions, labels=[0, 1], target_names=["benign (0)", "malignant (1)"],
            output_dict=True, zero_division=0,
        ),
    }
    return metrics, predictions, scores


def write_json(path, value):
    def convert(item):
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(f"Cannot serialize {type(item)}")
    path.write_text(json.dumps(value, indent=2, default=convert, allow_nan=False), encoding="utf-8")


def save_plots(output_dir, comparison, winner_name, y_test, predictions, scores):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    labels = comparison["model"].to_numpy()
    axes[0, 0].barh(
        labels[::-1], comparison["cv_roc_auc_mean"].to_numpy()[::-1],
        xerr=comparison["cv_roc_auc_std"].to_numpy()[::-1], capsize=4,
        color="#287b99",
    )
    axes[0, 0].set(xlabel="Mean CV ROC-AUC (error bars: fold standard deviation)",
                   title="Training-only model comparison", xlim=(0.9, 1.01))
    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, labels=[0, 1], display_labels=["Benign (0)", "Malignant (1)"],
        ax=axes[0, 1], cmap="Blues", colorbar=False,
    )
    axes[0, 1].set_title(f"{winner_name}: independent test set")
    roc_display = RocCurveDisplay.from_predictions(y_test, scores, ax=axes[1, 0], name=winner_name)
    roc_display.line_.set_label(f"{winner_name} (AUC = {roc_auc_score(y_test, scores):.4f})")
    axes[1, 0].plot([0, 1], [0, 1], "--", color="gray")
    axes[1, 0].set_title("Test ROC curve (positive = malignant)")
    axes[1, 0].legend(loc="lower right")
    pr_display = PrecisionRecallDisplay.from_predictions(y_test, scores, ax=axes[1, 1], name=winner_name)
    pr_display.line_.set_label(f"{winner_name} (AP = {average_precision_score(y_test, scores):.4f})")
    axes[1, 1].axhline(np.mean(y_test), linestyle="--", color="gray", label="Test prevalence")
    axes[1, 1].legend()
    axes[1, 1].set_title("Test precision-recall curve")
    fig.savefig(output_dir / "evaluation.png", dpi=180)
    plt.close(fig)


def save_report(output_dir, results, comparison):
    metric_table = comparison[[
        "model", "candidates", "cv_roc_auc_mean", "cv_roc_auc_std",
        "cv_accuracy_mean", "cv_precision_mean", "cv_recall_mean", "cv_f1_mean",
    ]].to_html(index=False, float_format=lambda x: f"{x:.4f}")
    metrics = results["test_evaluation"]
    test_table = pd.DataFrame([
        {"Metric": key, "Value": metrics[key]}
        for key in ("roc_auc", "average_precision", "accuracy", "balanced_accuracy",
                    "precision", "recall_sensitivity", "specificity", "f1")
    ]).to_html(index=False, float_format=lambda x: f"{x:.6f}")
    params = "".join(
        f"<h3>{html.escape(row['model'])}</h3><pre>"
        f"{html.escape(json.dumps(row['best_parameters'], indent=2))}</pre>"
        for row in results["model_comparison"]
    )
    document = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><title>Breast cancer classification results</title>
<style>body{{font:16px/1.5 system-ui;max-width:1150px;margin:36px auto;padding:0 20px;color:#182c3a}}
table{{border-collapse:collapse;display:block;overflow:auto}}td,th{{padding:8px 12px;border:1px solid #ccd5dc}}
th{{background:#edf3f6}}pre{{background:#f4f6f8;padding:16px;overflow:auto}}img{{width:100%}}</style>
<h1>Breast cancer classification workflow</h1>
<p>Selected classifier: <strong>{html.escape(results['selected_model'])}</strong>.
Selection used training cross-validation ROC-AUC only; test data were used after selection.</p>
<h2>Data and method</h2>
<p>569 samples, 30 predictors; target 1 = malignant and 0 = benign. Seed {results['seed']}.
Stratified 80/20 split: 455 training samples and 114 test samples.
The dataset contains {results['dataset']['missing_values']} missing predictor values;
median imputation remains in every pipeline to support missing inputs.
Only SVM and Logistic Regression are standardized.</p>
<p>All classifiers use identical {results['cv_folds']}-fold shuffled, stratified training folds.
GridSearchCV clones and fits each complete pipeline inside each fold, including the imputer
and scaler. The best candidate per classifier maximizes mean ROC-AUC. The classifier with
highest mean ROC-AUC wins; exact cross-classifier ties use mean F1 and then model name.
The selected pipeline is refitted on the complete training partition before test evaluation.</p>
<h2>Cross-validation comparison</h2>{metric_table}
<p>The standard deviation describes variation across folds, not a confidence interval.
These scores were used for tuning and selection and may be optimistic; they are not nested
cross-validation estimates. The independent test evaluation below is the final assessment.</p>
<h2>Independent test evaluation</h2>{test_table}
<p>Precision, recall, F1, ROC-AUC and average precision use malignant as the positive class.
Class predictions use the estimator's default decision rule; no threshold was tuned on the test set.
Confusion matrix rows are actual classes and columns predicted classes, ordered benign, malignant:
<strong>{html.escape(str(metrics['confusion_matrix']))}</strong>.</p>
<p>Ranking scores: {html.escape(metrics['score_type'])}.
The test partition is a held-out subset of this dataset, not an external cohort.</p>
<img src="evaluation.png" alt="Cross-validation ROC-AUC comparison, test confusion matrix, ROC and precision-recall curves">
<h2>Best hyperparameters</h2>{params}
<h2>Artifacts and reproducibility</h2>
<p><a href="metrics.json">Full metrics and run metadata</a> ·
<a href="comparison.csv">CV comparison</a> · <a href="test_predictions.csv">Test predictions</a> ·
<a href="split_and_folds.json">Exact split and folds</a> ·
<a href="environment.lock.txt">Executed package versions</a></p>
<p>best_model.joblib contains the fitted preprocessing pipeline and selected classifier.
Full candidate-level results for every classifier are in cv_results/.</p>
<h2>Library references</h2>
<p><a href="https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html">Dataset loader</a> ·
<a href="https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GridSearchCV.html">GridSearchCV</a> ·
<a href="https://catboost.ai/en/docs/concepts/python-reference_catboostclassifier">CatBoostClassifier</a></p>
</html>"""
    (output_dir / "report.html").write_text(document, encoding="utf-8")


def run(output_dir: Path, seed: int = 42, cv_folds: int = 5, jobs: int = 4):
    if not 2 <= cv_folds <= 20:
        raise ValueError("cv_folds must be between 2 and 20")
    if jobs == 0 or jobs < -1:
        raise ValueError("jobs must be -1 or a positive integer")
    started = perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "cv_results").mkdir(exist_ok=True)
    X, y, train_ids, test_ids = load_split(seed)
    assert set(train_ids).isdisjoint(test_ids)
    X_train, y_train = X.iloc[train_ids], y.iloc[train_ids]
    # Test predictors and labels are not passed into any search or selection step.
    folds = list(StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed).split(X_train, y_train))
    write_json(output_dir / "split_and_folds.json", {
        "train_row_ids": train_ids.tolist(), "test_row_ids": test_ids.tolist(),
        "cv_folds": [
            {"train_row_ids": train_ids[train].tolist(), "validation_row_ids": train_ids[val].tolist()}
            for train, val in folds
        ],
    })
    spaces = build_search_spaces(seed)
    fitted = {}
    rows = []
    print(f"Data: {len(X_train)} training / {len(test_ids)} test; positive class = malignant", flush=True)
    for name, (pipeline, grid) in spaces.items():
        count = len(ParameterGrid(grid))
        print(f"Tuning {name}: {count} candidates x {cv_folds} folds", flush=True)
        search = GridSearchCV(
            pipeline, grid, scoring=SCORING, refit="roc_auc", cv=folds,
            n_jobs=jobs, pre_dispatch="n_jobs", error_score="raise", return_train_score=False,
        )
        model_started = perf_counter()
        with parallel_backend("loky", inner_max_num_threads=1):
            search.fit(X_train, y_train)
        elapsed = perf_counter() - model_started
        fitted[name] = search.best_estimator_
        idx = search.best_index_
        row = {"model": name, "candidates": count, "search_seconds": elapsed,
               "best_parameters": search.best_params_}
        for metric in SCORING:
            row[f"cv_{metric}_mean"] = float(search.cv_results_[f"mean_test_{metric}"][idx])
            row[f"cv_{metric}_std"] = float(search.cv_results_[f"std_test_{metric}"][idx])
        rows.append(row)
        slug = name.lower().replace(" ", "_")
        pd.DataFrame(search.cv_results_).to_csv(output_dir / "cv_results" / f"{slug}.csv", index=False)
        print(f"  Best CV ROC-AUC = {search.best_score_:.6f} ({elapsed:.1f}s)", flush=True)

    rows.sort(key=lambda row: (-row["cv_roc_auc_mean"], -row["cv_f1_mean"], row["model"]))
    winner_name = rows[0]["model"]
    winner = fitted[winner_name]
    comparison = pd.DataFrame(rows)
    comparison.assign(best_parameters=comparison["best_parameters"].map(json.dumps)).to_csv(
        output_dir / "comparison.csv", index=False
    )
    print(f"Selected {winner_name} from training CV; evaluating untouched test set", flush=True)
    X_test, y_test = X.iloc[test_ids], y.iloc[test_ids]
    metrics, predictions, scores = evaluate(winner, X_test, y_test)
    # Verify the final fitted transformations are based on the training partition.
    np.testing.assert_allclose(winner.named_steps["imputer"].statistics_, X_train.median().to_numpy())
    if "scaler" in winner.named_steps:
        imputed_train = winner.named_steps["imputer"].transform(X_train)
        np.testing.assert_allclose(winner.named_steps["scaler"].mean_, imputed_train.mean(axis=0))
    joblib.dump(winner, output_dir / "best_model.joblib")
    pd.DataFrame({
        "row_id": test_ids, "actual_malignant": y_test.to_numpy(),
        "predicted_malignant": predictions, metrics["score_type"]: scores,
    }).to_csv(output_dir / "test_predictions.csv", index=False)
    versions = {package: importlib.metadata.version(package) for package in PACKAGES}
    installed = sorted(
        f"{dist.metadata['Name']}=={dist.version}" for dist in importlib.metadata.distributions()
    )
    (output_dir / "environment.lock.txt").write_text("\n".join(installed) + "\n", encoding="utf-8")

    def class_counts(values):
        return {"benign_0": int((values == 0).sum()), "malignant_1": int((values == 1).sum())}

    results = {
        "seed": seed, "cv_folds": cv_folds, "jobs": jobs,
        "dataset": {"name": "Breast Cancer Wisconsin (Diagnostic)",
                    "samples": len(X), "features": X.shape[1], "feature_names": X.columns.tolist(),
                    "target_mapping": {"0": "benign", "1": "malignant"},
                    "missing_values": int(X.isna().sum().sum()), "class_counts": class_counts(y)},
        "split": {"training_samples": len(train_ids), "test_samples": len(test_ids),
                  "training_class_counts": class_counts(y_train), "test_class_counts": class_counts(y_test)},
        "selection_metric": "mean stratified training CV ROC-AUC",
        "selection_tiebreakers": ["mean CV F1 descending", "model name ascending"],
        "selection_score_caveat": "Tuning scores are not nested-CV generalization estimates.",
        "hyperparameter_grids": {name: grid for name, (_, grid) in spaces.items()},
        "model_comparison": rows, "selected_model": winner_name,
        "test_evaluation": metrics,
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "packages": versions},
    }
    save_plots(output_dir, comparison, winner_name, y_test, predictions, scores)
    results["elapsed_seconds"] = perf_counter() - started
    write_json(output_dir / "metrics.json", results)
    save_report(output_dir, results, comparison)
    print(comparison[["model", "cv_roc_auc_mean", "cv_roc_auc_std", "cv_recall_mean", "cv_f1_mean"]].to_string(index=False), flush=True)
    print("Test metrics: " + json.dumps({k: v for k, v in metrics.items() if isinstance(v, float)}), flush=True)
    print(f"Confusion matrix [benign, malignant]: {metrics['confusion_matrix']}", flush=True)
    print(f"Saved artifacts to {output_dir.resolve()} ({results['elapsed_seconds']:.1f}s)", flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=4, help="Parallel search workers; -1 uses all cores")
    args = parser.parse_args()
    run(args.output_dir, args.seed, args.cv_folds, args.jobs)
