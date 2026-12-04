"""Reproducible, leakage-safe comparison of RF, SVM, LR, and CatBoost."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import html
import json
import logging
import os
from pathlib import Path
import platform
import time

import catboost
from catboost import CatBoostClassifier
import joblib
from joblib import parallel_backend
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.stats import loguniform
import sklearn
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, classification_report, confusion_matrix,
    ConfusionMatrixDisplay, f1_score, log_loss, precision_recall_curve,
    precision_score, recall_score, roc_auc_score, roc_curve, make_scorer,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

SEED = 42
LABELS = {0: "benign", 1: "malignant"}
SCORING = {
    "roc_auc": "roc_auc", "average_precision": "average_precision",
    "accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
}


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value)}")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=json_default), encoding="utf-8")


def load_data():
    data = load_breast_cancer(as_frame=True)
    # sklearn's original encoding is 0=malignant, 1=benign.
    target = (data.target == 0).astype("int64").rename("malignant")
    assert set(target.unique()) == {0, 1}
    assert int(target.sum()) == 212
    return data.data, target


def split_data(features, target, seed=SEED):
    train_ids, test_ids = train_test_split(
        features.index.to_numpy(), test_size=0.20, stratify=target, random_state=seed
    )
    assert not set(train_ids) & set(test_ids)
    assert len(train_ids) + len(test_ids) == len(features)
    return train_ids, test_ids


def build_models(seed=SEED):
    def pipe(estimator, scale=False):
        steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale:
            steps.append(("scaler", StandardScaler()))
        return Pipeline(steps + [("model", estimator)])

    return {
        "RF": (
            pipe(RandomForestClassifier(random_state=seed, n_jobs=1)),
            {
                "model__n_estimators": [150, 250, 400],
                "model__max_depth": [None, 4, 6, 10, 16],
                "model__min_samples_split": [2, 5, 10],
                "model__min_samples_leaf": [1, 2, 4, 8],
                "model__max_features": ["sqrt", "log2", 0.5, 1.0],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "SVM": (
            pipe(SVC(kernel="rbf", probability=True, random_state=seed), scale=True),
            {
                "model__C": loguniform(1e-3, 1e3),
                "model__gamma": loguniform(1e-5, 1e-1),
                "model__class_weight": [None, "balanced"],
            },
        ),
        "LR": (
            pipe(LogisticRegression(solver="liblinear", max_iter=10000, random_state=seed, n_jobs=1), scale=True),
            {
                "model__C": loguniform(1e-4, 1e3),
                "model__penalty": ["l1", "l2"],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "CatBoost": (
            pipe(CatBoostClassifier(
                loss_function="Logloss", verbose=False, allow_writing_files=False,
                random_seed=seed, thread_count=1,
            )),
            {
                "model__iterations": [150, 250, 400],
                "model__depth": [3, 4, 5, 6, 7],
                "model__learning_rate": loguniform(0.02, 0.2),
                "model__l2_leaf_reg": loguniform(1, 20),
                "model__random_strength": [0, 0.5, 1, 2],
                "model__auto_class_weights": ["None", "Balanced"],
            },
        ),
    }


def search_model(estimator, parameters, features, target, folds, iterations, jobs, seed):
    search = RandomizedSearchCV(
        clone(estimator), parameters, n_iter=iterations, scoring=SCORING,
        refit="roc_auc", cv=folds, random_state=seed, n_jobs=jobs,
        error_score="raise", return_train_score=False,
    )
    # Parallelize trials; constrain each estimator's native thread pools.
    with threadpool_limits(limits=1), parallel_backend("threading", n_jobs=jobs):
        search.fit(features, target)
    return search


def positive_probability(estimator, features):
    index = list(estimator.classes_).index(1)
    return estimator.predict_proba(features)[:, index]


def evaluate(target, predictions, probabilities, ranking_scores=None):
    # SVM's decision margin is its native ranking score; Platt probabilities
    # are reported separately and need not cross 0.5 at the SVM boundary.
    scores = probabilities if ranking_scores is None else ranking_scores
    tn, fp, fn, tp = confusion_matrix(target, predictions, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(target, scores)),
        "average_precision": float(average_precision_score(target, scores)),
        "accuracy": float(accuracy_score(target, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(target, predictions)),
        "precision": float(precision_score(target, predictions, zero_division=0)),
        "recall": float(recall_score(target, predictions, zero_division=0)),
        "specificity": float(tn / (tn + fp)),
        "f1": float(f1_score(target, predictions, zero_division=0)),
        "brier_score": float(brier_score_loss(target, probabilities)),
        "log_loss": float(log_loss(target, probabilities, labels=[0, 1])),
        "true_negatives": int(tn), "false_positives": int(fp),
        "false_negatives": int(fn), "true_positives": int(tp),
    }


def get_outputs(estimator, features):
    probabilities = positive_probability(estimator, features)
    predictions = estimator.predict(features)
    scores = estimator.decision_function(features) if hasattr(estimator, "decision_function") else probabilities
    return predictions, probabilities, scores


def plot_results(output, comparison, target, predictions, scores, winner):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    positions = np.arange(len(comparison))
    ax.bar(positions, comparison["roc_auc_mean"], yerr=comparison["roc_auc_std"], capsize=6, color="#287c8e")
    ax.set_xticks(positions, comparison["model"])
    ax.set_ylim(0.85, 1.005)
    ax.set_ylabel("Outer-fold ROC-AUC (mean ± sample SD)")
    ax.set_title("Nested cross-validation on the training partition")
    fig.tight_layout()
    fig.savefig(output / "model_comparison.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fpr, tpr, _ = roc_curve(target, scores)
    axes[0].plot(fpr, tpr, label=f"ROC-AUC = {roc_auc_score(target, scores):.4f}")
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].set(xlabel="False positive rate", ylabel="Malignant recall", title=f"{winner}: test ROC")
    axes[0].legend()
    precision, recall, _ = precision_recall_curve(target, scores)
    axes[1].plot(recall, precision, label=f"AP = {average_precision_score(target, scores):.4f}")
    axes[1].axhline(float(np.mean(target)), linestyle="--", color="gray", label="Test prevalence")
    axes[1].set(xlabel="Malignant recall", ylabel="Malignant precision", title="Test precision–recall")
    axes[1].legend()
    ConfusionMatrixDisplay.from_predictions(
        target, predictions, labels=[0, 1], display_labels=["Benign (0)", "Malignant (1)"],
        ax=axes[2], colorbar=False, cmap="Blues",
    )
    axes[2].set_title("Independent test confusion matrix")
    fig.tight_layout()
    fig.savefig(output / "test_evaluation.png", dpi=160)
    plt.close(fig)


def write_report(output, config, comparison, best_parameters, test_metrics, class_report):
    selected = config["selected_model"]
    metric_table = pd.DataFrame([
        {"Metric": key, "Value": value} for key, value in test_metrics.items()
    ]).to_html(index=False, float_format=lambda value: f"{value:.4f}")
    comparison_columns = ["model", "roc_auc_mean", "roc_auc_std", "average_precision_mean", "accuracy_mean", "recall_mean", "specificity_mean", "f1_mean"]
    content = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>Breast cancer classifier comparison</title>
<style>body{{font:16px system-ui;max-width:1150px;margin:40px auto;padding:0 24px;color:#17323b}}table{{border-collapse:collapse;font-size:14px}}td,th{{padding:8px;border:1px solid #ccd6d9;text-align:right}}img{{max-width:100%}}pre{{background:#f1f5f6;padding:18px;white-space:pre-wrap}}h1,h2{{color:#176377}}</style>
<h1>Breast cancer classifier comparison</h1>
<p>Selected classifier: <strong>{selected}</strong>. Selection used only mean outer-fold ROC-AUC on the training partition. Only the selected classifier was evaluated on the independent test partition.</p>
<h2>Data and validation</h2>
<p>Wisconsin Diagnostic Breast Cancer: 569 samples, 30 numeric predictors. Target: <strong>1 = malignant (212), 0 = benign (357)</strong>, reversing sklearn's source encoding.
The fixed stratified 80/20 split contains {config['training_samples']} training and {config['test_samples']} test samples. Random seed: {config['seed']}.</p>
<p>Each of four algorithms received {config['search_iterations']} randomized hyperparameter trials per search, with {config['inner_folds']}-fold stratified inner cross-validation and {config['outer_folds']}-fold stratified outer cross-validation. All algorithms used identical outer partitions and corresponding inner partitions. Median imputation and, for LR/SVM, standardization were fitted inside every training fold. Trees used unscaled inputs. No data augmentation or oversampling was used.</p>
<p>Outer-fold scores evaluate each algorithm's tuning procedure. The winner was retuned on all training samples with {config['final_folds']}-fold cross-validation, then refitted on the complete training partition. The test set was excluded from preprocessing, tuning, model selection, and threshold choices.</p>
<h2>Model comparison</h2>
{comparison[comparison_columns].to_html(index=False, float_format=lambda value: f'{value:.4f}')}
<p>The CSV includes mean and sample standard deviation for every metric. Bars show outer-fold sample SD, not confidence intervals. Choosing the largest mean among algorithms can introduce selection optimism; the independent test evaluation is the final check. Small score differences do not establish a statistically significant winner.</p>
<img src="model_comparison.png" alt="Nested cross-validation ROC-AUC comparison">
<h2>Selected hyperparameters</h2><pre>{html.escape(json.dumps(best_parameters, indent=2, default=json_default))}</pre>
<h2>Independent test evaluation</h2>{metric_table}
<p>Recall, precision, F1, and average precision refer to malignant cases. Specificity refers to benign cases. Predictions use each estimator's default decision rule, without threshold tuning. LR, RF, and CatBoost use a 0.5 probability threshold; SVM uses its zero decision-margin boundary. ROC-AUC/AP use SVM decision margins or positive-class probabilities for the other estimators. Brier score and log loss always use probabilities.</p>
<img src="test_evaluation.png" alt="Independent test ROC, precision-recall, and confusion matrix">
<h2>Classification report</h2><pre>{html.escape(class_report)}</pre>
<h2>Reproducibility and limits</h2>
<p>All split indices, per-fold metrics, sampled candidate scores, selected parameters, test predictions, package versions, and the fitted preprocessing/model pipeline are saved beside this report. Nested CV out-of-fold predictions cover only training samples. The holdout is an independent random partition of this same dataset, not an external cohort. Results describe this dataset and do not demonstrate clinical readiness. No diagnostic recommendation is inferred.</p>
</html>"""
    (output / "report.html").write_text(content, encoding="utf-8")


def run(args):
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=[
        logging.StreamHandler(), logging.FileHandler(output / "run.log", encoding="utf-8")
    ])
    start = time.perf_counter()
    features, target = load_data()
    train_ids, test_ids = split_data(features, target, args.seed)
    x_train, y_train = features.loc[train_ids], target.loc[train_ids]
    config = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed, "search_iterations": args.iterations,
        "outer_folds": args.outer_folds, "inner_folds": args.inner_folds,
        "final_folds": args.final_folds, "jobs": args.jobs,
        "selection_metric": "mean outer-fold ROC-AUC",
        "tie_break": "mean outer-fold average precision, then model name",
        "training_samples": len(train_ids), "test_samples": len(test_ids),
        "training_malignant": int(y_train.sum()),
        "labels": LABELS, "features": features.columns.tolist(),
        "missing_values": int(features.isna().sum().sum()),
        "dataset_sha256": hashlib.sha256(pd.util.hash_pandas_object(pd.concat([features, target], axis=1), index=True).values.tobytes()).hexdigest(),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
            "catboost": catboost.__version__, "matplotlib": matplotlib.__version__, "joblib": joblib.__version__},
    }
    write_json(output / "experiment.json", config)
    split_frame = pd.DataFrame({"sample_id": features.index, "split": "train", "target": target})
    split_frame.loc[test_ids, "split"] = "test"
    split_frame.to_csv(output / "split_assignments.csv", index=False)
    outer = list(StratifiedKFold(n_splits=args.outer_folds, shuffle=True, random_state=args.seed).split(x_train, y_train))
    records, fold_parameters, oof_records = [], [], []
    models = build_models(args.seed)
    logging.info("Data: %s; training=%d; held-out test=%d; malignant=1", features.shape, len(train_ids), len(test_ids))
    for name, (estimator, parameters) in models.items():
        for fold_number, (fit_ids, valid_ids) in enumerate(outer, start=1):
            fold_start = time.perf_counter()
            inner = list(StratifiedKFold(n_splits=args.inner_folds, shuffle=True, random_state=args.seed + fold_number).split(x_train.iloc[fit_ids], y_train.iloc[fit_ids]))
            search = search_model(estimator, parameters, x_train.iloc[fit_ids], y_train.iloc[fit_ids], inner, args.iterations, args.jobs, args.seed)
            pd.DataFrame(search.cv_results_).to_csv(output / f"search_{name}_outer_{fold_number}.csv", index=False)
            predictions, probabilities, scores = get_outputs(search.best_estimator_, x_train.iloc[valid_ids])
            metrics = evaluate(y_train.iloc[valid_ids], predictions, probabilities, scores)
            records.append({"model": name, "fold": fold_number, **metrics, "inner_best_roc_auc": search.best_score_, "elapsed_seconds": time.perf_counter() - fold_start})
            fold_parameters.append({"model": name, "fold": fold_number, "parameters": search.best_params_})
            for sample_id, truth, predicted, probability, score in zip(x_train.index[valid_ids], y_train.iloc[valid_ids], predictions, probabilities, scores):
                oof_records.append({"model": name, "fold": fold_number, "sample_id": int(sample_id), "target": int(truth), "prediction": int(predicted), "malignant_probability": float(probability), "ranking_score": float(score)})
            pd.DataFrame(records).to_csv(output / "nested_cv_folds.csv", index=False)
            write_json(output / "nested_cv_best_parameters.json", fold_parameters)
            logging.info("%s outer fold %d/%d: AUC=%.4f, recall=%.4f (%.1fs)", name, fold_number, args.outer_folds, metrics["roc_auc"], metrics["recall"], time.perf_counter() - fold_start)

    folds = pd.DataFrame(records)
    metric_names = list(evaluate([0, 1], [0, 1], [0.1, 0.9]))
    comparison = folds.groupby("model")[metric_names].agg(["mean", "std"])
    comparison.columns = [f"{metric}_{stat}" for metric, stat in comparison.columns]
    comparison = comparison.reset_index().sort_values(["roc_auc_mean", "average_precision_mean", "model"], ascending=[False, False, True]).reset_index(drop=True)
    comparison.to_csv(output / "model_comparison.csv", index=False)
    pd.DataFrame(oof_records).to_csv(output / "nested_cv_predictions.csv", index=False)
    winner = str(comparison.iloc[0]["model"])
    config["selected_model"] = winner
    logging.info("Selected %s using training-only nested CV; retuning on all %d training rows", winner, len(x_train))
    estimator, parameters = models[winner]
    final_cv = list(StratifiedKFold(n_splits=args.final_folds, shuffle=True, random_state=args.seed).split(x_train, y_train))
    final_search = search_model(estimator, parameters, x_train, y_train, final_cv, args.iterations, args.jobs, args.seed)
    pd.DataFrame(final_search.cv_results_).to_csv(output / "final_search.csv", index=False)
    write_json(output / "best_parameters.json", final_search.best_params_)
    config["final_search_best_roc_auc"] = float(final_search.best_score_)
    joblib.dump(final_search.best_estimator_, output / "best_model.joblib")

    # The independent holdout is evaluated only after selection and final fitting.
    x_test, y_test = features.loc[test_ids], target.loc[test_ids]
    predictions, probabilities, scores = get_outputs(final_search.best_estimator_, x_test)
    test_metrics = evaluate(y_test, predictions, probabilities, scores)
    write_json(output / "test_metrics.json", {"model": winner, "n_samples": len(test_ids), "malignant_samples": int(y_test.sum()), **test_metrics})
    pd.DataFrame({"sample_id": test_ids, "target": y_test.to_numpy(), "prediction": predictions, "malignant_probability": probabilities, "ranking_score": scores}).to_csv(output / "test_predictions.csv", index=False)
    class_report = classification_report(y_test, predictions, labels=[0, 1], target_names=["Benign (0)", "Malignant (1)"], digits=4, zero_division=0)
    (output / "classification_report.txt").write_text(class_report, encoding="utf-8")
    plot_results(output, comparison, y_test, predictions, scores, winner)
    config["elapsed_seconds"] = time.perf_counter() - start
    config["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(output / "experiment.json", config)
    write_report(output, config, comparison, final_search.best_params_, test_metrics, class_report)
    logging.info("Test results for %s: %s", winner, json.dumps(test_metrics))
    logging.info("Complete in %.1fs. Report: %s", config["elapsed_seconds"], output / "report.html")
    print(comparison[["model", "roc_auc_mean", "roc_auc_std", "accuracy_mean", "recall_mean"]].to_string(index=False))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results", help="New output directory; existing directories are never overwritten")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--iterations", type=int, default=16)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--final-folds", type=int, default=5)
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    for name in ["iterations", "jobs"]:
        if getattr(args, name) < 1:
            parser.error(f"--{name} must be positive")
    for name in ["outer_folds", "inner_folds", "final_folds"]:
        if getattr(args, name) < 2:
            parser.error(f"--{name.replace('_', '-')} must be at least 2")
    return args


if __name__ == "__main__":
    run(parse_args())
