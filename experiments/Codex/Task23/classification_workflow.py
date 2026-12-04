"""Nested-CV model selection followed by one independent holdout evaluation."""

from __future__ import annotations

import argparse
import base64
import html
import importlib.metadata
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
from catboost import CatBoostClassifier
from joblib import parallel_backend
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
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits


def write_json(path, value):
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        raise TypeError(f"Cannot serialize {type(obj)}")

    Path(path).write_text(json.dumps(value, indent=2, default=convert, allow_nan=False), encoding="utf-8")


def load_data():
    dataset = load_breast_cancer(as_frame=True)
    # sklearn's original encoding is malignant=0, benign=1.
    malignant_label = int(np.flatnonzero(dataset.target_names == "malignant")[0])
    y = (dataset.target == malignant_label).astype(np.int64).rename("malignant")
    return dataset.data, y


def split_data(X, y, seed):
    return train_test_split(X, y, test_size=0.20, stratify=y, random_state=seed)


def build_models(seed):
    """Every fitted transformation is owned by the estimator being searched."""
    def pipeline(classifier, scale=False):
        steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale:
            steps.append(("scaler", StandardScaler()))
        return Pipeline(steps + [("classifier", classifier)])

    return {
        "Random Forest": (
            pipeline(RandomForestClassifier(random_state=seed, n_jobs=1)),
            {
                "classifier__n_estimators": [100, 200, 350],
                "classifier__max_depth": [None, 4, 6, 10, 16],
                "classifier__min_samples_split": [2, 5, 10],
                "classifier__min_samples_leaf": [1, 2, 4],
                "classifier__max_features": ["sqrt", "log2", 0.75],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        "SVM": (
            pipeline(SVC(probability=False, random_state=seed), scale=True),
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
        "Logistic Regression": (
            pipeline(LogisticRegression(solver="liblinear", max_iter=10000, random_state=seed, n_jobs=1), scale=True),
            {
                "classifier__C": loguniform(1e-4, 1e3),
                "classifier__penalty": ["l1", "l2"],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        "CatBoost": (
            pipeline(CatBoostClassifier(
                loss_function="Logloss", eval_metric="AUC", random_seed=seed,
                thread_count=1, verbose=False, allow_writing_files=False,
                bootstrap_type="Bernoulli",
            )),
            {
                "classifier__iterations": [150, 250, 400],
                "classifier__depth": [3, 4, 5, 6],
                "classifier__learning_rate": loguniform(0.01, 0.2),
                "classifier__l2_leaf_reg": loguniform(1.0, 20.0),
                "classifier__subsample": [0.7, 0.85, 1.0],
                "classifier__random_strength": [0.0, 0.5, 1.0],
                "classifier__auto_class_weights": ["None", "Balanced"],
            },
        ),
    }


def positive_scores(estimator, X):
    if hasattr(estimator, "predict_proba"):
        positive_column = int(np.flatnonzero(estimator.classes_ == 1)[0])
        return estimator.predict_proba(X)[:, positive_column], "probability"
    # Binary SVC decision_function is oriented toward classes_[1], here malignant.
    if not np.array_equal(estimator.classes_, [0, 1]):
        raise ValueError("Expected ordered binary classes [0, 1].")
    return np.asarray(estimator.decision_function(X)).ravel(), "decision_function"


def evaluate_predictions(y, prediction, score):
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y, score)),
        "average_precision": float(average_precision_score(y, score)),
        "accuracy": float(accuracy_score(y, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
        "precision": float(precision_score(y, prediction, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y, prediction, pos_label=1, zero_division=0)),
        "specificity": float(tn / (tn + fp)),
        "f1": float(f1_score(y, prediction, pos_label=1, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def make_search(estimator, space, args, cv):
    return RandomizedSearchCV(
        estimator=estimator, param_distributions=space, n_iter=args.n_iter,
        scoring={"roc_auc": "roc_auc", "recall": "recall", "f1": "f1", "accuracy": "accuracy"},
        refit="roc_auc", cv=cv, random_state=args.seed,
        n_jobs=args.jobs, pre_dispatch=args.jobs, error_score="raise", return_train_score=False,
    )


def search_results_frame(search):
    # Export inapplicable conditional parameters (e.g. gamma for linear SVM) as nulls.
    return pd.DataFrame({
        key: value.tolist() if np.ma.isMaskedArray(value) else value
        for key, value in search.cv_results_.items()
    })


def compare_models(X_train, y_train, args, output):
    """This function cannot access test data: selection uses training rows only."""
    folds = list(StratifiedKFold(
        n_splits=args.outer_folds, shuffle=True, random_state=args.seed,
    ).split(X_train, y_train))
    write_json(output / "outer_splits.json", [
        {"fold": i, "fit_ids": X_train.index[fit].tolist(), "validation_ids": X_train.index[val].tolist()}
        for i, (fit, val) in enumerate(folds, 1)
    ])
    records, oof_records = [], []
    for name, (estimator, space) in build_models(args.seed).items():
        slug = name.lower().replace(" ", "_")
        for fold, (fit, val) in enumerate(folds, 1):
            start = time.perf_counter()
            inner_cv = StratifiedKFold(n_splits=args.inner_folds, shuffle=True, random_state=args.seed + fold)
            search = make_search(estimator, space, args, inner_cv)
            search.fit(X_train.iloc[fit], y_train.iloc[fit])
            prediction = np.asarray(search.predict(X_train.iloc[val])).ravel()
            score, score_kind = positive_scores(search.best_estimator_, X_train.iloc[val])
            row = {"model": name, "fold": fold, **evaluate_predictions(y_train.iloc[val], prediction, score),
                   "inner_best_roc_auc": float(search.best_score_),
                   "seconds": time.perf_counter() - start,
                   "best_parameters": json.dumps(search.best_params_, sort_keys=True)}
            records.append(row)
            oof_records.extend({"model": name, "fold": fold, "sample_id": int(sample_id),
                                "y_true": int(truth), "y_pred": int(pred),
                                "score": float(value), "score_kind": score_kind}
                               for sample_id, truth, pred, value in zip(
                                   X_train.index[val], y_train.iloc[val], prediction, score))
            search_results_frame(search).to_csv(output / "searches" / f"{slug}_fold_{fold}.csv", index=False)
            pd.DataFrame(records).to_csv(output / "outer_fold_metrics.csv", index=False)
            pd.DataFrame(oof_records).to_csv(output / "out_of_fold_predictions.csv", index=False)
            print(f"{name:20s} fold {fold}/{args.outer_folds}: "
                  f"AUC={row['roc_auc']:.4f}, recall={row['recall']:.4f}, {row['seconds']:.1f}s", flush=True)

    frame = pd.DataFrame(records)
    summaries = []
    metrics = ["roc_auc", "average_precision", "accuracy", "balanced_accuracy", "precision", "recall", "specificity", "f1"]
    for name, group in frame.groupby("model", sort=False):
        summary = {"model": name}
        for metric in metrics:
            summary[f"{metric}_mean"] = float(group[metric].mean())
            summary[f"{metric}_std"] = float(group[metric].std(ddof=1))
        summary["total_seconds"] = float(group.seconds.sum())
        summaries.append(summary)
    # Predetermined deterministic tie break: ROC-AUC, then recall, then model name.
    comparison = pd.DataFrame(summaries).sort_values(
        ["roc_auc_mean", "recall_mean", "model"], ascending=[False, False, True],
    ).reset_index(drop=True)
    comparison.insert(0, "rank", np.arange(1, len(comparison) + 1))
    comparison.to_csv(output / "model_comparison.csv", index=False)
    return comparison


def make_plots(comparison, y_test, prediction, score, winner, output):
    plt.rcParams.update({"figure.dpi": 140, "font.size": 10})
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.errorbar(comparison.roc_auc_mean[::-1], comparison.model[::-1],
                xerr=comparison.roc_auc_std[::-1], fmt="o", markersize=7,
                capsize=4, color="#2563a6")
    ax.set(xlim=(0.9, 1.005), xlabel="Outer-fold ROC-AUC (mean +/- sample SD)",
           title="Model comparison on training data only")
    fig.tight_layout()
    fig.savefig(output / "cv_comparison.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    RocCurveDisplay.from_predictions(y_test, score, ax=axes[0], name=winner, plot_chance_level=True,
        label=f"{winner} (AUC = {roc_auc_score(y_test, score):.4f})")
    PrecisionRecallDisplay.from_predictions(y_test, score, ax=axes[1], name=winner, plot_chance_level=True,
        label=f"{winner} (AP = {average_precision_score(y_test, score):.4f})")
    ConfusionMatrixDisplay.from_predictions(y_test, prediction, labels=[0, 1],
        display_labels=["Benign (0)", "Malignant (1)"], ax=axes[2], colorbar=False, cmap="Blues")
    axes[0].set_title("Independent test ROC curve")
    axes[1].set_title("Independent test precision-recall")
    axes[2].set_title("Independent test confusion matrix")
    fig.tight_layout()
    fig.savefig(output / "test_evaluation.png")
    plt.close(fig)


def make_report(results, comparison, output):
    def image_tag(filename):
        data = base64.b64encode((output / filename).read_bytes()).decode("ascii")
        return f'<img alt="{html.escape(filename)}" src="data:image/png;base64,{data}">'

    display = pd.DataFrame({"Classifier": comparison.model})
    for label, metric in [("ROC-AUC", "roc_auc"), ("Accuracy", "accuracy"), ("Malignant recall", "recall"), ("F1", "f1")]:
        display[label + " (mean +/- SD)"] = [f"{m:.4f} +/- {s:.4f}" for m, s in zip(
            comparison[metric + "_mean"], comparison[metric + "_std"])]
    test = results["test_metrics"]
    metric_table = pd.DataFrame({"Metric": ["ROC-AUC", "Average precision", "Accuracy", "Balanced accuracy",
                                           "Malignant precision", "Malignant recall", "Specificity", "F1"],
                               "Value": [test[m] for m in ["roc_auc", "average_precision", "accuracy",
                                         "balanced_accuracy", "precision", "recall", "specificity", "f1"]]})
    parameters = html.escape(json.dumps(results["best_parameters"], indent=2))
    protocol = results["protocol"]
    dataset = results["dataset"]
    train_counts = {int(label): count for label, count in dataset["training_counts"].items()}
    test_counts = {int(label): count for label, count in dataset["test_counts"].items()}
    document = f'''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Classification workflow results</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;max-width:1150px;margin:40px auto;padding:0 24px;color:#17283d}}
h1,h2{{line-height:1.2}}table{{border-collapse:collapse;width:100%;margin:20px 0;font-size:14px}}
th,td{{padding:10px;text-align:left;border-bottom:1px solid #dbe2ea}}th{{background:#eef4fa}}
img{{max-width:100%;height:auto}}pre{{background:#eef4fa;padding:18px;overflow:auto}}
.result{{padding:20px;background:#edf7f1;border-left:5px solid #258353}}</style>
<h1>Breast cancer classifier optimization</h1>
<p class="result">Selected classifier: <strong>{html.escape(results['selected_model'])}</strong>.
Independent test ROC-AUC: <strong>{test['roc_auc']:.4f}</strong>;
accuracy: <strong>{test['accuracy']:.2%}</strong>;
malignant recall: <strong>{test['recall']:.2%}</strong>.</p>
<h2>Data and evaluation protocol</h2>
<p>Breast Cancer Wisconsin (Diagnostic): {dataset['shape'][0]} samples, {dataset['shape'][1]} numeric predictors.
Target: 1 = malignant, 0 = benign. Stratified 80/20 split: {dataset['training_size']} training and {dataset['test_size']} test samples
with seed {protocol['seed']}. Training: {train_counts[0]} benign and {train_counts[1]} malignant;
test: {test_counts[0]} benign and {test_counts[1]} malignant.
The original data have no missing values. Every pipeline nevertheless includes median imputation;
SVM and Logistic Regression also include standardization.</p>
<p>Comparison uses {protocol['outer_folds']}-fold stratified outer cross-validation.
Within each outer training fold, randomized search tests {protocol['n_iter']} configurations using
{protocol['inner_folds']}-fold stratified inner cross-validation. All preprocessing is fitted within
the inner pipeline, and the winning inner configuration is refitted on the outer training fold.
The same outer partitions are used for all classifiers. Selection uses mean outer ROC-AUC,
then mean malignant recall and alphabetical model name to break exact ties.</p>
<p>After classifier selection, a fresh {protocol['inner_folds']}-fold search of
{protocol['n_iter']} configurations runs on all {dataset['training_size']} training samples. Its best pipeline is refitted
on those samples and evaluated once on the {dataset['test_size']} held-out test samples. The test set does not
participate in preprocessing, tuning, early stopping, classifier selection, or threshold selection.</p>
<h2>Cross-validation comparison</h2>{display.to_html(index=False, escape=True)}
{image_tag('cv_comparison.png')}
<p>SD is the sample standard deviation across outer folds, not a confidence interval.
The outer scores estimate each tuned classifier's performance; choosing the highest of four
can still introduce selection optimism. The independent test set provides the final evaluation.
Small differences between models do not establish statistical superiority.</p>
<h2>Independent test evaluation of the selected classifier</h2>
{metric_table.to_html(index=False, float_format=lambda x: f'{x:.6f}')}
<p>Confusion counts: TN = {test['tn']}, FP = {test['fp']}, FN = {test['fn']}, TP = {test['tp']}.
Positive means malignant. Predictions use the estimator's default decision rule; scores are
{html.escape(results['score_kind'])} values, with default boundary {results['default_score_boundary']}.
No threshold was tuned using test data.</p>{image_tag('test_evaluation.png')}
<h2>Final hyperparameters</h2><pre>{parameters}</pre>
<p>Inner best ROC-AUC on all training data: {results['final_search_best_inner_roc_auc']:.6f}.
This is a tuning score, not an independent performance estimate.</p>
<h2>Reproducibility and files</h2>
<p>See results.json for parameters, package versions, dataset fingerprint, and protocol;
model_comparison.csv and outer_fold_metrics.csv for scores; searches/ for complete candidate results;
split_indices.json and outer_splits.json for partitions; and best_model.joblib for the fitted pipeline.
test_predictions.csv contains the final {dataset['test_size']} predictions. Training and evaluation runtime: {results['elapsed_seconds']:.1f} seconds.</p>
<p>This is an evaluation on one held-out subset of this dataset; it does not measure performance
on an external clinical cohort.</p>
<h2>Method references</h2><ul>
<li><a href="https://scikit-learn.org/1.5/modules/generated/sklearn.datasets.load_breast_cancer.html">scikit-learn dataset and original target encoding</a></li>
<li><a href="https://scikit-learn.org/1.5/common_pitfalls.html">scikit-learn pipelines and prevention of data leakage</a></li>
<li><a href="https://scikit-learn.org/1.5/auto_examples/model_selection/plot_nested_cross_validation_iris.html">scikit-learn nested cross-validation example</a></li>
<li><a href="https://catboost.ai/docs/en/references/training-parameters/">CatBoost training parameters</a></li></ul>
</html>'''
    (output / "report.html").write_text(document, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-iter", type=int, default=12)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    if args.n_iter < 1 or args.outer_folds < 2 or args.inner_folds < 2 or args.jobs < 1:
        parser.error("Iterations/jobs must be positive; fold counts must be at least two.")
    start = time.perf_counter()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        parser.error("Output directory must be empty; use --output to preserve previous runs.")
    (output / "searches").mkdir()
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y, args.seed)
    write_json(output / "split_indices.json", {"training_ids": X_train.index.tolist(), "test_ids": X_test.index.tolist()})
    print(f"Data: {X.shape}; train={len(y_train)}, test={len(y_test)}; "
          f"1=malignant, 0=benign; missing={int(X.isna().sum().sum())}", flush=True)
    # Parallelize candidates, and keep each estimator/BLAS call single-threaded.
    with parallel_backend("threading", n_jobs=args.jobs), threadpool_limits(limits=1):
        comparison = compare_models(X_train, y_train, args, output)
        winner = comparison.iloc[0]["model"]
        print(f"Selected by outer-CV ROC-AUC: {winner}", flush=True)
        estimator, space = build_models(args.seed)[winner]
        cv = StratifiedKFold(n_splits=args.inner_folds, shuffle=True, random_state=args.seed)
        search = make_search(estimator, space, args, cv)
        search.fit(X_train, y_train)
        model = search.best_estimator_
        search_results_frame(search).to_csv(output / "searches" / "final_selected_model.csv", index=False)
        joblib.dump(model, output / "best_model.joblib", compress=3)
        # The first and only use of test features for inference in this run.
        prediction = np.asarray(model.predict(X_test)).ravel()
        score, score_kind = positive_scores(model, X_test)
        metrics = evaluate_predictions(y_test, prediction, score)

    pd.DataFrame({"sample_id": X_test.index, "y_true": y_test.to_numpy(),
                  "y_pred": prediction, "malignant_score": score,
                  "score_kind": score_kind}).to_csv(output / "test_predictions.csv", index=False)
    report = classification_report(y_test, prediction, labels=[0, 1],
                                    target_names=["benign", "malignant"], output_dict=True, zero_division=0)
    write_json(output / "classification_report.json", report)
    packages = ["scikit-learn", "catboost", "numpy", "pandas", "scipy", "matplotlib", "joblib", "threadpoolctl"]
    protocol = {"seed": args.seed, "test_size": 0.2, "outer_folds": args.outer_folds,
                "inner_folds": args.inner_folds, "n_iter": args.n_iter, "jobs": args.jobs,
                "selection_metric": "mean outer-fold ROC-AUC",
                "tie_breakers": ["mean outer-fold malignant recall", "alphabetical model name"],
                "positive_class": "malignant", "target_encoding": {"benign": 0, "malignant": 1},
                "threshold_tuning": False, "early_stopping": False}
    results = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": protocol, "selected_model": winner, "best_parameters": search.best_params_,
        "final_search_best_inner_roc_auc": float(search.best_score_),
        "test_metrics": metrics, "classification_report": report,
        "score_kind": score_kind, "default_score_boundary": 0.0 if score_kind == "decision_function" else 0.5,
        "dataset": {"name": "Breast Cancer Wisconsin (Diagnostic)", "shape": list(X.shape),
                    "training_size": len(y_train), "test_size": len(y_test),
                    "missing_values": int(X.isna().sum().sum()), "feature_names": X.columns.tolist(),
                    "fingerprint": joblib.hash((X, y)),
                    "training_counts": y_train.value_counts().sort_index().to_dict(),
                    "test_counts": y_test.value_counts().sort_index().to_dict()},
        "comparison": comparison.to_dict(orient="records"),
        "versions": {name: importlib.metadata.version(name) for name in packages},
        "python": platform.python_version(), "elapsed_seconds": time.perf_counter() - start,
    }
    write_json(output / "results.json", results)
    make_plots(comparison, y_test, prediction, score, winner, output)
    make_report(results, comparison, output)
    print(comparison[["rank", "model", "roc_auc_mean", "roc_auc_std", "recall_mean"]].to_string(index=False), flush=True)
    print(f"Independent test metrics: {json.dumps(metrics, indent=2)}", flush=True)
    print(f"Saved pipeline, report, charts, search records and predictions to {output}", flush=True)


if __name__ == "__main__":
    main()
