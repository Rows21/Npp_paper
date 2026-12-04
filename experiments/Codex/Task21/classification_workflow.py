"""Tune RF, SVM, LR and CatBoost, select by nested CV, then test the winner.

Run: python classification_workflow.py --output results
Defaults: seed 42; 20% held-out test; 5 outer folds; 3 inner folds;
12 randomized hyperparameter candidates per classifier per search.
"""

from __future__ import annotations

import argparse
import html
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
from scipy.stats import loguniform
from sklearn import __version__ as sklearn_version
from sklearn.base import clone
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


def model_specs(seed: int) -> dict:
    """All learned preprocessing stays inside the estimator searched by CV."""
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
                "model__max_depth": [None, 4, 8, 12],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": ["sqrt", 0.5, 1.0],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "SVM": (
            pipeline(SVC(random_state=seed), scale=True),
            [
                {
                    "model__kernel": ["linear"],
                    "model__C": loguniform(1e-3, 1e3),
                    "model__class_weight": [None, "balanced"],
                },
                {
                    "model__kernel": ["rbf"],
                    "model__C": loguniform(1e-3, 1e3),
                    "model__gamma": loguniform(1e-5, 1e-1),
                    "model__class_weight": [None, "balanced"],
                },
            ],
        ),
        "LR": (
            pipeline(LogisticRegression(solver="liblinear", max_iter=10000, random_state=seed), scale=True),
            {
                "model__C": loguniform(1e-4, 1e3),
                "model__penalty": ["l1", "l2"],
                "model__class_weight": [None, "balanced"],
            },
        ),
        "CatBoost": (
            pipeline(CatBoostClassifier(
                loss_function="Logloss", random_seed=seed, thread_count=1,
                verbose=False, allow_writing_files=False,
            )),
            {
                "model__iterations": [150, 300, 500],
                "model__depth": [3, 4, 5, 6],
                "model__learning_rate": loguniform(0.015, 0.2),
                "model__l2_leaf_reg": loguniform(1, 20),
                "model__auto_class_weights": ["None", "Balanced"],
            },
        ),
    }


def continuous_scores(estimator, X):
    # SVM uses its signed margin: AUC and AP do not require probabilities.
    if hasattr(estimator, "predict_proba"):
        positive_column = list(estimator.classes_).index(1)
        return estimator.predict_proba(X)[:, positive_column]
    if list(estimator.classes_) != [0, 1]:
        raise ValueError("Expected benign=0, malignant=1 class ordering.")
    return estimator.decision_function(X)


def metrics(y, predictions, scores):
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y, scores)),
        "average_precision": float(average_precision_score(y, scores)),
        "accuracy": float(accuracy_score(y, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predictions)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "sensitivity": float(recall_score(y, predictions, zero_division=0)),
        "specificity": float(tn / (tn + fp)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def make_search(estimator, parameters, args):
    return RandomizedSearchCV(
        estimator=clone(estimator), param_distributions=parameters,
        n_iter=args.n_iter, scoring="roc_auc", refit=True,
        cv=StratifiedKFold(args.inner_folds, shuffle=True, random_state=args.seed + 1),
        random_state=args.seed, n_jobs=args.jobs, pre_dispatch=args.jobs,
        error_score="raise", return_train_score=False,
    )


def json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value)}")


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=json_default), encoding="utf-8")


def save_search(path, search):
    # Exclude estimators and timing-irrelevant masked parameter columns.
    results = pd.DataFrame(search.cv_results_)
    columns = [c for c in results if c in {"params", "rank_test_score", "mean_test_score", "std_test_score", "mean_fit_time"} or c.startswith("split")]
    results[columns].sort_values("rank_test_score").to_csv(path, index=False)


def bootstrap_intervals(y, predictions, scores, seed, count=2000):
    """Stratified percentile intervals conditional on the fitted model and split."""
    rng = np.random.default_rng(seed)
    indices = [np.flatnonzero(y == label) for label in (0, 1)]
    samples = []
    for _ in range(count):
        chosen = np.concatenate([rng.choice(idx, size=len(idx), replace=True) for idx in indices])
        samples.append(metrics(y[chosen], predictions[chosen], scores[chosen]))
    return {
        # Floating-point accumulation can put AP infinitesimally above one.
        name: np.clip(np.percentile([s[name] for s in samples], [2.5, 97.5]), 0, 1).tolist()
        for name in samples[0] if name not in {"tn", "fp", "fn", "tp"}
    }


def write_plots(output, comparison, y, predictions, scores, selected):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(comparison["model"], comparison["roc_auc_mean"], yerr=comparison["roc_auc_std"], capsize=6, color="#2563a6")
    ax.set(ylim=(0.85, 1.005), ylabel="Outer-fold ROC AUC (mean +/- sample SD)", title="Classifier comparison: nested cross-validation")
    fig.tight_layout()
    fig.savefig(output / "cv_comparison.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    roc = RocCurveDisplay.from_predictions(y, scores, ax=axes[0], name=selected, plot_chance_level=True)
    roc.line_.set_label(f"{selected} (AUC = {roc_auc_score(y, scores):.4f})")
    axes[0].legend(loc="lower right")
    pr = PrecisionRecallDisplay.from_predictions(y, scores, ax=axes[1], name=selected, plot_chance_level=True)
    pr.line_.set_label(f"{selected} (AP = {average_precision_score(y, scores):.4f})")
    axes[1].legend(loc="lower left")
    ConfusionMatrixDisplay.from_predictions(y, predictions, labels=[0, 1], display_labels=["Benign (0)", "Malignant (1)"], ax=axes[2], colorbar=False, cmap="Blues")
    axes[0].set_title("Independent test ROC curve")
    axes[1].set_title("Independent test precision-recall curve")
    axes[2].set_title("Independent test confusion matrix")
    fig.tight_layout()
    fig.savefig(output / "test_evaluation.png", dpi=160)
    plt.close(fig)


def write_report(output, summary, comparison):
    esc = lambda value: html.escape(str(value))
    test = summary["test_evaluation"]
    intervals = summary["test_bootstrap_95_percent_intervals"]
    metric_rows = "".join(
        f"<tr><td>{esc(name)}</td><td>{test[name]:.4f}</td><td>[{bounds[0]:.4f}, {bounds[1]:.4f}]</td></tr>"
        for name, bounds in intervals.items()
    )
    selected = summary["selected_model"]
    display_comparison = pd.DataFrame({"Classifier": comparison["model"]})
    for metric in ("roc_auc", "average_precision", "accuracy", "sensitivity", "specificity", "f1"):
        display_comparison[metric] = comparison.apply(
            lambda row: f"{row[metric + '_mean']:.4f} +/- {row[metric + '_std']:.4f}", axis=1,
        )
    report = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>Breast cancer classifier optimization results</title>
<style>body{{font:16px/1.6 system-ui;max-width:1150px;margin:40px auto;padding:0 24px;color:#172b40}}table{{border-collapse:collapse;font-size:14px}}td,th{{padding:8px;border:1px solid #ccd5df;text-align:left}}img{{max-width:100%}}pre{{white-space:pre-wrap;background:#f0f4f8;padding:18px}}h1,h2{{line-height:1.2}}</style>
<h1>Breast cancer classifier optimization</h1>
<p>Selected classifier: <strong>{esc(selected)}</strong>, based exclusively on the highest mean outer-fold ROC AUC.</p>
<h2>Data and evaluation design</h2>
<p>sklearn Breast Cancer Wisconsin (Diagnostic): 569 samples, 30 numeric features; 212 malignant and 357 benign.
The original labels are inverted: <strong>1 = malignant, 0 = benign</strong>.
The stratified split contains {summary['data']['development_samples']} development samples and {summary['data']['test_samples']} independent held-out test samples, using random seed {summary['configuration']['seed']}.</p>
<p>Each classifier uses {summary['configuration']['outer_folds']}-fold stratified outer cross-validation on development data.
Every outer training fold runs a separate {summary['configuration']['inner_folds']}-fold randomized search with {summary['configuration']['n_iter']} candidates, optimized for ROC AUC.
All classifiers share the same outer folds and candidate budget. Median imputation is fitted inside every training fold; SVM and LR also use fold-fitted standard scaling. No missing values were found in this dataset.
Tree models use unscaled features. Class weighting is a search option; no resampling is performed.</p>
<p>After classifier selection, a fresh inner-CV search refits the winner on all development samples.
Only that fitted model is evaluated on the test set; test results do not change selection, hyperparameters or thresholds.
Predictions use estimator defaults: probability threshold 0.5, or signed-margin threshold 0 for SVM. SVM scores are margins, not calibrated probabilities.
There is no feature selection, early stopping, probability calibration or test-driven threshold tuning.</p>
<h2>Nested cross-validation comparison</h2>
<p>Values below are mean +/- sample SD. The CSV contains all metrics and full precision.</p>
{display_comparison.to_html(index=False, border=0)}
<p>Standard deviations describe variation across outer folds (ddof=1); they are not confidence intervals.
The maximum of four model CV means is subject to selection optimism. The independent test set provides the final assessment.
Small differences do not establish that one model family is universally better.</p>
<img src="cv_comparison.png" alt="Nested cross-validation comparison">
<h2>Final fitted hyperparameters</h2>
<pre>{esc(json.dumps(summary['final_best_parameters'], indent=2, default=json_default))}</pre>
<p>Final search best inner-CV AUC: {summary['final_search_best_inner_auc']:.5f}. This is a tuning score, not an independent performance estimate.</p>
<h2>Independent test evaluation</h2>
<table><tr><th>Metric</th><th>Value</th><th>95% bootstrap interval</th></tr>{metric_rows}</table>
<p>Positive-class precision, recall/sensitivity and F1 refer to malignancy. Specificity is benign recall.
Confusion matrix rows = actual, columns = predicted, class order [benign, malignant]:
TN={test['tn']}, FP={test['fp']}, FN={test['fn']}, TP={test['tp']}.</p>
<p>Intervals use 2,000 stratified test-set bootstrap samples. They are conditional on this trained model and observed test class counts;
they do not include model-selection or retraining uncertainty. This is an internal held-out split from the same source, not external clinical validation.</p>
<img src="test_evaluation.png" alt="Test ROC, precision-recall and confusion matrix">
<h2>Reproduction and artifacts</h2>
<pre>python -m pip install -r requirements.txt
python classification_workflow.py --output results</pre>
<p>The workflow saves model_comparison.csv, outer_fold_results.csv, all randomized-search candidate scores under searches/,
development_oof_predictions.csv, test_predictions.csv, split_manifest.csv, summary.json, best_model.joblib and figures.
The saved pipeline includes preprocessing and expects the 30 feature columns in the original sklearn order.
The model is trained on development data only; the test set remains excluded. Load trusted joblib files only.</p>
<p>Python {esc(summary['environment']['python'])}; scikit-learn {esc(summary['environment']['scikit-learn'])}.
Runtime: {summary['elapsed_seconds']:.1f} seconds. See summary.json for configuration and versions.</p>
<h2>Method references</h2><ul>
<li><a href="https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html">scikit-learn: nested versus non-nested cross-validation</a></li>
<li><a href="https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html">scikit-learn: dataset definition and original labels</a></li>
<li><a href="https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier">CatBoostClassifier documentation</a></li></ul></html>"""
    (output / "report.html").write_text(report, encoding="utf-8")


def run(args):
    start = time.perf_counter()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    searches = output / "searches"
    searches.mkdir(exist_ok=True)
    dataset = load_breast_cancer(as_frame=True)
    X = dataset.data
    y = (dataset.target == 0).astype(int).rename("malignant")
    assert dict(zip(dataset.target_names, [1, 0])) == {"malignant": 1, "benign": 0}
    assert y.value_counts().to_dict() == {0: 357, 1: 212}
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Expected the finite, complete sklearn diagnostic dataset.")
    dev_ids, test_ids = train_test_split(
        np.arange(len(y)), test_size=args.test_size, stratify=y, random_state=args.seed,
    )
    assert set(dev_ids).isdisjoint(test_ids)
    X_dev, y_dev = X.iloc[dev_ids], y.iloc[dev_ids]
    # Test features/labels are accessed for scoring only after the winner is locked.
    manifest = pd.DataFrame({"sample_id": np.arange(len(y)), "target": y})
    manifest["split"] = np.where(manifest.sample_id.isin(test_ids), "test", "development")
    manifest.to_csv(output / "split_manifest.csv", index=False)
    outer = list(StratifiedKFold(args.outer_folds, shuffle=True, random_state=args.seed).split(X_dev, y_dev))
    specs = model_specs(args.seed)
    rows, oof_rows = [], []
    print(f"Data: {X.shape}; development={len(dev_ids)}, test={len(test_ids)}; malignant=1", flush=True)
    for name, (estimator, parameters) in specs.items():
        print(f"\n{name}: nested CV ({args.outer_folds} outer x {args.inner_folds} inner x {args.n_iter} candidates)", flush=True)
        for fold, (train, valid) in enumerate(outer, start=1):
            fold_start = time.perf_counter()
            search = make_search(estimator, parameters, args)
            search.fit(X_dev.iloc[train], y_dev.iloc[train])
            predictions = search.predict(X_dev.iloc[valid]).astype(int).ravel()
            scores = continuous_scores(search.best_estimator_, X_dev.iloc[valid])
            result = metrics(y_dev.iloc[valid], predictions, scores)
            rows.append({"model": name, "fold": fold, **result,
                         "best_inner_auc": search.best_score_,
                         "best_parameters": json.dumps(search.best_params_, default=json_default),
                         "seconds": time.perf_counter() - fold_start})
            oof_rows.extend({"model": name, "sample_id": int(dev_ids[idx]), "fold": fold,
                             "target": int(y_dev.iloc[idx]), "prediction": int(pred), "score": float(score)}
                            for idx, pred, score in zip(valid, predictions, scores))
            save_search(searches / f"{name}_outer_{fold}.csv", search)
            pd.DataFrame(rows).to_csv(output / "outer_fold_results.csv", index=False)
            print(f"  Fold {fold}: AUC={result['roc_auc']:.5f}, sensitivity={result['sensitivity']:.4f}, {rows[-1]['seconds']:.1f}s", flush=True)
    fold_results = pd.DataFrame(rows)
    names = ["roc_auc", "average_precision", "accuracy", "balanced_accuracy", "precision", "sensitivity", "specificity", "f1"]
    comparison = fold_results.groupby("model")[names].agg(["mean", "std"])
    comparison.columns = [f"{metric}_{stat}" for metric, stat in comparison.columns]
    comparison = comparison.reset_index().sort_values(["roc_auc_mean", "model"], ascending=[False, True], kind="stable")
    comparison.to_csv(output / "model_comparison.csv", index=False)
    oof = pd.DataFrame(oof_rows)
    assert oof.groupby("model").sample_id.nunique().eq(len(dev_ids)).all()
    assert not oof.duplicated(["model", "sample_id"]).any()
    assert set(oof.sample_id).isdisjoint(test_ids)
    oof.to_csv(output / "development_oof_predictions.csv", index=False)
    selected = str(comparison.iloc[0]["model"])
    print(f"\nSelected by outer CV ROC AUC: {selected}; final tuning on development data.", flush=True)
    estimator, parameters = specs[selected]
    final = make_search(estimator, parameters, args)
    final.fit(X_dev, y_dev)
    save_search(searches / f"{selected}_final.csv", final)
    joblib.dump(final.best_estimator_, output / "best_model.joblib")
    # This is the only test-set model evaluation in the workflow.
    X_test, y_test = X.iloc[test_ids], y.iloc[test_ids]
    predictions = final.predict(X_test).astype(int).ravel()
    scores = continuous_scores(final.best_estimator_, X_test)
    test_metrics = metrics(y_test, predictions, scores)
    pd.DataFrame({"sample_id": test_ids, "target": y_test.to_numpy(),
                  "prediction": predictions, "score": scores}).to_csv(output / "test_predictions.csv", index=False)
    import catboost
    import scipy
    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": vars(args),
        "data": {"samples": len(y), "features": X.shape[1], "malignant": int(y.sum()),
                 "benign": int((y == 0).sum()), "development_samples": len(dev_ids),
                 "test_samples": len(test_ids), "development_malignant": int(y_dev.sum()),
                 "test_malignant": int(y_test.sum()), "missing_values": int(X.isna().sum().sum()),
                 "feature_names": list(X.columns), "target_mapping": {"0": "benign", "1": "malignant"}},
        "selection_metric": "mean outer-fold ROC AUC; alphabetical model name breaks exact ties",
        "selected_model": selected,
        "final_best_parameters": final.best_params_,
        "final_search_best_inner_auc": float(final.best_score_),
        "test_evaluation": test_metrics,
        "test_bootstrap_95_percent_intervals": bootstrap_intervals(y_test.to_numpy(), predictions, scores, args.seed + 2),
        "test_classification_report": classification_report(y_test, predictions, labels=[0, 1], target_names=["benign", "malignant"], output_dict=True, zero_division=0),
        "model_comparison": comparison.to_dict(orient="records"),
        "environment": {"python": platform.python_version(), "scikit-learn": sklearn_version,
                        "catboost": catboost.__version__, "numpy": np.__version__,
                        "pandas": pd.__version__, "scipy": scipy.__version__,
                        "matplotlib": matplotlib.__version__, "joblib": joblib.__version__},
        "elapsed_seconds": time.perf_counter() - start,
    }
    write_plots(output, comparison, y_test, predictions, scores, selected)
    summary["elapsed_seconds"] = time.perf_counter() - start
    save_json(output / "summary.json", summary)
    write_report(output, summary, comparison)
    print(comparison[["model", "roc_auc_mean", "roc_auc_std"]].to_string(index=False), flush=True)
    print("\nIndependent test:\n" + json.dumps(test_metrics, indent=2), flush=True)
    print(f"\nSaved results to {output}; elapsed {summary['elapsed_seconds']:.1f}s", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--n-iter", type=int, default=12)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if not 0 < args.test_size < 1:
        parser.error("--test-size must be strictly between 0 and 1")
    if args.outer_folds < 2 or args.inner_folds < 2 or args.n_iter < 1 or args.jobs < 1:
        parser.error("folds must be >=2; n-iter and jobs must be >=1")
    return args


if __name__ == "__main__":
    run(parse_args())
