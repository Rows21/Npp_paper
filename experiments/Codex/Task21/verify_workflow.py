"""Independently audit completed workflow artifacts, without retraining."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, train_test_split

from classification_workflow import continuous_scores, metrics, save_json


def verify(output):
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    config = summary["configuration"]
    data = load_breast_cancer(as_frame=True)
    y = (data.target == 0).astype(int)
    manifest = pd.read_csv(output / "split_manifest.csv")
    oof = pd.read_csv(output / "development_oof_predictions.csv")
    folds = pd.read_csv(output / "outer_fold_results.csv")
    comparison = pd.read_csv(output / "model_comparison.csv")
    test = pd.read_csv(output / "test_predictions.csv")
    expected_dev, expected_test = train_test_split(
        np.arange(len(y)), test_size=config["test_size"], stratify=y, random_state=config["seed"],
    )
    dev_ids = manifest.loc[manifest.split == "development", "sample_id"].to_numpy()
    test_ids = manifest.loc[manifest.split == "test", "sample_id"].to_numpy()
    np.testing.assert_array_equal(manifest.sample_id, np.arange(len(y)))
    np.testing.assert_array_equal(manifest.target, y)
    np.testing.assert_array_equal(np.sort(expected_dev), dev_ids)
    np.testing.assert_array_equal(np.sort(expected_test), test_ids)
    assert set(dev_ids).isdisjoint(test_ids)
    assert set(oof.model) == set(comparison.model) == {"RF", "SVM", "LR", "CatBoost"}
    assert not oof.duplicated(["model", "sample_id"]).any()
    expected_outer = list(StratifiedKFold(
        config["outer_folds"], shuffle=True, random_state=config["seed"],
    ).split(data.data.iloc[expected_dev], y.iloc[expected_dev]))
    metric_names = ["roc_auc", "average_precision", "accuracy", "balanced_accuracy", "precision", "sensitivity", "specificity", "f1"]
    for name in comparison.model:
        model_oof = oof[oof.model == name]
        assert set(model_oof.sample_id) == set(dev_ids)
        assert set(model_oof.sample_id).isdisjoint(test_ids)
        for fold, (_, valid) in enumerate(expected_outer, start=1):
            predictions = model_oof[model_oof.fold == fold]
            assert set(predictions.sample_id) == set(expected_dev[valid])
            np.testing.assert_array_equal(predictions.target, y.iloc[predictions.sample_id])
            recomputed = metrics(predictions.target, predictions.prediction, predictions.score)
            row = folds[(folds.model == name) & (folds.fold == fold)].iloc[0]
            for metric in metric_names:
                np.testing.assert_allclose(row[metric], recomputed[metric], atol=1e-12)
            candidates = pd.read_csv(output / "searches" / f"{name}_outer_{fold}.csv")
            assert len(candidates) == config["n_iter"]
            np.testing.assert_allclose(candidates.mean_test_score.max(), row.best_inner_auc)
        row = comparison[comparison.model == name].iloc[0]
        for metric in metric_names:
            values = folds.loc[folds.model == name, metric]
            np.testing.assert_allclose(row[f"{metric}_mean"], values.mean(), atol=1e-12)
            np.testing.assert_allclose(row[f"{metric}_std"], values.std(ddof=1), atol=1e-12)
    winner = comparison.sort_values(["roc_auc_mean", "model"], ascending=[False, True]).iloc[0].model
    assert summary["selected_model"] == winner
    fitted = joblib.load(output / "best_model.joblib")
    np.testing.assert_array_equal(fitted.classes_, [0, 1])
    np.testing.assert_allclose(
        fitted.named_steps["imputer"].statistics_, data.data.iloc[expected_dev].median().to_numpy(),
    )
    if "scaler" in fitted.named_steps:
        np.testing.assert_allclose(fitted.named_steps["scaler"].mean_, data.data.iloc[expected_dev].mean())
        np.testing.assert_allclose(fitted.named_steps["scaler"].var_, data.data.iloc[expected_dev].var(ddof=0))
    assert set(test.sample_id) == set(test_ids)
    assert len(test) == len(test_ids) and test.sample_id.is_unique
    np.testing.assert_array_equal(test.target, y.iloc[test.sample_id])
    X_test = data.data.iloc[test.sample_id]
    np.testing.assert_array_equal(test.prediction, fitted.predict(X_test).ravel())
    np.testing.assert_allclose(test.score, continuous_scores(fitted, X_test), rtol=1e-12, atol=1e-12)
    recomputed = metrics(test.target, test.prediction, test.score)
    for name, value in recomputed.items():
        np.testing.assert_allclose(value, summary["test_evaluation"][name], atol=1e-12)
    assert sum(recomputed[k] for k in ["tn", "fp", "fn", "tp"]) == len(test_ids)
    for name, (low, high) in summary["test_bootstrap_95_percent_intervals"].items():
        assert 0 <= low <= high <= 1, name
    result = {
        "status": "passed",
        "checks": ["target inversion and reproducible stratified split", "development/test disjointness",
                   "all four classifiers and shared outer folds", "exactly one OOF prediction per development row per classifier",
                   "outer metrics independently recomputed", "search candidate counts and best inner scores",
                   "CV means and sample standard deviations", "winner chosen solely by development CV",
                   "saved imputer/scaler fitted on development data", "serialized pipeline predictions and positive-class scores",
                   "test metrics independently recomputed", "bootstrap interval bounds"],
    }
    save_json(output / "verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    verify(parser.parse_args().output)
