"""Audit saved artifacts and reproduce predictions from the persisted model."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from classification_workflow import evaluate, get_outputs, load_data, write_json


def verify(directory):
    output = Path(directory)
    config = json.loads((output / "experiment.json").read_text(encoding="utf-8"))
    split = pd.read_csv(output / "split_assignments.csv")
    train_ids = set(split.loc[split["split"] == "train", "sample_id"])
    test_ids = set(split.loc[split["split"] == "test", "sample_id"])
    assert not train_ids & test_ids
    assert len(train_ids) == config["training_samples"]
    assert len(test_ids) == config["test_samples"]
    features, target = load_data()
    np.testing.assert_array_equal(split["target"], target.loc[split["sample_id"]])

    oof = pd.read_csv(output / "nested_cv_predictions.csv")
    folds = pd.read_csv(output / "nested_cv_folds.csv")
    comparison = pd.read_csv(output / "model_comparison.csv")
    assert set(comparison["model"]) == {"RF", "SVM", "LR", "CatBoost"}
    assert len(folds) == 4 * config["outer_folds"]
    reference_assignments = None
    for name in comparison["model"]:
        model_rows = oof[oof["model"] == name]
        assert set(model_rows["sample_id"]) == train_ids
        assert model_rows["sample_id"].is_unique
        assignments = model_rows.set_index("sample_id")["fold"].sort_index()
        if reference_assignments is None:
            reference_assignments = assignments
        else:
            pd.testing.assert_series_equal(assignments, reference_assignments)
        for fold in range(1, config["outer_folds"] + 1):
            candidate_scores = pd.read_csv(output / f"search_{name}_outer_{fold}.csv")
            assert len(candidate_scores) == config["search_iterations"]
            assert np.isfinite(candidate_scores["mean_test_roc_auc"]).all()
        expected_auc = folds.loc[folds["model"] == name, "roc_auc"].mean()
        actual_auc = comparison.loc[comparison["model"] == name, "roc_auc_mean"].iloc[0]
        np.testing.assert_allclose(actual_auc, expected_auc)
    ranked = comparison.sort_values(["roc_auc_mean", "average_precision_mean", "model"], ascending=[False, False, True])
    assert ranked.iloc[0]["model"] == config["selected_model"]
    final_search = pd.read_csv(output / "final_search.csv")
    assert len(final_search) == config["search_iterations"]
    assert np.isfinite(final_search["mean_test_roc_auc"]).all()
    np.testing.assert_allclose(final_search["mean_test_roc_auc"].max(), config["final_search_best_roc_auc"])

    saved_predictions = pd.read_csv(output / "test_predictions.csv")
    assert saved_predictions["sample_id"].is_unique
    assert set(saved_predictions["sample_id"]) == test_ids
    model = joblib.load(output / "best_model.joblib")
    assert list(model.classes_) == [0, 1]
    predictions, probabilities, scores = get_outputs(model, features.loc[saved_predictions["sample_id"]])
    np.testing.assert_array_equal(predictions, saved_predictions["prediction"])
    np.testing.assert_allclose(probabilities, saved_predictions["malignant_probability"], atol=1e-12)
    np.testing.assert_allclose(scores, saved_predictions["ranking_score"], atol=1e-12)
    actual_metrics = evaluate(target.loc[saved_predictions["sample_id"]], predictions, probabilities, scores)
    expected_metrics = json.loads((output / "test_metrics.json").read_text(encoding="utf-8"))
    for name, value in actual_metrics.items():
        np.testing.assert_allclose(value, expected_metrics[name], atol=1e-12)
    write_json(output / "verification.json", {
        "status": "passed", "models_compared": 4,
        "outer_fold_results": len(folds), "training_oof_predictions": len(oof),
        "heldout_predictions_reproduced": len(predictions),
        "checks": ["disjoint train/test sample IDs", "correct target mapping",
            "matching outer folds for all algorithms", "no holdout rows in OOF predictions",
            "complete finite candidate scores", "selection agrees with CV ranking",
            "saved model reproduces test predictions and metrics"],
    })
    print(f"Artifact audit passed: 4 classifiers, {len(folds)} outer folds, {len(predictions)} reproduced test predictions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", default="results")
    verify(parser.parse_args().directory)
