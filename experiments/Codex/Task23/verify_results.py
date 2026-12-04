"""Audit saved artifacts without refitting models or changing model selection."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from numpy.testing import assert_allclose

from classification_workflow import evaluate_predictions, load_data, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    output = parser.parse_args().output
    results = json.loads((output / "results.json").read_text(encoding="utf-8"))
    protocol = results["protocol"]
    split = json.loads((output / "split_indices.json").read_text(encoding="utf-8"))
    outer = json.loads((output / "outer_splits.json").read_text(encoding="utf-8"))
    train_ids, test_ids = set(split["training_ids"]), set(split["test_ids"])
    X, y = load_data()
    assert not train_ids & test_ids
    assert train_ids | test_ids == set(X.index)
    assert len(train_ids) == 455 and len(test_ids) == 114
    assert results["dataset"]["fingerprint"] == joblib.hash((X, y))

    validation_ids = []
    for fold in outer:
        fit, val = set(fold["fit_ids"]), set(fold["validation_ids"])
        assert not fit & val
        assert fit | val == train_ids
        assert not (fit | val) & test_ids
        validation_ids.extend(fold["validation_ids"])
    assert len(validation_ids) == len(set(validation_ids)) == 455

    folds = pd.read_csv(output / "outer_fold_metrics.csv")
    oof = pd.read_csv(output / "out_of_fold_predictions.csv")
    comparison = pd.read_csv(output / "model_comparison.csv")
    assert len(comparison) == 4
    assert len(folds) == 4 * protocol["outer_folds"]
    assert len(oof) == 4 * 455
    for name, group in oof.groupby("model"):
        assert set(group.sample_id) == train_ids
        assert group.sample_id.nunique() == len(group)
        np.testing.assert_array_equal(group.y_true, y.loc[group.sample_id])
        for fold, predictions in group.groupby("fold"):
            partition = outer[int(fold) - 1]
            assert set(predictions.sample_id) == set(partition["validation_ids"])
            recomputed = evaluate_predictions(predictions.y_true, predictions.y_pred, predictions.score)
            saved = folds[(folds.model == name) & (folds.fold == fold)].iloc[0]
            for metric, value in recomputed.items():
                assert_allclose(saved[metric], value, rtol=1e-12, atol=1e-12)
        row = comparison[comparison.model == name].iloc[0]
        model_folds = folds[folds.model == name]
        for column in comparison.columns:
            if column.endswith("_mean"):
                assert_allclose(row[column], model_folds[column[:-5]].mean())
            elif column.endswith("_std"):
                assert_allclose(row[column], model_folds[column[:-4]].std(ddof=1))

    ranked = comparison.sort_values(["roc_auc_mean", "recall_mean", "model"], ascending=[False, False, True])
    assert results["selected_model"] == ranked.iloc[0].model
    search_files = list((output / "searches").glob("*.csv"))
    assert len(search_files) == 4 * protocol["outer_folds"] + 1
    for path in search_files:
        candidates = pd.read_csv(path)
        assert len(candidates) == protocol["n_iter"]
        scores = candidates.filter(regex=r"^split\d+_test_").to_numpy()
        assert np.isfinite(scores).all()

    final = pd.read_csv(output / "searches" / "final_selected_model.csv")
    chosen = final.loc[final.mean_test_roc_auc.idxmax()]
    for key, value in results["best_parameters"].items():
        saved_value = chosen["param_" + key]
        if isinstance(value, (int, float)):
            assert_allclose(saved_value, value, rtol=1e-12, atol=1e-12)
        elif value is None:
            assert pd.isna(saved_value)
        else:
            assert saved_value == value
    assert_allclose(chosen.mean_test_roc_auc, results["final_search_best_inner_roc_auc"])
    model = joblib.load(output / "best_model.joblib")
    for key, value in results["best_parameters"].items():
        assert model.get_params()[key] == value
    train_X = X.loc[split["training_ids"]]
    assert_allclose(model.named_steps["imputer"].statistics_, train_X.median().to_numpy())
    if "scaler" in model.named_steps:
        filled = model.named_steps["imputer"].transform(train_X)
        assert_allclose(model.named_steps["scaler"].mean_, filled.mean(axis=0))
        assert_allclose(model.named_steps["scaler"].var_, filled.var(axis=0))

    test = pd.read_csv(output / "test_predictions.csv")
    assert len(test) == test.sample_id.nunique() == 114
    assert set(test.sample_id) == test_ids
    np.testing.assert_array_equal(test.y_true, y.loc[test.sample_id])
    recomputed = evaluate_predictions(test.y_true, test.y_pred, test.malignant_score)
    for metric, value in recomputed.items():
        assert_allclose(results["test_metrics"][metric], value, rtol=1e-12, atol=1e-12)
    for filename in ["report.html", "cv_comparison.png", "test_evaluation.png"]:
        assert (output / filename).stat().st_size > 1000
    summary = {"status": "passed", "models": 4, "outer_folds_per_model": protocol["outer_folds"],
               "searches": len(search_files), "candidate_configurations_per_search": protocol["n_iter"],
               "out_of_fold_predictions": len(oof), "independent_test_predictions": len(test),
               "checks": ["target and dataset identity", "disjoint exhaustive partitions",
                          "outer-fold coverage", "all saved fold metrics recomputed",
                          "comparison means and SDs recomputed", "training-only classifier selection",
                          "all candidate fold scores finite", "selected parameters match saved model",
                          "saved preprocessing matches training statistics", "test metrics recomputed",
                          "report and chart artifacts present"]}
    write_json(output / "verification.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
