"""Check label semantics, actual fold isolation, and executed-run artifacts."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_validate

from workflow import build_models, load_data


def test_target_mapping_and_independent_stratified_split():
    X_train, X_test, y_train, y_test = load_data()
    source = load_breast_cancer(as_frame=True)
    assert (len(X_train), len(X_test)) == (455, 114)
    assert set(X_train.index).isdisjoint(X_test.index)
    assert set(X_train.index) | set(X_test.index) == set(source.data.index)
    for X, y in [(X_train, y_train), (X_test, y_test)]:
        names = source.target_names[source.target.loc[X.index].to_numpy()]
        np.testing.assert_array_equal(y, (names == "malignant").astype(int))
        assert abs(y.mean() - (source.target == 0).mean()) < 0.01


@pytest.mark.parametrize("name", ["RF", "SVM", "LR", "CatBoost"])
def test_missing_values_supported_by_every_classifier(name):
    # Fit each real classifier on missing-valued training data and predict missing-valued data.
    X_train, X_test, y_train, _ = load_data()
    X_train, X_test = X_train.copy(), X_test.copy()
    X_train.iloc[::4, 0] = np.nan
    X_test.iloc[::3, 1] = np.nan
    pipeline = build_models()[name][0]
    if name == "RF":
        pipeline.set_params(classifier__n_estimators=5)
    elif name == "CatBoost":
        # SearchCV passes parameters via set_params; CatBoost requires the string "None".
        pipeline.set_params(classifier__iterations=5, classifier__auto_class_weights="None")
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    assert set(np.asarray(predictions).reshape(-1)) <= {0, 1}


def test_preprocessing_fits_each_fold_training_rows_only():
    # Fold-dependent locations and missing values expose a global fit immediately.
    X = pd.DataFrame({
        "a": np.arange(24, dtype=float) ** 3,
        "b": np.arange(24, dtype=float) * 17,
    })
    X.loc[[1, 4, 9, 15, 20], "a"] = np.nan
    y = np.tile([0, 1], 12)
    folds = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=42).split(X, y))
    for name in ("LR", "SVM"):
        result = cross_validate(build_models()[name][0], X, y, cv=folds, return_estimator=True)
        for (train_idx, _), fitted in zip(folds, result["estimator"]):
            train = X.iloc[train_idx].to_numpy()
            medians = np.nanmedian(train, axis=0)
            np.testing.assert_allclose(fitted["imputer"].statistics_, medians)
            imputed = np.where(np.isnan(train), medians, train)
            np.testing.assert_allclose(fitted["scaler"].mean_, imputed.mean(axis=0))
            assert fitted["scaler"].n_samples_seen_ == len(train_idx)


def test_executed_run_artifacts_preserve_test_isolation_and_predictions():
    output = Path(__file__).resolve().parents[1] / "results"
    if not (output / "results.json").exists():
        pytest.skip("Run workflow.py first to verify execution artifacts")
    report = json.loads((output / "results.json").read_text())
    split = json.loads((output / "split.json").read_text())
    folds = json.loads((output / "cv_folds.json").read_text())
    selection = json.loads((output / "selection.json").read_text())
    train_ids, test_ids = set(split["train_ids"]), set(split["test_ids"])
    validation_ids = []
    for fold in folds:
        fit_ids, val_ids = set(fold["train_ids"]), set(fold["validation_ids"])
        assert fit_ids.isdisjoint(val_ids)
        assert fit_ids | val_ids == train_ids
        assert (fit_ids | val_ids).isdisjoint(test_ids)
        validation_ids.extend(val_ids)
    assert sorted(validation_ids) == sorted(train_ids)
    comparison = pd.read_csv(output / "model_comparison.csv")
    assert set(comparison.model) == {"RF", "SVM", "LR", "CatBoost"}
    assert comparison.iloc[0].model == report["winner"] == selection["winner"]
    assert selection["test_used_for_selection"] is False
    for name in comparison.model:
        search = pd.read_csv(output / f"search_{name}.csv")
        assert len(search) == report["configuration"]["candidates_per_model"]
        assert search.mean_test_roc_auc.notna().all()
    predictions = pd.read_csv(output / "test_predictions.csv")
    assert set(predictions.sample_id) == test_ids
    source = load_breast_cancer(as_frame=True)
    pipeline = joblib.load(output / "best_pipeline.joblib")
    np.testing.assert_array_equal(
        pipeline.predict(source.data.loc[predictions.sample_id]).reshape(-1), predictions.y_pred
    )
    expected_medians = source.data.loc[split["train_ids"]].median().to_numpy()
    np.testing.assert_allclose(pipeline["imputer"].statistics_, expected_medians)
