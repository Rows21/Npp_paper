"""Checks for positive-label semantics and preprocessing leakage."""

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import cross_validate

from classification_workflow import _metrics, build_searches, load_data


def test_load_data_encodes_malignant_as_one():
    X, y = load_data()
    assert X.shape == (569, 30)
    assert X.index.equals(y.index)
    assert y.value_counts().to_dict() == {0: 357, 1: 212}
    assert y.iloc[0] == 1  # First dataset record is malignant.


def test_searches_keep_preprocessing_inside_cv():
    searches = build_searches(n_jobs=1)
    assert set(searches) == {"Random Forest", "SVM", "Logistic Regression", "CatBoost"}
    for name, search in searches.items():
        assert search.estimator.named_steps["imputer"].strategy == "median"
        assert ("scaler" in search.estimator.named_steps) == (name in {"SVM", "Logistic Regression"})
        assert search.cv.n_splits == 5
        assert search.cv.shuffle
        assert search.refit == "roc_auc"
        assert search.error_score == "raise"
        assert not hasattr(search.estimator.named_steps["imputer"], "statistics_")


def test_cv_imputer_and_scaler_learn_only_fold_training_data():
    X = np.array([[1.], [2.], [np.nan], [10.], [20.], [30.],
                  [100.], [200.], [np.nan], [1000.], [2000.], [3000.]])
    y = np.array([0, 1] * 6)
    # Deliberately shifted validation distributions expose full-data fitting.
    folds = [
        (np.arange(4, 12), np.arange(0, 4)),
        (np.r_[0:4, 8:12], np.arange(4, 8)),
        (np.arange(0, 8), np.arange(8, 12)),
    ]
    pipeline = clone(build_searches(n_jobs=1)["Logistic Regression"].estimator)
    cv = cross_validate(pipeline, X, y, cv=folds, return_estimator=True, error_score="raise")
    for estimator, (train, valid) in zip(cv["estimator"], folds):
        median = np.nanmedian(X[train], axis=0)
        np.testing.assert_allclose(estimator["imputer"].statistics_, median)
        imputed = np.where(np.isnan(X[train]), median, X[train])
        np.testing.assert_allclose(estimator["scaler"].mean_, imputed.mean(axis=0))
        assert estimator["scaler"].n_samples_seen_ == len(train)
    assert not hasattr(pipeline["imputer"], "statistics_")


def test_metrics_treat_malignant_as_positive():
    metrics = _metrics(
        np.array([0, 0, 0, 1, 1]), np.array([0, 0, 1, 0, 1]),
        np.array([0.1, 0.2, 0.7, 0.4, 0.9]),
    )
    assert metrics["accuracy"] == 3 / 5
    assert metrics["precision"] == 1 / 2
    assert metrics["recall"] == 1 / 2
    assert metrics["specificity"] == 2 / 3
    assert metrics["f1"] == 1 / 2
