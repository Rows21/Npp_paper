"""Focused checks for encoding, leakage prevention, scoring and split integrity."""

import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_validate

from classification_workflow import (
    build_models, evaluate_predictions, load_data, make_search, positive_scores,
    search_results_frame, split_data,
)


class WorkflowTests(unittest.TestCase):
    def test_target_and_stratified_independent_split(self):
        X, y = load_data()
        original = load_breast_cancer()
        np.testing.assert_array_equal(y, 1 - original.target)
        self.assertEqual(y.value_counts().to_dict(), {0: 357, 1: 212})
        train_X, test_X, train_y, test_y = split_data(X, y, 42)
        self.assertEqual((len(train_y), len(test_y)), (455, 114))
        self.assertFalse(set(train_X.index) & set(test_X.index))
        self.assertEqual(set(train_X.index) | set(test_X.index), set(X.index))
        self.assertEqual(train_y.value_counts().to_dict(), {0: 285, 1: 170})
        self.assertEqual(test_y.value_counts().to_dict(), {0: 72, 1: 42})

    def test_cv_fits_medians_and_scalers_on_each_training_fold(self):
        # Extreme values and missing entries make global preprocessing detectable.
        X = pd.DataFrame({"a": [np.nan, 1, 2, 3, 5, 8, 13, 21, 1000, 2000, 3000, 4000],
                          "b": [1, 2, np.nan, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]})
        y = pd.Series([0, 1] * 6)
        folds = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=42).split(X, y))
        for name in ["SVM", "Logistic Regression"]:
            estimator = build_models(42)[name][0]
            result = cross_validate(estimator, X, y, cv=folds, return_estimator=True, error_score="raise")
            for fitted, (train, val) in zip(result["estimator"], folds):
                median = np.nanmedian(X.iloc[train].to_numpy(), axis=0)
                assert_allclose(fitted.named_steps["imputer"].statistics_, median)
                filled = X.iloc[train].fillna(pd.Series(median, index=X.columns))
                assert_allclose(fitted.named_steps["scaler"].mean_, filled.mean(axis=0))
                assert_allclose(fitted.named_steps["scaler"].var_, filled.var(axis=0, ddof=0))
                before = fitted.named_steps["imputer"].statistics_.copy()
                fitted.predict(X.iloc[val] * 1e6)
                assert_allclose(fitted.named_steps["imputer"].statistics_, before)

    def test_all_four_pipelines_handle_missing_values_and_positive_scores(self):
        X, y = load_data()
        X = X.iloc[:80].copy()
        X.iloc[::5, 0] = np.nan
        for name, (estimator, _) in build_models(42).items():
            model = clone(estimator)
            if name == "Random Forest":
                model.set_params(classifier__n_estimators=10)
            elif name == "CatBoost":
                model.set_params(classifier__iterations=10, classifier__depth=3)
            model.fit(X, y.iloc[:80])
            score, kind = positive_scores(model, X)
            self.assertEqual(score.shape, (80,))
            self.assertTrue(np.isfinite(score).all())
            if kind == "probability":
                assert_allclose(score, model.predict_proba(X)[:, list(model.classes_).index(1)])
            else:
                assert_allclose(score, model.decision_function(X))
            self.assertEqual("scaler" in model.named_steps, name in ["SVM", "Logistic Regression"])

    def test_malignant_metrics_use_positive_class_one(self):
        metrics = evaluate_predictions([0, 0, 1, 1, 1], [0, 1, 0, 1, 1], [0.1, 0.7, 0.3, 0.8, 0.9])
        self.assertEqual([metrics[k] for k in ["tn", "fp", "fn", "tp"]], [1, 1, 1, 2])
        self.assertAlmostEqual(metrics["recall"], 2 / 3)
        self.assertAlmostEqual(metrics["precision"], 2 / 3)
        self.assertAlmostEqual(metrics["specificity"], 1 / 2)

    def test_hyperparameter_search_accepts_all_class_weight_options(self):
        X, y = load_data()
        for name, (model, space) in build_models(42).items():
            if name == "Random Forest":
                space["classifier__n_estimators"] = [5]
            if name == "CatBoost":
                space["classifier__iterations"] = [5]
                # Explicitly exercise both enum values through set_params/refits.
                for weight in space["classifier__auto_class_weights"]:
                    clone(model).set_params(classifier__iterations=5, classifier__depth=3,
                                            classifier__auto_class_weights=weight).fit(X.iloc[:80], y.iloc[:80])
            args = SimpleNamespace(n_iter=2, seed=42, jobs=1)
            cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
            search = make_search(model, space, args, cv).fit(X.iloc[:80], y.iloc[:80])
            frame = search_results_frame(search)
            self.assertEqual(len(frame), 2)
            self.assertTrue(np.isfinite(frame.mean_test_roc_auc).all())


if __name__ == "__main__":
    unittest.main()
