"""Structural safeguards for label meaning, holdout separation, and fold preprocessing."""

import unittest

import numpy as np
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import KFold, cross_validate

from classification_workflow import build_candidates, load_data, split_data


class WorkflowTests(unittest.TestCase):
    def test_malignant_is_positive(self):
        features, target = load_data()
        original = load_breast_cancer()
        np.testing.assert_array_equal(target, 1 - original.target)
        self.assertEqual(features.shape, (569, 30))
        self.assertEqual(target.value_counts().to_dict(), {0: 357, 1: 212})

    def test_stratified_independent_reproducible_split(self):
        features, target = load_data()
        train, test, y_train, y_test = split_data(features, target)
        self.assertEqual((len(train), len(test)), (455, 114))
        self.assertTrue(set(train.index).isdisjoint(test.index))
        self.assertEqual(set(train.index) | set(test.index), set(features.index))
        self.assertEqual(y_train.value_counts().to_dict(), {0: 285, 1: 170})
        self.assertEqual(y_test.value_counts().to_dict(), {0: 72, 1: 42})
        np.testing.assert_array_equal(split_data(features, target)[0].index, train.index)

    def test_required_preprocessing_for_all_four_models(self):
        candidates = build_candidates()
        self.assertEqual(set(candidates), {"RF", "SVM", "LR", "CatBoost"})
        for name, (pipeline, _) in candidates.items():
            self.assertEqual(pipeline.named_steps["imputer"].strategy, "median")
            self.assertEqual("scaler" in pipeline.named_steps, name in {"LR", "SVM"})
            self.assertFalse(hasattr(pipeline.named_steps["imputer"], "statistics_"))

    def test_preprocessing_is_refitted_on_each_fold_and_handles_missing_values(self):
        # Different fold distributions make accidental global fitting observable.
        features = np.array([[0., 1.], [1., np.nan], [2., 3.], [3., 4.],
                             [20., 21.], [21., np.nan], [22., 23.], [23., 24.]])
        target = np.array([0, 1, 0, 1, 0, 1, 0, 1])
        splits = list(KFold(n_splits=2).split(features))
        for name in ("LR", "SVM"):
            pipeline = clone(build_candidates()[name][0])
            result = cross_validate(pipeline, features, target, cv=splits,
                                    return_estimator=True, error_score="raise")
            for estimator, (train, validation) in zip(result["estimator"], splits):
                expected_medians = np.nanmedian(features[train], axis=0)
                imputer = estimator.named_steps["imputer"]
                np.testing.assert_allclose(imputer.statistics_, expected_medians)
                self.assertFalse(np.allclose(expected_medians, np.nanmedian(features, axis=0)))
                imputed_train = imputer.transform(features[train])
                np.testing.assert_allclose(estimator.named_steps["scaler"].mean_, imputed_train.mean(axis=0))
                self.assertTrue(np.isfinite(estimator.decision_function(features[validation])).all())

    def test_catboost_accepts_every_class_weight_search_value(self):
        features, target = load_data()
        pipeline, space = build_candidates()["CatBoost"]
        for value in space["classifier__auto_class_weights"]:
            estimator = clone(pipeline).set_params(
                classifier__auto_class_weights=value,
                classifier__iterations=5,
                classifier__depth=2,
            )
            estimator.fit(features.iloc[:50], target.iloc[:50])
            self.assertEqual(estimator.predict_proba(features.iloc[:3]).shape, (3, 2))


if __name__ == "__main__":
    unittest.main(verbosity=2)
