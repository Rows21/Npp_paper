"""Behavioral checks for labels, split isolation, and fold-local preprocessing."""

import unittest

import numpy as np
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_validate

from classification_workflow import build_candidates, load_data, positive_scores, split_indices


class WorkflowTests(unittest.TestCase):
    def test_target_mapping(self):
        X, y = load_data()
        original = load_breast_cancer()
        np.testing.assert_array_equal(y, 1 - original.target)
        self.assertEqual(X.shape, (569, 30))
        self.assertEqual(int(y.sum()), 212)

    def test_stratified_split_is_disjoint_and_reproducible(self):
        _, y = load_data()
        train, test = split_indices(y)
        self.assertEqual((len(train), len(test)), (455, 114))
        self.assertFalse(np.intersect1d(train, test).size)
        np.testing.assert_array_equal(np.sort(np.r_[train, test]), np.arange(569))
        self.assertEqual(int(y.iloc[test].sum()), 42)
        repeated_train, repeated_test = split_indices(y)
        np.testing.assert_array_equal(train, repeated_train)
        np.testing.assert_array_equal(test, repeated_test)

    def test_preprocessing_fits_each_fold_training_data(self):
        # Missing values exercise imputation; extreme observations expose leakage.
        X = np.array([[i, i * i] for i in range(12)], dtype=float)
        X[1, 0] = np.nan
        X[6, 1] = np.nan
        X[-1] = [10000, 20000]
        y = np.tile([0, 1], 6)
        splits = list(StratifiedKFold(3, shuffle=True, random_state=7).split(X, y))
        for name, (pipeline, _) in build_candidates().items():
            self.assertEqual(pipeline.named_steps['imputer'].strategy, 'median')
            self.assertEqual('scaler' in pipeline.named_steps, name in ('LR', 'SVM'))
        for name in ('LR', 'SVM'):
            pipeline = clone(build_candidates()[name][0])
            result = cross_validate(pipeline, X, y, cv=splits, return_estimator=True, error_score='raise')
            for (fit_ids, _), estimator in zip(splits, result['estimator']):
                medians = np.nanmedian(X[fit_ids], axis=0)
                np.testing.assert_allclose(estimator.named_steps['imputer'].statistics_, medians)
                imputed_train = np.where(np.isnan(X[fit_ids]), medians, X[fit_ids])
                np.testing.assert_allclose(estimator.named_steps['scaler'].mean_, imputed_train.mean(axis=0))
                self.assertEqual(int(estimator.named_steps['scaler'].n_samples_seen_), len(fit_ids))

    def test_scores_are_oriented_toward_malignant(self):
        X = np.array([[-3], [-2], [-1], [1], [2], [3]], dtype=float)
        y = np.array([0, 0, 0, 1, 1, 1])
        for name in ('LR', 'SVM'):
            estimator = clone(build_candidates()[name][0]).fit(X, y)
            scores, kind = positive_scores(estimator, X)
            self.assertGreater(scores[-1], scores[0])
            if name == 'LR':
                np.testing.assert_allclose(scores, estimator.predict_proba(X)[:, 1])
                self.assertEqual(kind, 'malignant_probability')
            else:
                np.testing.assert_allclose(scores, estimator.decision_function(X))
                self.assertEqual(kind, 'malignant_decision_function')

    def test_catboost_class_weight_search_settings_are_valid(self):
        X, y = load_data()
        pipeline, space = build_candidates()['CatBoost']
        for setting in space['model__auto_class_weights']:
            estimator = clone(pipeline).set_params(
                model__auto_class_weights=setting, model__iterations=2,
            )
            estimator.fit(X.iloc[:100], y.iloc[:100])
            scores, _ = positive_scores(estimator, X.iloc[:5])
            self.assertTrue(np.isfinite(scores).all())


if __name__ == '__main__':
    unittest.main(verbosity=2)
