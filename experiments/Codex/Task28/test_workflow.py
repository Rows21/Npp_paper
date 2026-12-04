"""Checks for target semantics, fold isolation, missing inputs and evaluation."""

import unittest

import numpy as np
import pandas as pd
from sklearn.base import is_classifier
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from classification_workflow import build_search_spaces, evaluate, load_split


class WorkflowTests(unittest.TestCase):
    def test_target_and_stratified_split(self):
        X, y, train_ids, test_ids = load_split()
        original = load_breast_cancer()
        np.testing.assert_array_equal(y.to_numpy(), 1 - original.target)
        self.assertEqual((len(train_ids), len(test_ids)), (455, 114))
        self.assertEqual((int(y.sum()), int((y == 0).sum())), (212, 357))
        self.assertFalse(set(train_ids) & set(test_ids))
        self.assertEqual(set(train_ids) | set(test_ids), set(range(len(X))))
        self.assertEqual(int(y.iloc[test_ids].sum()), 42)
        np.testing.assert_array_equal(load_split()[2], train_ids)

    def test_all_classifiers_have_correct_unfitted_preprocessing(self):
        spaces = build_search_spaces()
        self.assertEqual(set(spaces), {"Random Forest", "SVM", "Logistic Regression", "CatBoost"})
        for name, (pipeline, _) in spaces.items():
            with self.subTest(model=name):
                self.assertTrue(is_classifier(pipeline))
                self.assertEqual(pipeline.named_steps["imputer"].strategy, "median")
                self.assertFalse(hasattr(pipeline.named_steps["imputer"], "statistics_"))
                self.assertEqual("scaler" in pipeline.named_steps, name in {"SVM", "Logistic Regression"})

    def test_cv_fits_imputer_and_scaler_on_each_training_fold(self):
        # Outliers and NaNs make globally fitted statistics distinguishable from
        # each fold's statistics. These are synthetic validation fixtures only.
        X = pd.DataFrame({
            "a": [1., 2., np.nan, 4., 8., 16., 32., 64., 128., 256., 512., 4096.],
            "b": [4., np.nan, 6., 2., 7., 9., 3., 11., 13., 15., 17., 8192.],
        })
        y = np.array([0, 1] * 6)
        pipeline = build_search_spaces()["Logistic Regression"][0]
        folds = list(StratifiedKFold(3, shuffle=True, random_state=42).split(X, y))
        result = cross_validate(pipeline, X, y, cv=folds, return_estimator=True, error_score="raise")
        for estimator, (train, validation) in zip(result["estimator"], folds):
            imputer = estimator.named_steps["imputer"]
            scaler = estimator.named_steps["scaler"]
            expected_median = X.iloc[train].median().to_numpy()
            np.testing.assert_allclose(imputer.statistics_, expected_median)
            train_imputed = np.where(np.isnan(X.iloc[train]), expected_median, X.iloc[train])
            np.testing.assert_allclose(scaler.mean_, train_imputed.mean(axis=0))
            self.assertEqual(int(scaler.n_samples_seen_), len(train))
            before_median, before_mean = imputer.statistics_.copy(), scaler.mean_.copy()
            # Predict even when a future input is entirely missing; never refit.
            future = X.iloc[validation].copy()
            future.iloc[:, :] = np.nan
            self.assertTrue(np.isfinite(estimator.decision_function(future)).all())
            np.testing.assert_array_equal(imputer.statistics_, before_median)
            np.testing.assert_array_equal(scaler.mean_, before_mean)
        self.assertFalse(hasattr(pipeline.named_steps["imputer"], "statistics_"))

    def test_malignant_evaluation_and_score_orientation(self):
        # Exercise evaluation using synthetic data, leaving the real test set alone.
        X, y = make_classification(
            n_samples=120, n_features=6, n_informative=4, class_sep=1.5,
            weights=[0.6, 0.4], random_state=11,
        )
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, stratify=y, random_state=11,
        )
        positives, negatives = int((y_test == 1).sum()), int((y_test == 0).sum())
        for name in ("SVM", "Random Forest"):
            with self.subTest(model=name):
                estimator = build_search_spaces()[name][0]
                estimator.fit(X_train, y_train)
                metrics, predictions, scores = evaluate(estimator, X_test, y_test)
                expected_recall = ((predictions == 1) & (y_test == 1)).sum() / positives
                self.assertAlmostEqual(metrics["recall_sensitivity"], expected_recall)
                self.assertEqual(metrics["true_positive"] + metrics["false_negative"], positives)
                self.assertEqual(metrics["true_negative"] + metrics["false_positive"], negatives)
                self.assertEqual(sum(map(sum, metrics["confusion_matrix"])), len(y_test))
                if name == "SVM":
                    self.assertEqual(metrics["score_type"], "decision_function")
                    np.testing.assert_array_equal(predictions, (scores > 0).astype(int))
                else:
                    self.assertEqual(metrics["score_type"], "malignant_probability")
                    self.assertTrue(((scores >= 0) & (scores <= 1)).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
