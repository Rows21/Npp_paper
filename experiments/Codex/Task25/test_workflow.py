"""Checks for label semantics, split isolation, and preprocessing leakage."""

import json
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, cross_validate

from workflow import build_models, evaluate, load_data, split_data


class WorkflowTests(unittest.TestCase):
    def test_malignant_is_positive_and_split_is_stratified(self):
        X, y = load_data()
        original = load_breast_cancer()
        np.testing.assert_array_equal(y, 1 - original.target)
        self.assertEqual(y.value_counts().to_dict(), {0: 357, 1: 212})
        X_train, X_test, y_train, y_test = split_data(X, y)
        self.assertEqual((len(X_train), len(X_test)), (455, 114))
        self.assertFalse(set(X_train.index) & set(X_test.index))
        self.assertEqual(set(X_train.index) | set(X_test.index), set(X.index))
        for subset in (y_train, y_test):
            self.assertLess(abs(subset.mean() - y.mean()), 1 / len(subset))

    def test_cv_imputation_and_scaling_use_only_each_training_fold(self):
        X = pd.DataFrame({"a": [1., np.nan, 2., 3., 4., 5., 6., 7., 8., 9., 10., 1000.],
                          "b": [2., 4., np.nan, 8., 10., 12., 14., 16., 18., 20., 22., 24.]})
        y = np.array([0, 1] * 6)
        splits = list(StratifiedKFold(3, shuffle=True, random_state=42).split(X, y))
        for name in ("LR", "SVM"):
            pipeline = build_models()[name][0]
            result = cross_validate(pipeline, X, y, cv=splits, return_estimator=True, error_score="raise")
            self.assertFalse(hasattr(pipeline.named_steps["imputer"], "statistics_"))
            for estimator, (train, valid) in zip(result["estimator"], splits):
                imputer = estimator.named_steps["imputer"]
                scaler = estimator.named_steps["scaler"]
                np.testing.assert_allclose(imputer.statistics_, np.nanmedian(X.iloc[train], axis=0))
                np.testing.assert_allclose(scaler.mean_, imputer.transform(X.iloc[train]).mean(axis=0))
                self.assertEqual(scaler.n_samples_seen_, len(train))
                self.assertTrue(np.isfinite(estimator.decision_function(X.iloc[valid])).all())

    def test_all_four_pipelines_accept_missing_values(self):
        X, y = load_data()
        X_small = X.iloc[::8].copy()
        y_small = y.iloc[::8]
        X_small.iloc[0, 0] = np.nan
        X_predict = X.iloc[[1, 2]].copy()
        X_predict.iloc[0, 1] = np.nan
        for name, (pipeline, _) in build_models().items():
            with self.subTest(model=name):
                pipeline = clone(pipeline)
                if name == "RF":
                    pipeline.set_params(classifier__n_estimators=10)
                if name == "CatBoost":
                    pipeline.set_params(classifier__iterations=10)
                    # Explicitly exercise CatBoost's string-valued unweighted
                    # option: Python None fails after search set_params().
                    for weighting in build_models()[name][1]["classifier__auto_class_weights"]:
                        weighted_pipeline = clone(pipeline)
                        weighted_pipeline.set_params(classifier__auto_class_weights=weighting)
                        weighted_pipeline.fit(X_small, y_small)
                pipeline.fit(X_small, y_small)
                self.assertTrue(np.isin(pipeline.predict(X_predict), [0, 1]).all())
                self.assertEqual("scaler" in pipeline.named_steps, name in ("LR", "SVM"))

    def test_evaluation_uses_malignant_as_positive(self):
        class FixedModel:
            classes_ = np.array([0, 1])

            def predict(self, X):
                return np.array([0, 1, 0, 1])

            def predict_proba(self, X):
                return np.array([[.9, .1], [.3, .7], [.6, .4], [.2, .8]])

        metrics, _, _ = evaluate(FixedModel(), pd.DataFrame({"x": [1, 2, 3, 4]}),
                                 np.array([0, 0, 1, 1]))
        self.assertEqual(metrics["confusion_matrix"], [[1, 1], [1, 1]])
        self.assertEqual(metrics["recall"], .5)
        self.assertEqual(metrics["specificity"], .5)
        self.assertEqual(metrics["roc_auc"], .75)

    @unittest.skipUnless(Path("results/best_model.joblib").exists(), "Run workflow.py first")
    def test_saved_model_and_metrics_reproduce_predictions(self):
        output = Path("results")
        metadata = json.loads((output / "run_metadata.json").read_text())
        metrics = json.loads((output / "test_metrics.json").read_text())
        X, y = load_data()
        _, X_test, _, y_test = split_data(X, y, metadata["seed"])
        model = joblib.load(output / "best_model.joblib")
        actual, predictions, _ = evaluate(model, X_test, y_test)
        saved = pd.read_csv(output / "test_predictions.csv")
        np.testing.assert_array_equal(predictions["predicted_malignant"], saved["predicted_malignant"])
        for name in ("roc_auc", "accuracy", "precision", "recall", "specificity", "f1"):
            self.assertAlmostEqual(actual[name], metrics[name])
        np.testing.assert_allclose(model.named_steps["imputer"].statistics_,
                                   X.loc[json.loads((output / "split_indices.json").read_text())["train_indices"]].median())
        comparison = pd.read_csv(output / "cv_comparison.csv")
        self.assertEqual(set(comparison.model), {"RF", "SVM", "LR", "CatBoost"})
        self.assertEqual(metadata["selected_model"], comparison.iloc[0].model)


if __name__ == "__main__":
    unittest.main(verbosity=2)
