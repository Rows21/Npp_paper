"""Small integration checks for the workflow's labeling and isolation contracts."""
import unittest
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from classification_workflow import (
    build_models, evaluate, get_outputs, load_data, positive_probability,
    search_model, split_data,
)


class WorkflowTests(unittest.TestCase):
    def test_target_mapping_and_holdout(self):
        features, target = load_data()
        self.assertEqual(features.shape, (569, 30))
        self.assertEqual(target.value_counts().to_dict(), {0: 357, 1: 212})
        train_ids, test_ids = split_data(features, target)
        self.assertEqual((len(train_ids), len(test_ids)), (455, 114))
        self.assertFalse(set(train_ids) & set(test_ids))
        self.assertEqual(int(target.loc[test_ids].sum()), 42)
        repeated = split_data(features, target)
        np.testing.assert_array_equal(train_ids, repeated[0])

    def test_preprocessing_ignores_validation_and_imputes(self):
        # The held-out outlier must not affect the fitted median or scaler mean.
        train = pd.DataFrame({"x": [0.0, 2.0, np.nan, 4.0], "z": [1.0, 2.0, 3.0, 4.0]})
        validation = pd.DataFrame({"x": [10000.0, np.nan], "z": [10000.0, 2.0]})
        pipeline = clone(build_models()["LR"][0]).fit(train, [0, 0, 1, 1])
        np.testing.assert_allclose(pipeline.named_steps["imputer"].statistics_, [2.0, 2.5])
        np.testing.assert_allclose(pipeline.named_steps["scaler"].mean_, [2.0, 2.5])
        self.assertTrue(np.isfinite(positive_probability(pipeline, validation)).all())

    def test_malignant_metric_orientation(self):
        result = evaluate([0, 0, 1, 1], [0, 1, 0, 1], [0.1, 0.8, 0.3, 0.9])
        self.assertEqual(result["recall"], 0.5)
        self.assertEqual(result["specificity"], 0.5)
        self.assertEqual(result["false_negatives"], 1)
        self.assertEqual(result["true_positives"], 1)
        self.assertEqual(result["roc_auc"], 0.75)

    def test_all_estimators_fit_and_score_with_search(self):
        features, target = load_data()
        development_ids, _ = split_data(features, target)
        # Exercise all algorithms using development rows only; keep the
        # experiment's independent holdout out of these integration checks.
        train_ids, test_ids = train_test_split(
            development_ids, test_size=0.2, stratify=target.loc[development_ids], random_state=123
        )
        folds = list(StratifiedKFold(2, shuffle=True, random_state=42).split(features.loc[train_ids], target.loc[train_ids]))
        quick_parameters = {
            "RF": {"model__n_estimators": [10], "model__max_depth": [3]},
            "SVM": {"model__C": [1.0], "model__gamma": [0.01]},
            "LR": {"model__C": [1.0]},
            "CatBoost": {"model__iterations": [10], "model__depth": [3],
                         "model__auto_class_weights": ["None", "Balanced"]},
        }
        for name, (estimator, _) in build_models().items():
            with self.subTest(model=name):
                iterations = 2 if name == "CatBoost" else 1
                search = search_model(estimator, quick_parameters[name], features.loc[train_ids], target.loc[train_ids], folds, iterations, 1, 42)
                predictions, probabilities, scores = get_outputs(search.best_estimator_, features.loc[test_ids])
                self.assertEqual(len(predictions), len(test_ids))
                self.assertTrue(((probabilities >= 0) & (probabilities <= 1)).all())
                self.assertGreater(roc_auc_score(target.loc[test_ids], scores), 0.90)


if __name__ == "__main__":
    unittest.main()
