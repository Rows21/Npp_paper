"""Run: python -m unittest discover -s tests -v."""
import json
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import ParameterSampler

from ml_workflow.data import load_data, split_data
from ml_workflow.evaluation import metric_values, positive_scores
from ml_workflow.models import model_specs


class WorkflowTests(unittest.TestCase):
    def test_target_mapping(self):
        X, y = load_data()
        original = load_breast_cancer()
        np.testing.assert_array_equal(y, 1 - original.target)
        self.assertEqual(X.shape, (569, 30))
        self.assertEqual(int(y.sum()), 212)

    def test_reproducible_stratified_disjoint_split(self):
        X, y = load_data()
        train, test, y_train, y_test = split_data(X, y)
        self.assertFalse(set(train.index) & set(test.index))
        self.assertEqual(set(train.index) | set(test.index), set(X.index))
        self.assertEqual((len(train), len(test)), (455, 114))
        self.assertEqual(y_test.value_counts().to_dict(), {0: 72, 1: 42})
        self.assertLess(abs(y_train.mean() - y_test.mean()), 0.01)
        np.testing.assert_array_equal(split_data(X, y)[0].index, train.index)

    def test_preprocessing_is_fitted_on_training_data(self):
        X = pd.DataFrame({'a': [1., 2., np.nan, 6.], 'b': [0., 2., 4., 6.]})
        y = [0, 0, 1, 1]
        pipeline = clone(model_specs()['Logistic Regression'][0])
        self.assertFalse(hasattr(pipeline['imputer'], 'statistics_'))
        pipeline.fit(X, y)
        np.testing.assert_allclose(pipeline['imputer'].statistics_, [2., 3.])
        np.testing.assert_allclose(pipeline['scaler'].mean_, [2.75, 3.])
        pipeline.predict(pd.DataFrame({'a': [10000.], 'b': [-10000.]}))
        np.testing.assert_allclose(pipeline['scaler'].mean_, [2.75, 3.])

    def test_all_four_models_produce_malignant_scores(self):
        X, y = load_data()
        train, test, y_train, _ = split_data(X, y)
        specs = model_specs()
        self.assertEqual(set(specs), {'Random Forest', 'SVM', 'Logistic Regression', 'CatBoost'})
        for name, (pipeline, _) in specs.items():
            with self.subTest(model=name):
                model = clone(pipeline)
                if name == 'Random Forest':
                    model.set_params(model__n_estimators=5)
                if name == 'CatBoost':
                    model.set_params(model__iterations=5, model__depth=3)
                model.fit(train, y_train)
                scores, _ = positive_scores(model, test)
                self.assertEqual(scores.shape, (114,))
                self.assertTrue(np.isfinite(scores).all())
                if hasattr(model, 'decision_function'):
                    np.testing.assert_array_equal((scores > 0).astype(int), model.predict(test))
                else:
                    np.testing.assert_allclose(scores, model.predict_proba(test)[:, 1])

    def test_metric_orientation(self):
        values = metric_values([0, 0, 1, 1], [0, 1, 0, 1], [0.1, 0.8, 0.4, 0.9])
        self.assertEqual(values['recall'], 0.5)
        self.assertEqual(values['specificity'], 0.5)
        self.assertEqual(values['precision'], 0.5)
        self.assertEqual(values['roc_auc'], 0.75)

    def test_sampled_search_parameters_are_accepted(self):
        X, y = load_data()
        for name, (pipeline, space) in model_specs().items():
            for parameters in ParameterSampler(space, n_iter=16, random_state=42):
                with self.subTest(model=name, parameters=parameters):
                    model = clone(pipeline).set_params(**parameters)
                    # Validate all sampled parameter combinations with minimal training effort.
                    if name == 'Random Forest':
                        model.set_params(model__n_estimators=2)
                    if name == 'CatBoost':
                        model.set_params(model__iterations=2)
                    model.fit(X.iloc[:80], y.iloc[:80])
                    self.assertTrue(np.isfinite(positive_scores(model, X.iloc[80:85])[0]).all())


@unittest.skipUnless(Path('results/summary.json').exists(), 'Execute full workflow first')
class ExecutedArtifactsTests(unittest.TestCase):
    def test_comparison_and_out_of_fold_predictions(self):
        summary = json.loads(Path('results/summary.json').read_text(encoding='utf-8'))
        comparison = pd.read_csv('results/model_comparison.csv')
        ordered = comparison.sort_values(['roc_auc_mean', 'roc_auc_std', 'model'],
                                        ascending=[False, True, True])
        self.assertEqual(summary['selected_model'], ordered.iloc[0]['model'])
        self.assertEqual(len(comparison), 4)
        folds = pd.read_csv('results/outer_fold_metrics.csv')
        self.assertEqual(len(folds), 20)
        split = pd.read_csv('results/data_split.csv')
        train_ids = set(split.loc[split.partition == 'train', 'sample_id'])
        test_ids = set(split.loc[split.partition == 'test', 'sample_id'])
        oof = pd.read_csv('results/outer_fold_predictions.csv')
        for name, group in oof.groupby('model'):
            self.assertEqual(set(group.sample_id), train_ids)
            self.assertFalse(set(group.sample_id) & test_ids)
            self.assertFalse(group.sample_id.duplicated().any())
            expected_auc = folds.loc[folds.model == name, 'roc_auc'].mean()
            actual_auc = comparison.loc[comparison.model == name, 'roc_auc_mean'].iloc[0]
            self.assertAlmostEqual(actual_auc, expected_auc)
        # Verify actual three-fold search records for every outer fold and final fit.
        for path in Path('results').glob('*search*.csv'):
            search = pd.read_csv(path)
            self.assertEqual(len(search), summary['config']['n_iter'])
            self.assertTrue(np.isfinite(search['mean_test_score']).all())
            self.assertTrue({'split0_test_score', 'split1_test_score', 'split2_test_score'} <= set(search.columns))

    def test_saved_model_predictions_and_reported_metrics(self):
        summary = json.loads(Path('results/summary.json').read_text(encoding='utf-8'))
        table = pd.read_csv('results/test_predictions.csv')
        X, y = load_data()
        model = joblib.load('results/best_model.joblib')
        test_X = X.loc[table.sample_id]
        self.assertEqual(test_X.columns.tolist(), summary['feature_names'])
        np.testing.assert_array_equal(table.target, y.loc[table.sample_id])
        np.testing.assert_array_equal(model.predict(test_X).ravel(), table.prediction)
        scores, _ = positive_scores(model, test_X)
        np.testing.assert_allclose(scores, table.malignant_score)
        actual = metric_values(table.target, table.prediction, scores)
        for metric, value in actual.items():
            self.assertAlmostEqual(value, summary['test_metrics'][metric])
        self.assertEqual(np.sum(summary['confusion_matrix']), 114)
        self.assertTrue(Path('results/report.html').stat().st_size > 10000)


if __name__ == '__main__':
    unittest.main()
