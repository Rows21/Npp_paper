#!/usr/bin/env python3
"""Npp Benchmark 2: Four-classifier optimization reference implementation.

Usage: python classification_benchmark.py [--output-dir results_ml]
Dependencies: scikit-learn, catboost, pandas, numpy, matplotlib, joblib
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import catboost
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 42


class CatBoostSklearnAdapter(ClassifierMixin, BaseEstimator):
    """Adapter for CatBoost releases lacking sklearn 1.8 estimator tags."""
    def __init__(self, depth=4, learning_rate=0.03, iterations=200, random_seed=42):
        self.depth = depth
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.random_seed = random_seed

    def fit(self, X, y):
        self.model_ = CatBoostClassifier(
            depth=self.depth, learning_rate=self.learning_rate,
            iterations=self.iterations, random_seed=self.random_seed,
            loss_function='Logloss', verbose=False,
            allow_writing_files=False, thread_count=1)
        self.model_.fit(X, y)
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X):
        return np.asarray(self.model_.predict(X)).reshape(-1).astype(int)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


def build_candidates():
    # One fixed search space for every framework under comparison.
    return {
        'RandomForest': (
            Pipeline([('imputer', SimpleImputer(strategy='median')),
                      ('model', RandomForestClassifier(n_estimators=100,
                                                       random_state=SEED, n_jobs=1))]),
            {'model__max_depth': [None, 5], 'model__min_samples_leaf': [1, 3]}),
        'SVM': (
            Pipeline([('imputer', SimpleImputer(strategy='median')),
                      ('scale', StandardScaler()),
                      ('model', SVC(kernel='rbf', probability=True, random_state=SEED))]),
            {'model__C': [0.1, 1.0, 10.0], 'model__gamma': ['scale', 'auto']}),
        'LogisticRegression': (
            Pipeline([('imputer', SimpleImputer(strategy='median')),
                      ('scale', StandardScaler()),
                      ('model', LogisticRegression(solver='liblinear', max_iter=5000,
                                                   random_state=SEED))]),
            {'model__C': [0.1, 1.0, 10.0], 'model__class_weight': [None, 'balanced']}),
        'CatBoost': (
            Pipeline([('imputer', SimpleImputer(strategy='median')),
                      ('model', CatBoostSklearnAdapter(random_seed=SEED))]),
            {'model__depth': [4, 6], 'model__learning_rate': [0.03, 0.1],
             'model__iterations': [200]}),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', default='results_ml')
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    ds = load_breast_cancer(as_frame=True)
    X = ds.data.copy()
    # Positive class = malignant (1); benign = 0, explicit target definition
    y = (ds.target == 0).astype(int)
    dataset = X.assign(malignant=y)
    dataset.to_csv(out / 'input_dataset.csv', index=False)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    metrics = []
    searches = {}
    fig, ax = plt.subplots(figsize=(7, 6))

    for name, (pipeline, param_grid) in build_candidates().items():
        start = time.perf_counter()
        search = GridSearchCV(
            pipeline, param_grid=param_grid, scoring='roc_auc', cv=cv,
            refit=True, n_jobs=1, error_score='raise', return_train_score=False)
        search.fit(X_train, y_train)
        elapsed = time.perf_counter() - start
        searches[name] = search
        pd.DataFrame(search.cv_results_).to_csv(out / f'cv_results_{name}.csv', index=False)

        # Test scores shown for reporting only. Do NOT use them for model selection.
        y_pred = search.best_estimator_.predict(X_test)
        y_prob = search.best_estimator_.predict_proba(X_test)[:, 1]
        metrics.append({
            'classifier': name,
            'cv_mean_auc': search.best_score_,
            'test_auc': roc_auc_score(y_test, y_prob),
            'test_accuracy': accuracy_score(y_test, y_pred),
            'test_f1': f1_score(y_test, y_pred),
            'test_precision': precision_score(y_test, y_pred, zero_division=0),
            'test_recall': recall_score(y_test, y_pred, zero_division=0),
            'tuning_seconds': elapsed,
            'best_params': json.dumps(search.best_params_, sort_keys=True),
        })
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        pd.DataFrame(cm, index=['actual_benign', 'actual_malignant'],
                     columns=['predicted_benign', 'predicted_malignant']).to_csv(
                         out / f'confusion_matrix_{name}.csv')
        RocCurveDisplay.from_predictions(y_test, y_prob, name=name, ax=ax)
        print(f'{name:20s} CV AUC={search.best_score_:.4f}  '
              f'test AUC={roc_auc_score(y_test, y_prob):.4f}  time={elapsed:.1f}s', flush=True)

    ax.plot([0, 1], [0, 1], '--', linewidth=1, color='gray')
    ax.set_title('Held-out test ROC curves (not used for model selection)')
    fig.tight_layout()
    fig.savefig(out / 'roc_curves.png', dpi=160)
    plt.close(fig)

    metric_df = pd.DataFrame(metrics).sort_values('cv_mean_auc', ascending=False)
    metric_df.to_csv(out / 'model_comparison.csv', index=False)
    best_name = metric_df.iloc[0]['classifier']
    best_search = searches[best_name]
    joblib.dump(best_search.best_estimator_, out / 'best_model.joblib')

    predictions = pd.DataFrame({
        'actual_malignant': y_test.to_numpy(),
        'predicted_malignant': best_search.best_estimator_.predict(X_test),
        'p_malignant': best_search.best_estimator_.predict_proba(X_test)[:, 1],
    }, index=X_test.index)
    predictions.index.name = 'original_row_index'
    predictions.to_csv(out / 'best_model_test_predictions.csv')

    report = {
        'dataset': 'sklearn Wisconsin Diagnostic Breast Cancer',
        'positive_class': 'malignant',
        'n_samples': int(len(X)), 'n_features': int(X.shape[1]),
        'train_size': int(len(X_train)), 'test_size': int(len(X_test)),
        'random_seed': SEED, 'test_fraction': 0.2,
        'cross_validation': 'StratifiedKFold(5, shuffle=True, random_state=42)',
        'tuning_metric': 'ROC-AUC',
        'selection_rule': 'highest mean 5-fold CV ROC-AUC on training set only',
        'selected_classifier': best_name,
        'selected_cv_auc': float(best_search.best_score_),
        'selected_params': best_search.best_params_,
        'library_versions': {
            'scikit-learn': sklearn.__version__,
            'catboost': catboost.__version__,
            'numpy': np.__version__,
            'pandas': pd.__version__,
        },
    }
    (out / 'run_report.json').write_text(json.dumps(report, indent=2, default=str), encoding='utf-8')
    print(f'Selected by TRAIN CV: {best_name}. Results saved in: {out.resolve()}')


if __name__ == '__main__':
    main()
