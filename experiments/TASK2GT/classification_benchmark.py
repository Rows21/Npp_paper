#!/usr/bin/env python3
"""Npp Benchmark 2: Four-classifier optimization reference implementation.

Default data: the exact Wisconsin Original CSV exported by NPPManual.
Usage: python classification_benchmark.py [--output-dir results_wisconsin_original]
The original WDBC implementation is preserved in archive_wdbc/.
Dependencies: scikit-learn, catboost, pandas, numpy, matplotlib, joblib
"""
import argparse
import json
import time
import hashlib
import platform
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


def build_candidates(protocol='fold-safe'):
    candidates = {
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
    if protocol == 'npp-compatible':
        # The stored NPP models use the nine ORIGINAL columns, not __trans.
        # Match its stored search settings; keep RF seeded for this new run.
        for name, (pipeline, grid) in candidates.items():
            pipeline.steps = [(k, v) for k, v in pipeline.steps if k != 'scale']
        candidates['LogisticRegression'][1].pop('model__class_weight')
        candidates['CatBoost'][1]['model__iterations'] = [500]
    return candidates


def load_dataset(dataset_name, input_csv):
    if dataset_name == 'wdbc':
        ds = load_breast_cancer(as_frame=True)
        return ds.data.copy(), (ds.target == 0).astype(int), None
    if input_csv is None:
        paths = sorted((Path(__file__).resolve().parents[1] / 'Task2_NPPManual').rglob('Table_0002.csv'))
        if not paths:
            raise FileNotFoundError('No NPPManual Wisconsin Original source CSV found')
        input_csv = paths[0]
    source = Path(input_csv).resolve()
    df = pd.read_csv(source)
    features = ['Cl.thickness', 'Cell.size', 'Cell.shape', 'Marg.adhesion',
                'Epith.c.size', 'Bare.nuclei', 'Bl.cromatin', 'Normal.nucleoli', 'Mitoses']
    if not set(features + ['Class', 'Id']).issubset(df.columns):
        raise ValueError('Expected the Wisconsin Original schema from NPPManual')
    labels = df['Class'].astype(str).str.strip().str.lower()
    if not labels.isin(['benign', 'malignant']).all():
        raise ValueError('Unexpected target labels')
    return df[features].apply(pd.to_numeric, errors='raise'), labels.eq('malignant').astype(int), source


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', default='results_wisconsin_original')
    parser.add_argument('--dataset', choices=['wisconsin-original', 'wdbc'], default='wisconsin-original')
    parser.add_argument('--input-csv', type=Path)
    parser.add_argument('--protocol', choices=['fold-safe', 'npp-compatible'], default='fold-safe')
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'run_report.json').exists():
        raise FileExistsError('Use a new output directory to preserve previous runs')
    overall_start = time.perf_counter()
    X, y, source = load_dataset(args.dataset, args.input_csv)
    n_missing = int(X.isna().sum().sum())
    # Compatibility sensitivity run follows NPP's pre-split median imputation.
    # The main fold-safe run fits all preprocessing within each CV training fold.
    if args.protocol == 'npp-compatible':
        X = X.fillna(X.median())
    dataset = X.assign(malignant=y)
    dataset.to_csv(out / 'input_dataset.csv', index=False)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    split = pd.DataFrame({'original_row_index': np.arange(len(X)), 'malignant': y})
    split['partition'] = 'train'
    split.loc[X_test.index, 'partition'] = 'test'
    split.to_csv(out / 'split_assignments.csv', index=False)
    metrics = []
    searches = {}
    fig, ax = plt.subplots(figsize=(7, 6))

    all_predictions = []
    for name, (pipeline, param_grid) in build_candidates(args.protocol).items():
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
            'test_f1_weighted': f1_score(y_test, y_pred, average='weighted', zero_division=0),
            'test_precision_weighted': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'test_recall_weighted': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'tuning_seconds': elapsed,
            'best_params': json.dumps(search.best_params_, sort_keys=True),
        })
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        metrics[-1].update(dict(zip(['tn', 'fp', 'fn', 'tp'], map(int, cm.ravel()))))
        all_predictions.append(pd.DataFrame({'classifier': name, 'original_row_index': X_test.index,
            'actual_malignant': y_test.to_numpy(), 'predicted_malignant': y_pred, 'p_malignant': y_prob}))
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
    pd.concat(all_predictions, ignore_index=True).to_csv(out / 'all_model_test_predictions.csv', index=False)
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
        'dataset': 'Wisconsin Original Breast Cancer (NPPManual source)' if source else 'sklearn Wisconsin Diagnostic Breast Cancer',
        'protocol': args.protocol,
        'input_csv': str(source) if source else None,
        'input_sha256': hashlib.sha256(source.read_bytes()).hexdigest() if source else None,
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'missing_values_before_imputation': n_missing,
        'feature_names': list(X.columns),
        'excluded_columns': ['Id', 'Class'] if source else [],
        'preprocessing': 'median imputation inside CV; standardization inside CV for LR/SVM' if args.protocol == 'fold-safe' else 'global median imputation; original unscaled nine features; NPP-compatible search grids',
        'rf_random_state': SEED,
        'npp_rf_random_state_in_saved_model': None,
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
        'total_seconds': time.perf_counter() - overall_start,
        'python_version': platform.python_version(),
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
