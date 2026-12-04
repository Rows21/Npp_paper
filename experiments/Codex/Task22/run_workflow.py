"""Run with Python 3.12: python run_workflow.py --output results."""
import argparse
import base64
import html
import importlib.metadata
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import parallel_config
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay,
                             RocCurveDisplay, classification_report, confusion_matrix)
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from ml_workflow.data import load_data, split_data
from ml_workflow.evaluation import bootstrap_auc, metric_values, positive_scores
from ml_workflow.models import make_search, model_specs


def dump_json(path, value):
    def convert(obj):
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f'Cannot serialize {type(obj)}')
    path.write_text(json.dumps(value, indent=2, default=convert, allow_nan=False), encoding='utf-8')


def save_figures(output, comparison, folds, y_test, predictions, scores):
    fig, ax = plt.subplots(figsize=(9, 5))
    order = comparison['model'].tolist()
    means = comparison['roc_auc_mean'].to_numpy()
    stds = comparison['roc_auc_std'].to_numpy()
    positions = np.arange(len(order))
    ax.errorbar(positions, means, yerr=stds, fmt='o', capsize=6, color='#146c94')
    for i, name in enumerate(order):
        ax.scatter(np.full(5, i) + np.linspace(-0.08, 0.08, 5),
                   folds.loc[folds.model == name, 'roc_auc'], alpha=0.55, color='#444444')
    ax.set(xticks=positions, xticklabels=order, ylabel='Outer-fold ROC-AUC',
           title='Nested cross-validation: mean ± sample SD; points = individual folds',
           ylim=(max(0, float(folds.roc_auc.min()) - 0.02), 1.005))
    ax.grid(axis='y', alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / 'cv_comparison.png', dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    RocCurveDisplay.from_predictions(y_test, scores, ax=axes[0], name='Selected classifier')
    axes[0].plot([0, 1], [0, 1], '--', color='gray', alpha=0.7)
    PrecisionRecallDisplay.from_predictions(y_test, scores, ax=axes[1], name='Malignant')
    axes[1].axhline(np.mean(y_test), linestyle='--', color='gray', label='Prevalence')
    axes[1].legend(loc='lower left')
    ConfusionMatrixDisplay.from_predictions(y_test, predictions, labels=[0, 1],
        display_labels=['Benign (0)', 'Malignant (1)'], ax=axes[2], colorbar=False, cmap='Blues')
    axes[0].set_title('Independent test ROC')
    axes[1].set_title('Independent test precision–recall')
    axes[2].set_title('Independent test confusion matrix')
    fig.tight_layout()
    fig.savefig(output / 'test_evaluation.png', dpi=170)
    plt.close(fig)


def write_report(output, summary, comparison):
    def image_tag(name):
        encoded = base64.b64encode((output / name).read_bytes()).decode('ascii')
        return f'<img alt="{name}" src="data:image/png;base64,{encoded}">'
    metrics = pd.DataFrame([summary['test_metrics']]).T.rename(columns={0: 'Value'})
    cv_columns = ['model', 'roc_auc_mean', 'roc_auc_std', 'average_precision_mean',
                  'accuracy_mean', 'precision_mean', 'recall_mean', 'f1_mean']
    content = f'''<!doctype html><html lang="en"><meta charset="utf-8">
<title>Breast cancer classifier optimization</title>
<style>body{{font:16px/1.6 system-ui;max-width:1100px;margin:40px auto;padding:0 20px;color:#193044}}
table{{border-collapse:collapse;max-width:100%;font-size:14px}}td,th{{padding:8px;border:1px solid #ccc;text-align:right}}
img{{width:100%;height:auto}}pre{{white-space:pre-wrap;background:#f2f5f7;padding:18px}}h1,h2{{line-height:1.3}}</style>
<h1>Breast Cancer Wisconsin: classifier optimization</h1>
<p><b>Selected classifier: {html.escape(summary['selected_model'])}.</b>
Target: 1 = malignant, 0 = benign. Dataset: 569 observations, 30 numeric features;
212 malignant and 357 benign. The original sklearn target was reversed.</p>
<h2>Method</h2><p>A reproducible stratified 80/20 split (seed {summary['config']['seed']})
reserved {summary['dataset']['test_samples']} independent test observations before fitting.
All four algorithms used identical five outer stratified folds of the remaining
{summary['dataset']['train_samples']} observations. Each outer training fold used
three inner stratified folds and {summary['config']['n_iter']} randomized hyperparameter candidates.
ROC-AUC was the prespecified tuning and selection metric. Exact ties use lower outer-fold
SD, then alphabetical model name. The winner was tuned again on all training data and refitted
before the independent test set was evaluated. No model choice or threshold was changed using test results.</p>
<p>Median imputation is fitted inside each pipeline. SVM and LR also use fold-local
standard scaling; trees do not need scaling. No resampling, feature selection, or global
preprocessing is performed. The dataset contains no missing values; imputation supports future inputs.
Class-weight options are included in the search. CatBoost uses numeric inputs, CPU training,
and no early stopping or external evaluation set.</p>
<h2>Model comparison</h2>{comparison[cv_columns].to_html(index=False, float_format=lambda v: f'{v:.5f}')}
<p>These are means across outer validation folds. SD is descriptive variability across five
overlapping training splits, not a confidence interval. Scores for the selected winner can
still reflect selection among four algorithms; the independent test result is the final check.
Small score differences do not establish statistical superiority.</p>{image_tag('cv_comparison.png')}
<h2>Final independent test</h2>{metrics.to_html(float_format=lambda v: f'{v:.5f}')}
<p>ROC-AUC 95% stratified bootstrap percentile interval (2,000 resamples):
{summary['test_auc_ci95'][0]:.5f}–{summary['test_auc_ci95'][1]:.5f}.
This interval conditions on the fitted model and test sample; it excludes training and selection uncertainty.</p>
<p>Threshold-dependent metrics use the estimator's default <code>predict</code> rule.
Score type: <code>{summary['score_type']}</code>. Decision scores are not probabilities.
Recall, precision, F1, average precision and ROC-AUC treat malignant as positive.</p>
{image_tag('test_evaluation.png')}
<pre>{html.escape(summary['classification_report_text'])}</pre>
<h2>Final hyperparameters</h2><pre>{html.escape(json.dumps(summary['best_params'], indent=2))}</pre>
<h2>Reproducibility and outputs</h2><p>The saved <code>best_model.joblib</code> includes preprocessing
and the classifier. It expects the original 30 feature columns in their original order.
It was trained on the training partition only. CSV files retain search results, outer-fold
predictions, test predictions, partition membership, and comparison metrics. Full configuration,
feature names, dataset fingerprint, execution time and package versions are in <code>summary.json</code>.
This is a benchmark on a small historical dataset; it does not establish clinical suitability.</p>
<pre>{html.escape(json.dumps(summary['versions'], indent=2))}</pre>
<h2>Method references</h2><ul>
<li><a href="https://scikit-learn.org/1.5/modules/generated/sklearn.datasets.load_breast_cancer.html">Dataset documentation</a></li>
<li><a href="https://scikit-learn.org/1.5/common_pitfalls.html">Pipeline preprocessing and leakage prevention</a></li>
<li><a href="https://scikit-learn.org/1.5/auto_examples/model_selection/plot_nested_cross_validation_iris.html">Nested cross-validation</a></li>
<li><a href="https://catboost.ai/docs/en/concepts/parameter-tuning">CatBoost parameter tuning</a></li></ul></html>'''
    (output / 'report.html').write_text(content, encoding='utf-8')


def run(args):
    import hashlib
    start = time.perf_counter()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y, seed=args.seed)
    partitions = pd.DataFrame({'sample_id': X.index, 'target': y,
                               'partition': np.where(X.index.isin(X_train.index), 'train', 'test')})
    partitions.to_csv(output / 'data_split.csv', index=False)
    specs = model_specs(args.seed)
    outer_splits = list(StratifiedKFold(n_splits=5, shuffle=True,
                                      random_state=args.seed).split(X_train, y_train))
    fold_rows, oof_rows = [], []
    # Each child process and estimator is limited to one native thread to avoid oversubscription.
    with parallel_config(backend='loky', inner_max_num_threads=1), threadpool_limits(limits=1):
        for name, spec in specs.items():
            slug = name.lower().replace(' ', '_')
            for fold, (train_idx, valid_idx) in enumerate(outer_splits, start=1):
                fold_start = time.perf_counter()
                search = make_search(spec, args.seed, args.n_iter, jobs=args.jobs)
                search.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
                validation_X, validation_y = X_train.iloc[valid_idx], y_train.iloc[valid_idx]
                pred = np.asarray(search.predict(validation_X)).ravel()
                scores, score_type = positive_scores(search.best_estimator_, validation_X)
                metrics = metric_values(validation_y, pred, scores)
                fold_rows.append({'model': name, 'fold': fold, **metrics,
                                  'best_inner_auc': search.best_score_,
                                  'elapsed_seconds': time.perf_counter() - fold_start,
                                  'best_params': json.dumps(search.best_params_, default=lambda v: v.item())})
                oof_rows.extend({'model': name, 'fold': fold, 'sample_id': int(index),
                                 'target': int(target), 'prediction': int(p),
                                 'malignant_score': float(s), 'score_type': score_type}
                                for index, target, p, s in zip(validation_X.index, validation_y, pred, scores))
                pd.DataFrame(search.cv_results_).to_csv(output / f'search_{slug}_fold{fold}.csv', index=False)
                pd.DataFrame(fold_rows).to_csv(output / 'outer_fold_metrics.csv', index=False)
                print(f'{name:20s} outer {fold}/5 | AUC={metrics["roc_auc"]:.5f} '
                      f'recall={metrics["recall"]:.4f} | {time.perf_counter()-fold_start:.1f}s', flush=True)

        folds = pd.DataFrame(fold_rows)
        metric_names = list(metric_values([0, 1], [0, 1], [0, 1]))
        comparison = folds.groupby('model')[metric_names].agg(['mean', 'std'])
        comparison.columns = ['_'.join(c) for c in comparison.columns]
        comparison = comparison.reset_index().sort_values(
            ['roc_auc_mean', 'roc_auc_std', 'model'], ascending=[False, True, True]).reset_index(drop=True)
        comparison.to_csv(output / 'model_comparison.csv', index=False)
        pd.DataFrame(oof_rows).to_csv(output / 'outer_fold_predictions.csv', index=False)
        winner = comparison.iloc[0]['model']
        print(f'Selected by nested CV: {winner}. Tuning and refitting on all training data.', flush=True)
        final_search = make_search(specs[winner], args.seed, args.n_iter, jobs=args.jobs)
        final_search.fit(X_train, y_train)
        pd.DataFrame(final_search.cv_results_).to_csv(output / 'final_search.csv', index=False)
        model = final_search.best_estimator_
        # Test data first reaches a fitted estimator here, after selection and final refit.
        predictions = np.asarray(model.predict(X_test)).ravel()
        scores, score_type = positive_scores(model, X_test)

    metrics = metric_values(y_test, predictions, scores)
    joblib.dump(model, output / 'best_model.joblib', compress=3)
    reloaded = joblib.load(output / 'best_model.joblib')
    np.testing.assert_array_equal(reloaded.predict(X_test).ravel(), predictions)
    np.testing.assert_allclose(positive_scores(reloaded, X_test)[0], scores)
    test_predictions = pd.DataFrame({'sample_id': X_test.index, 'target': y_test.to_numpy(),
                                     'prediction': predictions, 'malignant_score': scores})
    test_predictions.to_csv(output / 'test_predictions.csv', index=False)
    if hasattr(model, 'predict_proba'):
        pd.DataFrame({'sample_id': X_test.index,
                      'malignant_probability': model.predict_proba(X_test)[:, 1]}).to_csv(
                          output / 'test_probabilities.csv', index=False)
    summary = {
        'selected_model': winner, 'target_mapping': {'0': 'benign', '1': 'malignant'},
        'config': {'seed': args.seed, 'test_size': 0.2, 'outer_folds': 5, 'inner_folds': 3,
                   'n_iter': args.n_iter, 'jobs': args.jobs, 'selection_metric': 'roc_auc',
                   'tie_breakers': ['lower outer-fold ROC-AUC SD', 'alphabetical name'],
                   'threshold_policy': 'estimator default predict rule, fixed before evaluation',
                   'bootstrap_repeats': 2000},
        'dataset': {'samples': len(X), 'features': X.shape[1], 'missing_values': int(X.isna().sum().sum()),
                    'train_samples': len(X_train), 'test_samples': len(X_test),
                    'train_class_counts': y_train.value_counts().to_dict(),
                    'test_class_counts': y_test.value_counts().to_dict(),
                    'sha256': hashlib.sha256(X.to_numpy().tobytes() + y.to_numpy().tobytes()).hexdigest()},
        'feature_names': X.columns.tolist(),
        'best_params': final_search.best_params_, 'final_inner_best_auc': final_search.best_score_,
        'test_metrics': metrics, 'score_type': score_type,
        'test_auc_ci95': bootstrap_auc(y_test, scores, seed=args.seed),
        'confusion_matrix': confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
        'confusion_matrix_order': ['benign (0)', 'malignant (1)'],
        'classification_report': classification_report(y_test, predictions, labels=[0, 1],
            target_names=['benign', 'malignant'], output_dict=True, zero_division=0),
        'classification_report_text': classification_report(y_test, predictions, labels=[0, 1],
            target_names=['benign', 'malignant'], digits=4, zero_division=0),
        'versions': {'python': platform.python_version(), **{name: importlib.metadata.version(name)
            for name in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'catboost', 'matplotlib', 'joblib', 'threadpoolctl']}},
        'python_executable': sys.executable, 'command': sys.argv,
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'model_serialization_verified': True,
    }
    save_figures(output, comparison, folds, y_test, predictions, scores)
    summary['elapsed_seconds'] = time.perf_counter() - start
    dump_json(output / 'summary.json', summary)
    # Normalize NumPy scalar hyperparameters before rendering the HTML report.
    write_report(output, json.loads((output / 'summary.json').read_text(encoding='utf-8')), comparison)
    print(comparison[['model', 'roc_auc_mean', 'roc_auc_std', 'recall_mean']].to_string(index=False), flush=True)
    print(json.dumps({'selected_model': winner, 'test_metrics': metrics,
                      'confusion_matrix': summary['confusion_matrix'],
                      'elapsed_seconds': summary['elapsed_seconds']}, indent=2), flush=True)
    print(f'Artifacts: {output}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default='results')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--n-iter', type=int, default=16)
    parser.add_argument('--jobs', type=int, default=4)
    arguments = parser.parse_args()
    if arguments.n_iter < 1 or arguments.jobs < 1:
        parser.error('--n-iter and --jobs must be positive')
    run(arguments)
