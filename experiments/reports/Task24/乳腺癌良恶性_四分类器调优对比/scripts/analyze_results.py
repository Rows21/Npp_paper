"""Aggregate NPP canvas outputs: node metrics + confusion matrices + CV tuning JSON + bootstrap CI.

Reads only node-produced artifacts in results/ (no re-training, no re-scoring).
Writes results/summary.json for the report generator.
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[v] = '1'

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
MODELS = [('Random Forest', 'rf'), ('SVM', 'svm'), ('Logistic Regression', 'lr'), ('CatBoost', 'cb')]

summary = {'models': []}
for name, tag in MODELS:
    # ---- node evaluation table (long: metric, ModelName) ----
    ev = pd.read_csv(os.path.join(R, f'eval_{tag}.csv'))
    metrics = dict(zip(ev['metric'], ev[name]))

    # ---- node confusion matrix (long: estimator,true_class,pred_class,count) ----
    cm = pd.read_csv(os.path.join(R, f'cm_{tag}.csv'))
    cm['key'] = cm['true_class'].astype(str) + cm['pred_class'].astype(str)
    c = dict(zip(cm['key'], cm['count']))
    tn, fp, fn, tp = c.get('00', 0), c.get('01', 0), c.get('10', 0), c.get('11', 0)
    sens = tp / (tp + fn) if (tp + fn) else float('nan')
    spec = tn / (tn + fp) if (tn + fp) else float('nan')
    ppv = tp / (tp + fp) if (tp + fp) else float('nan')
    npv = tn / (tn + fn) if (tn + fn) else float('nan')
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float('nan')

    # ---- tuning JSON (5-fold CV grid search) ----
    with open(os.path.join(R, f'tuning_{tag}.json'), encoding='utf-8-sig') as f:
        tj = json.load(f)
    tun = tj['train']['tuning']

    # ---- bootstrap 95% CI of test AUC from MLPrediction export ----
    pr = pd.read_csv(os.path.join(R, f'pred_{tag}.csv'))
    y = pr['malignant'].to_numpy()
    p = pr['proba_1'].to_numpy()
    rng = np.random.default_rng(42)
    boots = []
    n = len(y)
    for _ in range(1000):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        if len(np.unique(yy)) < 2:
            continue
        boots.append(roc_auc_score(yy, p[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])

    summary['models'].append({
        'model': name,
        'tag': tag,
        'n': int(n),
        'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
        'cv_auc': float(tun['roc_auc']),
        'best_params': tun['best_params'],
        'search_space': tun['param'],
        'cv_folds': tun['sampling']['n'],
        'cv_scoring': tun['sampling']['scoring'],
        'search_method': tun['searching']['method'],
        'auc': float(metrics['roc_auc_macro']),
        'acc': float(metrics['accuracy']),
        'bacc': float(metrics['balanced_accuracy']),
        'f1_macro': float(metrics['f1_macro']),
        'prec_macro': float(metrics['precision_macro']),
        'rec_macro': float(metrics['recall_macro']),
        'logloss': float(metrics['log_loss']),
        'brier': float(metrics['brier']),
        'mcc': float(metrics['mcc']),
        'kappa': float(metrics['kappa']),
        'sens': float(sens), 'spec': float(spec), 'ppv': float(ppv), 'npv': float(npv), 'f1': float(f1),
        'auc_ci': [float(lo), float(hi)],
    })

rank = pd.read_csv(os.path.join(R, 'model_ranking.csv'))
best = pd.read_csv(os.path.join(R, 'best_model.csv'))
summary['ranking'] = rank.to_dict(orient='records')
summary['canvas_best_by_test_auc'] = best.iloc[0].to_dict()
summary['test_set'] = {'n_total': int(sum(m['n'] for m in summary['models']) // len(MODELS))}
summary['models'].sort(key=lambda m: m['cv_auc'], reverse=True)
for i, m in enumerate(summary['models'], 1):
    m['cv_rank'] = i
summary['models_test_sorted'] = sorted(summary['models'], key=lambda m: m['auc'], reverse=True)

with open(os.path.join(R, 'summary.json'), 'w', encoding='utf-8') as f:
    json.dump(summary, f, ensure_ascii=False, indent=2, default=str)

print('cols in pred:', list(pd.read_csv(os.path.join(R, 'pred_rf.csv'), nrows=1).columns)[-6:])
hdr = f"{'model':22s} {'CV AUC':>8s} {'Test AUC':>9s} {'95% CI':>18s} {'ACC':>7s} {'SENS':>7s} {'SPEC':>7s} {'PPV':>7s} {'NPV':>7s} {'F1':>7s} {'TN/FP/FN/TP':>16s}"
print(hdr)
for m in summary['models']:
    print(f"{m['model']:22s} {m['cv_auc']:8.4f} {m['auc']:9.6f} [{m['auc_ci'][0]:.4f},{m['auc_ci'][1]:.4f}] "
          f"{m['acc']:7.4f} {m['sens']:7.4f} {m['spec']:7.4f} {m['ppv']:7.4f} {m['npv']:7.4f} {m['f1']:7.4f} "
          f"{str(m['tn'])+'/'+str(m['fp'])+'/'+str(m['fn'])+'/'+str(m['tp']):>16s}")
print('best_params:')
for m in summary['models']:
    print(' ', m['model'], m['best_params'])
