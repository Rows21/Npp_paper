# -*- coding: utf-8 -*-
"""汇总零脚本 ML 链产物 -> summary.json（全部数值来自 results/ 下的节点落盘文件）"""
import csv, json, os, random, statistics

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'wdbc.csv')
TAGS = ['rf', 'svm', 'lr', 'cb']
NAMES = {'rf': 'RandomForest', 'svm': 'SVM', 'lr': 'LogisticRegression', 'cb': 'CatBoost'}


def read_csv(name):
    with open(os.path.join(RES, name), encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def auc_mann_whitney(y, s):
    pos = [v for v, t in zip(s, y) if t == 1]
    neg = [v for v, t in zip(s, y) if t == 0]
    if not pos or not neg:
        return None
    # rank-based AUC
    comb = sorted(zip(s, y))
    ranks = {}
    i = 0
    r_sum = 0.0
    n = len(comb)
    while i < n:
        j = i
        while j + 1 < n and comb[j + 1][0] == comb[i][0]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            if comb[k][1] == 1:
                r_sum += avg_rank
        i = j + 1
    n_pos, n_neg = len(pos), len(neg)
    return (r_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def bootstrap_auc_ci(y, s, reps=2000, seed=42):
    rnd = random.Random(seed)
    n = len(y)
    vals = []
    for _ in range(reps):
        idx = [rnd.randrange(n) for _ in range(n)]
        yy = [y[i] for i in idx]
        ss = [s[i] for i in idx]
        if len(set(yy)) < 2:
            continue
        a = auc_mann_whitney(yy, ss)
        if a is not None:
            vals.append(a)
    vals.sort()
    lo = vals[int(0.025 * len(vals))]
    hi = vals[int(0.975 * len(vals)) - 1]
    return {'auc': auc_mann_whitney(y, s), 'ci_low': round(lo, 6), 'ci_high': round(hi, 6),
            'reps_used': len(vals), 'reps_requested': reps}


# ---------- dataset ----------
with open(DATA, encoding='utf-8-sig', newline='') as f:
    rows = list(csv.DictReader(f))
n_total = len(rows)
n_mal = sum(1 for r in rows if str(r['malignant']).strip() in ('1', '1.0'))
n_ben = n_total - n_mal

summary = {'dataset': {'name': 'Breast Cancer Wisconsin (Diagnostic) - sklearn.datasets.load_breast_cancer',
                       'n_total': n_total, 'n_malignant_1': n_mal, 'n_benign_0': n_ben,
                       'n_features': 30, 'target_definition': '1 = malignant (sklearn target 0 翻转), 0 = benign'},
           'preprocessing': {'method': 'Z-score 标准化 (Normalizer, Method=ZScore, 后缀 _z)',
                             'note': '标准化节点位于训练/测试划分之前，统计量含测试集信息，属轻度无标签泄漏；RF/CatBoost 尺度不变，仅影响 SVM/LR'},
           'split': {'train_ratio': 0.75, 'seed': 42, 'shuffle': True, 'stratify': 'MLTask 默认分层（按分类目标）'},
           'models': {}}

# ---------- per model ----------
test_y = None
for tag in TAGS:
    ev = {r['metric']: float(r[NAMES[tag]]) for r in read_csv('eval_%s.csv' % tag)}
    cm_rows = read_csv('cm_%s.csv' % tag)
    tn = fp = fn = tp = 0
    for r in cm_rows:
        t = int(float(r['true_class'])); p = int(float(r['pred_class'])); c = int(float(r['count']))
        if t == 0 and p == 0: tn = c
        elif t == 0 and p == 1: fp = c
        elif t == 1 and p == 0: fn = c
        elif t == 1 and p == 1: tp = c
    tun = json.load(open(os.path.join(RES, 'tuning_%s.json' % tag), encoding='utf-8-sig'))
    tt = tun['train']['tuning']
    preds = read_csv('pred_%s.csv' % tag)
    y = [int(float(r['malignant'])) for r in preds]
    s = [float(r['proba_1']) for r in preds]
    if test_y is None:
        test_y = y
    sens = tp / (tp + fn) if (tp + fn) else None
    spec = tn / (tn + fp) if (tn + fp) else None
    ppv = tp / (tp + fp) if (tp + fp) else None
    npv = tn / (tn + fn) if (tn + fn) else None
    f1p = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None
    ci = bootstrap_auc_ci(y, s)
    summary['models'][NAMES[tag]] = {
        'tag': tag,
        'cv_roc_auc_mean': tt['roc_auc'],
        'search_space': tt['param'],
        'best_params': tt['best_params'],
        'tuning': {'method': tt['searching']['method'], 'sampling': tt['sampling']},
        'n_train': tun['data']['num_training'],
        'n_test': len(preds),
        'test_metrics': {k: ev.get(k) for k in ['accuracy', 'balanced_accuracy', 'precision_macro', 'recall_macro',
                                                'f1_macro', 'roc_auc_macro', 'log_loss', 'brier', 'kappa', 'mcc']},
        'confusion': {'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp},
        'derived': {'sensitivity': sens, 'specificity': spec, 'ppv': ppv, 'npv': npv, 'f1_positive': f1p},
        'auc_bootstrap_ci': ci,
    }

# ---------- rankings ----------
cv_rank = sorted(summary['models'], key=lambda m: -summary['models'][m]['cv_roc_auc_mean'])
test_rank = sorted(summary['models'], key=lambda m: -summary['models'][m]['test_metrics']['roc_auc_macro'])
summary['ranking'] = {
    'by_cv_roc_auc': [{'rank': i + 1, 'model': m, 'cv_roc_auc': summary['models'][m]['cv_roc_auc_mean']} for i, m in enumerate(cv_rank)],
    'by_test_roc_auc': [{'rank': i + 1, 'model': m, 'test_roc_auc': summary['models'][m]['test_metrics']['roc_auc_macro']} for i, m in enumerate(test_rank)],
    'cv_vs_test_same_order': cv_rank == test_rank,
    'cv_winner': cv_rank[0],
    'test_winner': test_rank[0],
}
summary['selection'] = {
    'criterion': '训练集 5 折交叉验证 ROC AUC（CV）为主准则；独立测试集指标仅作最终评估',
    'cv_winner': cv_rank[0],
    'final_evaluated_model': test_rank[0],
    'note': '画布内 Sorter 按测试集 roc_auc_macro 降序排名（best_model.csv 取自该排序首行）'
}

# reproducibility check vs benchmark (424/143 WDBC baseline)
summary['baseline_check'] = {
    'reference_test_auc': {'CatBoost': 0.998113, 'LogisticRegression': 0.996226, 'RandomForest': 0.996226, 'SVM': 0.990776},
    'reference_cv_auc': {'SVM': 0.9959, 'LogisticRegression': 0.9952, 'CatBoost': 0.9949, 'RandomForest': 0.9909},
    'matches_reference': all(abs(summary['models'][m]['test_metrics']['roc_auc_macro'] - v) < 1e-9
                             for m, v in {'CatBoost': 0.998113, 'LogisticRegression': 0.996226,
                                          'RandomForest': 0.996226, 'SVM': 0.990776}.items()),
}

summary['ranking_df'] = read_csv('model_ranking.csv')
summary['best_model_row'] = read_csv('best_model.csv')[0]

out = os.path.join(RES, 'summary.json')
json.dump(summary, open(out, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)

print('WRITTEN', out)
print('test set n=%d  malignant=%d benign=%d' % (len(test_y), sum(test_y), len(test_y) - sum(test_y)))
print('%-20s %8s %8s %8s %8s %8s %6s %6s %6s %6s' % ('model', 'CV_AUC', 'testAUC', 'ACC', 'SENS', 'SPEC', 'TN', 'FP', 'FN', 'TP'))
for m in cv_rank:
    d = summary['models'][m]
    print('%-20s %8.4f %8.6f %8.4f %8.4f %8.4f %6d %6d %6d %6d' % (
        m, d['cv_roc_auc_mean'], d['test_metrics']['roc_auc_macro'], d['test_metrics']['accuracy'],
        d['derived']['sensitivity'], d['derived']['specificity'],
        d['confusion']['tn'], d['confusion']['fp'], d['confusion']['fn'], d['confusion']['tp']))
print('CV order  :', cv_rank)
print('test order:', test_rank)
print('same order:', summary['ranking']['cv_vs_test_same_order'])
for m in test_rank:
    ci = summary['models'][m]['auc_bootstrap_ci']
    print('AUC 95%%CI %-20s %.6f [%.6f, %.6f]' % (m, ci['auc'], ci['ci_low'], ci['ci_high']))
print('baseline match:', summary['baseline_check']['matches_reference'])
