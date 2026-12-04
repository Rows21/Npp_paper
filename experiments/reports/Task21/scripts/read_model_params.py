import sys, os, json, warnings
warnings.filterwarnings('ignore')
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[v]='1'
import joblib
base = 'C:/Users/RW/NPP/SessionHistory/2026-10-27_20_26_48_6c3694/多分类器基准与调优/工作流总结'
files = {
  'RF': base + '/Random Forest Classifier/模型/Random Forest Classifier_Model.pkl',
  'SVM': base + '/SVM Classifier_4_5/模型/SVM Classifier_Model.pkl',
  'LR': base + '/Logistic Regression_4_6/模型/Logistic Regression_Model.pkl',
  'CB': base + '/CatBoost Classifier_4_7/模型/CatBoost Classifier_Model.pkl',
}
keys = {
 'RF': ['n_estimators','max_depth','max_features','min_samples_split','min_samples_leaf','criterion','random_state'],
 'SVM': ['C','gamma','kernel','probability','random_state'],
 'LR': ['C','penalty','solver','max_iter','random_state'],
 'CB': ['iterations','depth','learning_rate','loss_function','l2_leaf_reg','random_seed'],
}
out = {}
for name, p in files.items():
    est = joblib.load(p)
    obj = est
    # unwrap common wrappers
    for attr in ('best_estimator_','estimator','pipeline','model'):
        if hasattr(obj, attr):
            cand = getattr(obj, attr)
            if cand is not None and hasattr(cand, 'get_params'):
                obj = cand
                break
    info = {'type': type(est).__name__, 'inner': type(obj).__name__}
    try:
        gp = obj.get_params()
    except Exception as e:
        gp = {}
        info['err'] = str(e)
    info['params'] = {k: (gp.get(k) if not isinstance(gp.get(k), (list, dict)) else str(gp.get(k))[:60]) for k in keys[name] if k in gp}
    info['n_params'] = len(gp)
    out[name] = info
print(json.dumps(out, indent=1, default=str))