import sys, os, json, warnings
warnings.filterwarnings('ignore')
import joblib
base = 'C:/Users/RW/NPP/SessionHistory/2026-10-27_20_26_48_6c3694/多分类器基准与调优/工作流总结'
est = joblib.load(base + '/Random Forest Classifier/模型/Random Forest Classifier_Model.pkl')
gp = est.get_params()
keep = ['n_estimators','max_depth','max_features','min_samples_split','min_samples_leaf','criterion','bootstrap','random_state','n_jobs','class_weight']
print(type(est).__name__)
print(json.dumps({k: str(gp.get(k)) for k in keep if k in gp}, indent=1))
print('n_features_in_', getattr(est,'n_features_in_',None))