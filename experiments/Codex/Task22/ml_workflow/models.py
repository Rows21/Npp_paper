"""Library estimators, fold-local preprocessing, and search spaces."""
from catboost import CatBoostClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def model_specs(seed=42):
    def pipeline(estimator, scale=False):
        steps = [('imputer', SimpleImputer(strategy='median'))]
        if scale:
            steps.append(('scaler', StandardScaler()))
        return Pipeline(steps + [('model', estimator)])

    return {
        'Random Forest': (
            pipeline(RandomForestClassifier(random_state=seed, n_jobs=1)),
            {'model__n_estimators': [150, 250, 400],
             'model__max_depth': [None, 3, 5, 8, 12],
             'model__min_samples_split': randint(2, 11),
             'model__min_samples_leaf': randint(1, 5),
             'model__max_features': ['sqrt', 'log2', 0.5],
             'model__class_weight': [None, 'balanced']},
        ),
        'SVM': (
            pipeline(SVC(random_state=seed, cache_size=256), scale=True),
            [{'model__kernel': ['linear'], 'model__C': loguniform(1e-3, 1e3),
              'model__class_weight': [None, 'balanced']},
             {'model__kernel': ['rbf'], 'model__C': loguniform(1e-3, 1e3),
              'model__gamma': loguniform(1e-5, 1e-1),
              'model__class_weight': [None, 'balanced']}],
        ),
        'Logistic Regression': (
            pipeline(LogisticRegression(solver='liblinear', max_iter=10000,
                                        random_state=seed), scale=True),
            {'model__C': loguniform(1e-4, 1e3), 'model__penalty': ['l1', 'l2'],
             'model__class_weight': [None, 'balanced']},
        ),
        'CatBoost': (
            pipeline(CatBoostClassifier(loss_function='Logloss', verbose=False,
                                       random_seed=seed, thread_count=1,
                                       allow_writing_files=False)),
            {'model__iterations': [150, 300, 500], 'model__depth': [3, 4, 5, 6],
             'model__learning_rate': loguniform(0.015, 0.2),
             'model__l2_leaf_reg': loguniform(1, 20),
             'model__random_strength': uniform(0, 2),
             'model__auto_class_weights': ['None', 'Balanced']},
        ),
    }


def make_search(spec, seed=42, n_iter=16, inner_folds=3, jobs=4):
    estimator, space = spec
    return RandomizedSearchCV(
        estimator, param_distributions=space, n_iter=n_iter,
        scoring='roc_auc', refit=True,
        cv=StratifiedKFold(n_splits=inner_folds, shuffle=True, random_state=seed),
        random_state=seed, n_jobs=jobs, pre_dispatch=jobs,
        return_train_score=False, error_score='raise',
    )
