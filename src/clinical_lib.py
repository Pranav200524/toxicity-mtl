import numpy as np
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
lgt = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
def mk_models(): return [RandomForestClassifier(400, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=4, random_state=0, max_features="sqrt"),
                         XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.06, colsample_bytree=0.3, subsample=0.8, n_jobs=4, tree_method="hist", verbosity=0)]
def fit_pred(Xa, ya, Xb):
    p = []
    for m in mk_models(): m.fit(Xa, ya); p.append(m.predict_proba(Xb)[:, 1])
    return np.mean([lgt(x) for x in p], 0)
