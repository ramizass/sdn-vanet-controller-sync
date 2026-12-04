"""[v3 2026-11-11] XGBoost baseline for the v3 model (thesis design: supervised
mapping from the 10-dim state to the best FIXED interval for the current
traffic state). Labels: argmin_tau  ALPHA/tau + BETA*mu(n,v)*min(1, P0 + KAPPA*(tau+1)/2),
the long-run cost of periodic synchronisation under the v3 age-based failure
model (migration ages are uniform on 1..tau). 5000 states sampled along v3
training-environment rollouts with random intervals; same classifier settings
as the thesis (train_xgb.py)."""
import pickle, random, numpy as np
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import KFold, cross_val_score
from env.sdn_env import SDNVANETEnv
from config import *

def best_fixed_tau(n, v, lam=1.0):
    mu = mu_mig_model(n, v)
    c = {t: ALPHA / t + lam * BETA * mu * min(1.0, P0 + KAPPA * (t + 1) / 2) for t in ACTION_SPACE}
    return min(c, key=c.get)

if __name__ == '__main__':
    random.seed(42); rng = np.random.default_rng(42)
    env = SDNVANETEnv(seed=42)
    X, y = [], []
    s = env.reset()
    while len(X) < 5000:
        a = int(rng.integers(ACTION_SIZE))
        s, _, d, _ = env.step(a)
        if rng.random() < 0.02:
            X.append(s); y.append(best_fixed_tau(env.n, env.v))
        if d:
            s = env.reset()
    X = np.array(X, dtype=np.float32); y = np.array(y)
    u, c = np.unique(y, return_counts=True); print('labels', dict(zip(u.tolist(), c.tolist())))
    le = LabelEncoder(); ye = le.fit_transform(y)
    xgb = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, subsample=0.8,
                        colsample_bytree=0.8, random_state=42, eval_metric='mlogloss', verbosity=0, n_jobs=1)
    idx = rng.permutation(len(X)); k = int(0.8 * len(X))
    xgb.fit(X[idx[:k]], ye[idx[:k]])
    print('hold-out accuracy (20%%): %.4f' % (xgb.predict(X[idx[k:]]) == ye[idx[k:]]).mean())
    xgb.fit(X, ye)
    pickle.dump({'model': xgb, 'classes': le.classes_.tolist()}, open('models/xgb_v3.pkl', 'wb'))
    print('saved models/xgb_v3.pkl')
