"""New member: ToxCast-cascade (out-of-fold ToxCast predictions as extra features for Tox21 XGB)."""
import sys, os, json, copy, pickle, numpy as np
sys.path.insert(0, "src")
from xgboost import XGBClassifier
from improve_split import make_split
from mtl import *
from sklearn.model_selection import KFold
from scipy.stats import wilcoxon
D0 = load(); K = N_PRIMARY; NT = D0["Y"].shape[1]
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))); sg = lambda z: 1 / (1 + np.exp(-z))
def zs(P, names):
    zv, zt = {}, {}
    for n in names:
        v = lg(P[n][0]); mu, sd = v.mean(0), v.std(0) + 1e-6; zv[n], zt[n] = (v - mu) / sd, (lg(P[n][1]) - mu) / sd
    return zv, zt
mk = lambda: XGBClassifier(n_estimators=80, max_depth=4, learning_rate=0.1, colsample_bytree=0.3, subsample=0.8, n_jobs=4, tree_method="hist", verbosity=0)
res = {"base6": [], "base6+CASC": [], "CASC": []}
base6 = ["XGB", "RF", "NN_single", "MTL", "GNN", "GNN+feat"]
for sp in [0, 1, 2]:
    D = copy.copy(D0); D["split"] = make_split(D0, sp); tr, va, te = (np.array(D["split"][k]) for k in ["train", "val", "test"])
    Xr = build_features(D, "rich"); n = len(Xr)
    A = np.zeros((n, NT - K), np.float32); kf = KFold(5, shuffle=True, random_state=0)
    for j in range(K, NT):
        m = D["mask"][:, j] > 0; y = D["Y"][:, j]; trm = tr[m[tr]]; pv = np.zeros(len(va) + len(te)); vt = np.concatenate([va, te])
        for a, b in kf.split(trm):
            c = mk().fit(Xr[trm[a]], y[trm[a]]); A[trm[b], j - K] = c.predict_proba(Xr[trm[b]])[:, 1]; pv += c.predict_proba(Xr[vt])[:, 1] / 5
        miss = tr[~m[tr]]
        if len(miss): A[miss, j - K] = np.nan   # unlabeled train rows: fill below with full-model pred
        A[vt, j - K] = pv
        if len(miss):
            c = mk().fit(Xr[trm], y[trm]); A[miss, j - K] = c.predict_proba(Xr[miss])[:, 1]
    XA = np.hstack([Xr, A]); pv_, pt_ = np.zeros((len(va), K)), np.zeros((len(te), K))
    for t in range(K):
        m = D["mask"][tr, t] > 0; y = D["Y"][tr, t][m]; spw = (y == 0).sum() / max(1, (y == 1).sum())
        c = mk().set_params(scale_pos_weight=spw).fit(XA[tr][m], y); pv_[:, t] = c.predict_proba(XA[va])[:, 1]; pt_[:, t] = c.predict_proba(XA[te])[:, 1]
    r = float(np.nanmean(evaluate(D, pv_, pt_)["roc"])); print(f"split{sp} CASC alone {r:.4f}", flush=True)
    for seed in [0, 1, 2]:
        P = pickle.load(open(f"results/cache/s{sp}_{seed}.pkl", "rb")); P = {k: (P[k][0], P[k][1]) for k in base6}; P["CASC"] = (pv_, pt_)
        zv, zt = zs(P, base6 + ["CASC"]); f = lambda ns: float(np.nanmean(evaluate(D, sg(np.mean([zv[x] for x in ns], 0)), sg(np.mean([zt[x] for x in ns], 0)))["roc"]))
        res["base6"].append(f(base6)); res["base6+CASC"].append(f(base6 + ["CASC"])); res["CASC"].append(r)
        print(f"  seed{seed}: base6 {res['base6'][-1]:.4f}  +CASC {res['base6+CASC'][-1]:.4f}", flush=True)
b = np.array(res["base6"]); c = np.array(res["base6+CASC"]); d = c - b
print(f"\nCASC alone {np.mean(res['CASC']):.4f} | base6 {b.mean():.4f} | base6+CASC {c.mean():.4f} diff {d.mean():+.4f} wins {(d>0).sum()}/9 p={wilcoxon(d).pvalue:.4f}")
json.dump(res, open("results/improve3.json", "w"))
