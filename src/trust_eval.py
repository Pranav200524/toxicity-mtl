"""Which reliability signal gives a real trust curve? 9 runs (3 splits x 3 seeds), uniform 6-model ensemble."""
import sys, pickle, json; sys.path.insert(0, "src")
import numpy as np
from improve_split import make_split
from mtl import *
from sklearn.metrics import roc_auc_score
D0 = load(); K = N_PRIMARY
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
base6 = ["XGB", "RF", "NN_single", "MTL", "GNN", "GNN+feat"]; FR = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
rk = lambda v: np.argsort(np.argsort(v)) / len(v)
res = {k: [] for k in ["agreement", "similarity", "extremity", "similarity+agreement"]}
for sp in [0, 1, 2]:
    D = dict(D0); sps = make_split(D0, sp); tr, va, te = (np.array(sps[k]) for k in ["train", "val", "test"]); X = D0["X"].astype(np.float32)
    inter = X[te] @ X[tr].T; sim = (inter / (X[te].sum(1)[:, None] + X[tr].sum(1)[None] - inter + 1e-9)).max(1)
    Y, M = D0["Y"][te, :K], D0["mask"][te, :K] > 0
    for seed in [0, 1, 2]:
        P = pickle.load(open(f"results/cache/s{sp}_{seed}.pkl", "rb")); Zv = {n: lg(P[n][0]) for n in base6}; Zt = {n: lg(P[n][1]) for n in base6}
        z = np.mean([(Zt[n] - Zv[n].mean(0)) / (Zv[n].std(0) + 1e-6) for n in base6], 0)
        spread = np.std([(Zt[n] - Zv[n].mean(0)) / (Zv[n].std(0) + 1e-6) for n in base6], 0).mean(1)
        sc = {"agreement": -spread, "similarity": sim, "extremity": np.abs(z).mean(1), "similarity+agreement": rk(sim) + rk(-spread)}
        for k, s in sc.items():
            order = np.argsort(-s); curve = []
            for f in FR:
                sel = order[: int(len(order) * f)]; a = []
                for t in range(K):
                    m = M[sel, t]; y = Y[sel, t][m]
                    if len(set(y)) > 1: a.append(roc_auc_score(y, z[sel, t][m]))
                curve.append(np.mean(a))
            res[k].append(curve)
print("coverage      " + "  ".join(f"{f:.1f}" for f in FR))
for k, v in res.items():
    v = np.array(v); print(f"{k:22s}" + "  ".join(f"{x:.3f}" for x in v.mean(0)), " top30pct-beats-all wins %d/9" % (v[:, 0] > v[:, -1]).sum())
json.dump({k: np.array(v).mean(0).tolist() for k, v in res.items()}, open("results/trust_eval.json", "w"))
