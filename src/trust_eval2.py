"""Per-endpoint selective prediction: keep the most confident fraction of predictions (|z| of ensemble) for each endpoint."""
import sys, pickle, json; sys.path.insert(0, "src")
import numpy as np
from improve_split import make_split
from mtl import *
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
D0 = load(); K = N_PRIMARY
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
base6 = ["XGB", "RF", "NN_single", "MTL", "GNN", "GNN+feat"]; FR = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
out = {"auc": [], "bacc": []}
for sp in [0, 1, 2]:
    sps = make_split(D0, sp); va, te = np.array(sps["val"]), np.array(sps["test"])
    Yv, Mv, Y, M = D0["Y"][va, :K], D0["mask"][va, :K] > 0, D0["Y"][te, :K], D0["mask"][te, :K] > 0
    for seed in [0, 1, 2]:
        P = pickle.load(open(f"results/cache/s{sp}_{seed}.pkl", "rb")); Zv = {n: lg(P[n][0]) for n in base6}
        zt = np.mean([(lg(P[n][1]) - Zv[n].mean(0)) / (Zv[n].std(0) + 1e-6) for n in base6], 0)
        zv = np.mean([(Zv[n] - Zv[n].mean(0)) / (Zv[n].std(0) + 1e-6) for n in base6], 0)
        ca, cb = [], []
        for f in FR:
            a, b = [], []
            for t in range(K):
                m = np.where(M[:, t])[0]; y = Y[m, t]; z = zt[m, t]
                keep = np.argsort(-np.abs(z))[: int(len(m) * f)]; yk, zk = y[keep], z[keep]
                if len(set(yk)) < 2: continue
                # decision threshold tuned on validation balanced accuracy
                mv = Mv[:, t]; ths = np.quantile(zv[mv, t], np.linspace(0.3, 0.95, 40)); th = ths[np.argmax([balanced_accuracy_score(Yv[mv, t], zv[mv, t] > h) for h in ths])]
                a.append(roc_auc_score(yk, zk)); b.append(balanced_accuracy_score(yk, zk > th))
            ca.append(np.mean(a)); cb.append(np.mean(b))
        out["auc"].append(ca); out["bacc"].append(cb)
print("per-run top30 minus all (auc):", np.round(np.array(out["auc"])[:,1]-np.array(out["auc"])[:,-1],3))
for k, v in out.items():
    v = np.array(v); print(k.ljust(5), "  ".join(f"{f:.1f}:{x:.3f}" for f, x in zip(FR, v.mean(0))), f"| top30% beats all in {(v[:, 1] > v[:, -1]).sum()}/9")
_a=np.array(out["auc"]); _b=np.array(out["bacc"])
json.dump({"coverage": FR, "by_split": [{"split": i, "auc_top30": float(_a[3*i:3*i+3,1].mean()), "auc_all": float(_a[3*i:3*i+3,-1].mean()), "bacc_top30": float(_b[3*i:3*i+3,1].mean()), "bacc_all": float(_b[3*i:3*i+3,-1].mean())} for i in range(3)], **{k: np.array(v).mean(0).tolist() for k, v in out.items()}}, open("results/trust_eval2.json", "w"))
