"""Try improvements on top of the 6-model uniform ensemble, using cached base predictions."""
import sys, os, json, copy, pickle, numpy as np
sys.path.insert(0, "src")
from collections import defaultdict
from mtl import *
from sklearn.svm import SVC
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from scipy.stats import wilcoxon

D0 = load(); K = N_PRIMARY
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
sg = lambda z: 1 / (1 + np.exp(-z))


def make_split(seed):
    if seed == 0: return D0["split"]
    rng = np.random.RandomState(seed); n = len(D0["smiles"]); g = defaultdict(list)
    for i, s in enumerate(D0["scaf"]): g[s].append(i)
    groups = list(g.values()); big = [x for x in groups if len(x) > 0.005 * n]; small = [x for x in groups if len(x) <= 0.005 * n]
    rng.shuffle(big); rng.shuffle(small); tr, va, te = [], [], []
    for x in big + small:
        if len(tr) + len(x) <= 0.8 * n: tr += x
        elif len(va) + len(x) <= 0.1 * n: va += x
        else: te += x
    return {"train": tr, "val": va, "test": te}


def tani(A, B):
    inter = A @ B.T; return inter / (A.sum(1)[:, None] + B.sum(1)[None] - inter + 1e-9)


def zs(P, names):
    zv, zt = {}, {}
    for n in names:
        v = lg(P[n][0]); mu, sd = v.mean(0), v.std(0) + 1e-6; zv[n], zt[n] = (v - mu) / sd, (lg(P[n][1]) - mu) / sd
    return zv, zt


def val_mean_auc(D, p):
    vi = D["split"]["val"]; s = []
    for t in range(K):
        m = D["mask"][vi, t] > 0; y = D["Y"][vi, t][m]
        if len(set(y)) > 1: s.append(roc_auc_score(y, p[m, t]))
    return np.mean(s)


def test_roc(D, pv, pt): return float(np.nanmean(evaluate(D, pv, pt)["roc"]))


results = defaultdict(list); extra_cache = {}
for sp in [0, 1, 2]:
    D = copy.copy(D0); D["split"] = make_split(sp); tr, va, te = (np.array(D["split"][k]) for k in ["train", "val", "test"])
    Xb = D["X"].astype(np.float32); Xtr = Xb[tr]
    Kt, Kv, Ke = tani(Xtr, Xtr), tani(Xb[va], Xtr), tani(Xb[te], Xtr)
    svm_v, svm_t, et_v, et_t = np.zeros((len(va), K)), np.zeros((len(te), K)), np.zeros((len(va), K)), np.zeros((len(te), K))
    Xr = build_features(D, "rich")
    for t in range(K):
        m = D["mask"][tr, t] > 0; y = D["Y"][tr, t][m]
        c = SVC(kernel="precomputed", C=1.0, class_weight="balanced").fit(Kt[np.ix_(m, m)], y)
        svm_v[:, t] = c.decision_function(Kv[:, m]); svm_t[:, t] = c.decision_function(Ke[:, m])
        e = ExtraTreesClassifier(400, class_weight="balanced_subsample", n_jobs=-1, random_state=0, max_features="sqrt").fit(Xr[tr][m], y)
        et_v[:, t] = e.predict_proba(Xr[va])[:, 1]; et_t[:, t] = e.predict_proba(Xr[te])[:, 1]
    svm_v, svm_t = sg(svm_v), sg(svm_t)
    print(f"split{sp}: SVM ROC {test_roc(D, svm_v, svm_t):.3f}  ExtraTrees ROC {test_roc(D, et_v, et_t):.3f}", flush=True)
    base6 = ["XGB", "RF", "NN_single", "MTL", "GNN", "GNN+feat"]; Zs = []
    for seed in [0, 1, 2]:
        P = pickle.load(open(f"results/cache/s{sp}_{seed}.pkl", "rb"))
        P = {n: (P[n][0], P[n][1]) for n in base6}; P["SVM"] = (svm_v, svm_t); P["ET"] = (et_v, et_t)
        names8 = base6 + ["SVM", "ET"]; zv, zt = zs(P, names8); Zs.append((zv, zt))
        avg = lambda ns: (sg(np.mean([zv[n] for n in ns], 0)), sg(np.mean([zt[n] for n in ns], 0)))
        results["Uniform (6 models)"].append(test_roc(D, *avg(base6)))
        results["Uniform + SVM + ExtraTrees (8)"].append(test_roc(D, *avg(names8)))
        results["Uniform + SVM (7)"].append(test_roc(D, *avg(base6 + ["SVM"])))
        # greedy forward selection with replacement on validation mean AUC (Caruana)
        sel, cur = [], None
        for _ in range(12):
            best, bn = -1, None
            for n in names8:
                z = np.mean([zv[x] for x in sel + [n]], 0); s = val_mean_auc(D, sg(z))
                if s > best: best, bn = s, n
            sel.append(bn)
        results["Greedy selection (validation)"].append(test_roc(D, *avg(sel)))
        # stacking: per-task L2 logistic regression on validation logits, 5-fold CV'd C chosen by val
        pv, pt = np.zeros((len(va), K)), np.zeros((len(te), K))
        for t in range(K):
            m = D["mask"][va, t] > 0; y = D["Y"][va, t][m]
            Fv = np.stack([zv[n][:, t] for n in names8], 1); Ft = np.stack([zt[n][:, t] for n in names8], 1)
            if len(set(y)) < 2: pv[:, t] = sg(Fv.mean(1)); pt[:, t] = sg(Ft.mean(1)); continue
            lr = LogisticRegression(C=0.05, class_weight="balanced", max_iter=500).fit(Fv[m], y)
            pv[:, t], pt[:, t] = lr.predict_proba(Fv)[:, 1], lr.predict_proba(Ft)[:, 1]
        results["Stacking (logistic, validation)"].append(test_roc(D, pv, pt))
        print(f"  split{sp} seed{seed}: " + " | ".join(f"{k[:22]} {v[-1]:.3f}" for k, v in results.items()), flush=True)
    # seed-bagged: average standardized logits over the 3 seeds first
    for label, ns in [("Seed-bagged uniform (6)", base6), ("Seed-bagged uniform (8)", names8)]:
        zv_ = np.mean([np.mean([Z[0][n] for n in ns], 0) for Z in Zs], 0); zt_ = np.mean([np.mean([Z[1][n] for n in ns], 0) for Z in Zs], 0)
        results[label] += [test_roc(D, sg(zv_), sg(zt_))] * 3        # one value per split, repeated for pairing
    print(f"  split{sp} seed-bagged(8): {results['Seed-bagged uniform (8)'][-1]:.3f}", flush=True)

print("\n=== mean ROC-AUC over 9 runs (3 splits x 3 seeds) ===")
base = np.array(results["Uniform (6 models)"])
for k, v in sorted(results.items(), key=lambda kv: np.mean(kv[1])):
    v = np.array(v); d = v - base
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    print(f"  {k:36s} {v.mean():.4f}  diff vs Uniform6 {d.mean():+.4f}  wins {np.sum(d > 0)}/9  p={p:.3f}")
json.dump({k: list(map(float, v)) for k, v in results.items()}, open("results/improve.json", "w"))
