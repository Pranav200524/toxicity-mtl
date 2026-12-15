"""Generalization-Aware Ensemble (GAE) vs. strong single models, on 3 different scaffold splits.

Base learners (all on rich features): XGBoost, RandomForest, Tox21-only NN, conventional MTL NN.
GAE: per endpoint, blend base learners' standardized logits with weights = softmax(val ROC-AUC / tau),
chosen ONLY on the scaffold-validation set. Uniform ensemble is reported as a control.
"""
import sys, json, copy, numpy as np
sys.path.insert(0, "src")
from mtl import *
from collections import defaultdict
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

D0 = load(); K = N_PRIMARY; TAU = 0.02
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
sg = lambda z: 1 / (1 + np.exp(-z))


def make_split(D, seed):
    """seed 0 = original deterministic scaffold split; else randomized balanced scaffold split."""
    if seed == 0: return D0["split"]
    rng = np.random.RandomState(seed); n = len(D["smiles"]); g = defaultdict(list)
    for i, s in enumerate(D["scaf"]): g[s].append(i)
    groups = list(g.values()); big = [x for x in groups if len(x) > 0.05 * n * 0.1]; small = [x for x in groups if len(x) <= 0.05 * n * 0.1]
    rng.shuffle(big); rng.shuffle(small); tr, va, te = [], [], []
    for x in big + small:
        if len(tr) + len(x) <= 0.8 * n: tr += x
        elif len(va) + len(x) <= 0.1 * n: va += x
        else: te += x
    return {"train": tr, "val": va, "test": te}


def auc_val(D, p, t):
    vi = D["split"]["val"]; m = D["mask"][vi, t] > 0; y = D["Y"][vi, t][m]
    return roc_auc_score(y, p[m, t]) if len(set(y)) > 1 else 0.5


out = {}
for split_seed in [0, 1, 2]:
    D = copy.copy(D0); D["split"] = make_split(D0, split_seed)
    tr, va, te = (np.array(D["split"][k]) for k in ["train", "val", "test"])
    Xm = D["X"].astype(np.float32); Xr = build_features(D, "rich")
    for seed in [0, 1, 2]:
        preds = {}   # name -> (val, test) probabilities (n, 12)
        for name, mk in [("XGB", lambda: XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.3, n_jobs=1, random_state=seed, verbosity=0)),
                         ("RF", lambda: RandomForestClassifier(300, class_weight="balanced_subsample", n_jobs=-1, random_state=seed, max_features="sqrt"))]:
            pv, pt = np.zeros((len(va), K)), np.zeros((len(te), K))
            for t in range(K):
                m = D["mask"][tr, t] > 0; y = D["Y"][tr, t][m]; c = mk()
                if name == "XGB": c.set_params(scale_pos_weight=(y == 0).sum() / max((y == 1).sum(), 1))
                c.fit(Xr[tr][m], y); pv[:, t] = c.predict_proba(Xr[va])[:, 1]; pt[:, t] = c.predict_proba(Xr[te])[:, 1]
            preds[name] = (pv, pt)
        for name, kw in [("NN_single", dict(aux=False)), ("MTL", {})]:
            r = train(D, Xr, seed, **kw); preds[name] = (r["val"][:, :K], r["test"][:, :K])
        r = train(D, Xm, seed, adaptive=True, init=None); preds["MTL_adaptive_morgan"] = (r["val"][:, :K], r["test"][:, :K])

        names = list(preds); res = {n: evaluate(D, *preds[n]) for n in names}
        # standardized logits (statistics from the validation set only)
        zv, zt = {}, {}
        for n in names:
            v, t_ = lg(preds[n][0]), lg(preds[n][1]); mu, sd = v.mean(0), v.std(0) + 1e-6
            zv[n], zt[n] = (v - mu) / sd, (t_ - mu) / sd
        W = np.zeros((K, len(names)))
        for t in range(K):
            a = np.array([auc_val(D, preds[n][0], t) for n in names]); w = np.exp((a - a.max()) / TAU); W[t] = w / w.sum()
        ens = {}
        for label, wf in [("Uniform_ensemble", lambda t: np.ones(len(names)) / len(names)), ("GAE", lambda t: W[t])]:
            pv, pt = np.zeros((len(va), K)), np.zeros((len(te), K))
            for t in range(K):
                w = wf(t); pv[:, t] = sg(sum(w[i] * zv[n][:, t] for i, n in enumerate(names))); pt[:, t] = sg(sum(w[i] * zt[n][:, t] for i, n in enumerate(names)))
            res[label] = evaluate(D, pv, pt)
        for n, m in res.items():
            out.setdefault(f"split{split_seed}", {}).setdefault(n, []).append({k: float(np.nanmean(v)) for k, v in m.items()})
        print(f"split{split_seed} seed{seed}: " + " | ".join(f"{n} {np.nanmean(res[n]['roc']):.3f}" for n in res), flush=True)
        json.dump(out, open("results/final_metrics.json", "w"))

# summary
print("\n=== mean over seeds (ROC / PR / F1 / BalAcc) ===")
allr = defaultdict(list)
for sp, d in out.items():
    print(sp)
    for n, runs in d.items():
        m = {k: np.mean([r[k] for r in runs]) for k in ["roc", "pr", "f1", "bacc"]}; allr[n].append(m)
        print(f"  {n:22s} {m['roc']:.3f} {m['pr']:.3f} {m['f1']:.3f} {m['bacc']:.3f}")
print("AVERAGE OVER 3 SPLITS")
for n, ms in allr.items(): print(f"  {n:22s} " + " ".join(f"{np.mean([m[k] for m in ms]):.3f}" for k in ["roc", "pr", "f1", "bacc"]))
