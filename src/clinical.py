"""Clinical-facing panel: Ames mutagenicity (7.3k) + ClinTox clinical-trial toxicity (1.5k).
Tests whether the Tox21 ensemble's 12 in-vitro scores help, evaluates with scaffold-grouped CV, builds conformal + triage, trains final models."""
import sys, os, json, pickle, time; sys.path.insert(0, "src")
from xgboost import XGBClassifier
import torch; torch.set_num_threads(1)
import numpy as np, pandas as pd, joblib
from rdkit import Chem, RDLogger; RDLogger.DisableLog("rdApp.*")
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold
from scipy.stats import wilcoxon
from mtl import featurize_rich
from ensemble import Ensemble
E_ = Ensemble(); D = E_.D; NAMES = E_.names

def load_sets():
    ct = pd.read_csv("data/clintox.csv.gz")[["smiles", "CT_TOX"]].rename(columns={"CT_TOX": "y"})
    am = pd.read_csv("data/clinical/ames.tsv", sep="\t")[["Drug", "Y"]].rename(columns={"Drug": "smiles", "Y": "y"})
    out = {}
    for n, d in [("ClinTox", ct), ("Ames", am)]:
        d = d.copy(); d["mol"] = d.smiles.map(Chem.MolFromSmiles); d = d.dropna(subset=["mol"]); d["can"] = d.mol.map(Chem.MolToSmiles)
        d = d.groupby("can").agg(y=("y", "mean"), mol=("mol", "first")).reset_index(); d["y"] = (d.y >= 0.5).astype(int); out[n] = d.reset_index(drop=True)
    return out

CACHE = "results/cache/clin_feats.pkl"
sets = load_sets()
if os.path.exists(CACHE): F = pickle.load(open(CACHE, "rb"))
else:
    F = {}; t0 = time.time()
    for n, d in sets.items():
        rich, tox = [], []
        for i, (s, m) in enumerate(zip(d.can, d.mol)):
            try: r = E_.predict(s); rich.append(featurize_rich(D, m)[1]); tox.append(np.ravel(r["score"]))
            except Exception: rich.append(None); tox.append(None)
            if i % 1000 == 0: print(n, i, len(d), round(time.time() - t0), flush=True)
        F[n] = (rich, tox)
    pickle.dump(F, open(CACHE, "wb"))
lgt = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
RES = {}
def mk_models(): return [RandomForestClassifier(400, class_weight="balanced_subsample", min_samples_leaf=2, n_jobs=4, random_state=0, max_features="sqrt"),
                         XGBClassifier(n_estimators=250, max_depth=4, learning_rate=0.06, colsample_bytree=0.3, subsample=0.8, n_jobs=4, tree_method="hist", verbosity=0)]
def fit_pred(Xa, ya, Xb):
    p = []
    for m in mk_models(): m.fit(Xa, ya); p.append(m.predict_proba(Xb)[:, 1])
    return np.mean([lgt(x) for x in p], 0)

for n, d in sets.items():
    rich, tox = F[n]; ok = [i for i in range(len(d)) if rich[i] is not None and tox[i] is not None]; d = d.iloc[ok].reset_index(drop=True)
    Xr = np.stack([rich[i] for i in ok]).astype(np.float32); Xt = np.stack([tox[i] for i in ok]).astype(np.float32); y = d.y.values
    Xb = np.hstack([Xr, lgt(Xt)]); grp = pd.factorize(d.mol.map(lambda m: MurckoScaffold.MurckoScaffoldSmiles(mol=m)))[0]
    print(n, "molecules", len(d), "positives", y.sum(), flush=True)
    # bridge: zero-shot AUC of each Tox21 endpoint score vs the clinical label
    bridge = {NAMES[t]: float(roc_auc_score(y, Xt[:, t])) for t in range(12)}
    rows = {"fingerprint+desc": [], "+Tox21 scores": []}; oof = {k: np.zeros(len(d)) for k in rows}; cnt = np.zeros(len(d))
    for rep in range(3):
        rng = np.random.RandomState(rep); perm = rng.permutation(grp.max() + 1); g2 = perm[grp]
        for tr, te in GroupKFold(5).split(Xr, y, g2):
            if y[te].sum() == 0 or y[tr].sum() == 0: continue
            for k, X in [("fingerprint+desc", Xr), ("+Tox21 scores", Xb)]:
                z = fit_pred(X[tr], y[tr], X[te]); rows[k].append(roc_auc_score(y[te], z)); oof[k][te] += z
            cnt[te] += 1
        print(n, "rep", rep, {k: round(float(np.mean(v)), 4) for k, v in rows.items()}, flush=True)
    a, b = np.array(rows["fingerprint+desc"]), np.array(rows["+Tox21 scores"]); dd = b - a
    res = dict(n=int(len(d)), pos=int(y.sum()), auc_base=float(a.mean()), auc_base_sd=float(a.std()), auc_tox21=float(b.mean()), auc_tox21_sd=float(b.std()),
               diff=float(dd.mean()), wins=int((dd > 0).sum()), folds=len(dd), p=float(wilcoxon(dd).pvalue) if np.any(dd != 0) else 1.0, bridge=bridge)
    use = "+Tox21 scores" if (res["diff"] > 0 and res["p"] < 0.05) else "fingerprint+desc"; res["final_features"] = use
    Xf = Xb if use == "+Tox21 scores" else Xr; z = oof[use] / np.maximum(cnt, 1); pr = 1 / (1 + np.exp(-z)); res["pr_auc"] = float(average_precision_score(y, pr)); res["oof_auc"] = float(roc_auc_score(y, pr))
    # Mondrian conformal (alpha .2): calibrate on random half of scaffold groups, evaluate on other half
    rng = np.random.RandomState(7); gs = rng.permutation(grp.max() + 1); cal = np.isin(grp, gs[: len(gs) // 2]); tst = ~cal
    def qs(mask): return [float(np.quantile(1 - (pr[mask & (y == c)] if c == 1 else 1 - pr[mask & (y == c)]), min(1, np.ceil((np.sum(mask & (y == c)) + 1) * 0.8) / np.sum(mask & (y == c))))) for c in (0, 1)]
    q = qs(cal)
    in1, in0 = (1 - pr) <= q[1], pr <= q[0]; lab = np.where(in1 & ~in0, 1, np.where(in0 & ~in1, 0, -1))
    cov = np.mean(np.where(lab[tst] == -1, True, lab[tst] == y[tst])); dec = lab[tst] != -1
    res["conformal"] = dict(coverage=float(cov), decided=float(dec.mean()), acc_decided=float(np.mean(lab[tst][dec] == y[tst][dec])) if dec.any() else None, q=q)
    ter = np.digitize(pr, np.quantile(pr, [1 / 3, 2 / 3])); res["triage"] = [dict(tier=nm, n=int((ter == i).sum()), pos_rate=float(y[ter == i].mean())) for i, nm in enumerate(["low risk", "medium risk", "high risk"])]
    top = np.argsort(-pr); res["enrichment_top10pct"] = float(y[top[: max(1, len(y) // 10)]].mean() / y.mean())
    # final model on all data
    ms = mk_models(); [m.fit(Xf, y) for m in ms]; joblib.dump(dict(models=ms, features=use, q=res["conformal"]["q"]), f"models/clinical/{n.lower()}.joblib"); RES[n] = res
    print(n, json.dumps({k: v for k, v in res.items() if k != "bridge"}, default=float), flush=True)
json.dump(RES, open("results/clinical.json", "w"), indent=1, default=float)
