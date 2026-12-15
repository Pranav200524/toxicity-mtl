"""Risk tiers for clinical-facing models from out-of-fold (scaffold-grouped) predictions: low <= 40th pct, high >= 75th pct; measured toxic rate per tier."""
import sys, pickle, json; sys.path.insert(0, "src")
import numpy as np, pandas as pd, joblib
from rdkit import Chem, RDLogger; RDLogger.DisableLog("rdApp.*")
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from clinical_lib import fit_pred
F = pickle.load(open("results/cache/clin_feats.pkl", "rb")); RES = json.load(open("results/clinical.json"))
ct = pd.read_csv("data/clintox.csv.gz")[["smiles", "CT_TOX"]].rename(columns={"CT_TOX": "y"}); am = pd.read_csv("data/clinical/ames.tsv", sep="\t")[["Drug", "Y"]].rename(columns={"Drug": "smiles", "Y": "y"})
for n, d in [("ClinTox", ct), ("Ames", am)]:
    d = d.copy(); d["mol"] = d.smiles.map(Chem.MolFromSmiles); d = d.dropna(subset=["mol"]); d["can"] = d.mol.map(Chem.MolToSmiles)
    d = d.groupby("can").agg(y=("y", "mean"), mol=("mol", "first")).reset_index(); d["y"] = (d.y >= 0.5).astype(int); rich, tox = F[n]
    ok = [i for i in range(len(d)) if rich[i] is not None and tox[i] is not None]; d = d.iloc[ok].reset_index(drop=True)
    X = np.stack([rich[i] for i in ok]).astype(np.float32); y = d.y.values; grp = pd.factorize(d.mol.map(lambda m: MurckoScaffold.MurckoScaffoldSmiles(mol=m)))[0]
    g2 = np.random.RandomState(0).permutation(grp.max() + 1)[grp]; z = np.zeros(len(d))
    for tr, te in GroupKFold(5).split(X, y, g2): z[te] = fit_pred(X[tr], y[tr], X[te])
    p = 1 / (1 + np.exp(-z)); lo, hi = float(np.quantile(p, 0.40)), float(np.quantile(p, 0.75)); tier = np.where(p <= lo, 0, np.where(p >= hi, 2, 1))
    RES[n]["tiers"] = dict(low_cut=lo, high_cut=hi, base_rate=float(y.mean()), table=[dict(tier=t, n=int((tier == i).sum()), toxic_rate=float(y[tier == i].mean())) for i, t in enumerate(["low", "medium", "high"])])
    m = joblib.load(f"models/clinical/{n.lower()}.joblib"); m["low_cut"], m["high_cut"] = lo, hi; joblib.dump(m, f"models/clinical/{n.lower()}.joblib")
    print(n, "auc", round(roc_auc_score(y, p), 3), RES[n]["tiers"], flush=True)
json.dump(RES, open("results/clinical.json", "w"), indent=1, default=float)
