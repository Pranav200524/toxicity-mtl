"""External validation on ClinTox (CT_TOX): zero-shot use of the Tox21 ensemble + transfer-as-features vs RF (scaffold-grouped CV)."""
import sys; sys.path.insert(0, "src")
from xgboost import XGBClassifier
import torch; torch.set_num_threads(1)
import numpy as np, pandas as pd, json
from ensemble import Ensemble
from rdkit import Chem, RDLogger; RDLogger.DisableLog("rdApp.*")
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
d = pd.read_csv("data/clintox.csv.gz"); E = Ensemble()
S, sim, keep = [], [], []
for i, s in enumerate(d.smiles):
    try:
        r = E.predict(s)
        if r is None: continue
        S.append(np.ravel(r["score"])); sim.append(r["similarity"]); keep.append(i)
    except Exception: pass
d = d.iloc[keep].reset_index(drop=True); S = np.array(S); sim = np.array(sim); y = d.CT_TOX.values
print("n", len(d), "pos", y.sum(), "mean max-sim to Tox21", sim.mean().round(3))
out = {"n": len(d), "pos": int(y.sum())}
for nm, sc in [("zero-shot max", S.max(1)), ("zero-shot mean", S.mean(1)), ("zero-shot top3 mean", np.sort(S, 1)[:, -3:].mean(1))]:
    out[nm] = [roc_auc_score(y, sc), average_precision_score(y, sc)]
fp = np.stack([np.array(AllChem.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprintAsNumPy(Chem.MolFromSmiles(s))) for s in d.smiles])
g = pd.factorize(pd.Series([MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s)) for s in d.smiles]))[0]
res = {"RF Morgan": [], "LR on 12 Tox21 scores": [], "RF Morgan + 12 scores": []}
for tr, te in GroupKFold(5).split(fp, y, g):
    if y[tr].sum() == 0 or y[te].sum() == 0: continue
    for k, X, mk in [("RF Morgan", fp, lambda: RandomForestClassifier(500, class_weight="balanced", n_jobs=1, random_state=0)),
                     ("LR on 12 Tox21 scores", S, lambda: LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)),
                     ("RF Morgan + 12 scores", np.hstack([fp, S]), lambda: RandomForestClassifier(500, class_weight="balanced", n_jobs=1, random_state=0))]:
        m = mk().fit(X[tr], y[tr]); res[k].append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
for k, v in res.items(): out[k] = [float(np.mean(v)), float(np.std(v))]
print(json.dumps(out, indent=1, default=float)); json.dump(out, open("results/external_clintox.json", "w"), default=float)
