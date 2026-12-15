"""Check each edit rule against MEASURED Tox21 labels: apply rule to every molecule; where the product is also in the dataset,
compare measured active-fraction over shared labelled endpoints (experimental matched pairs)."""
import sys, json; sys.path.insert(0, "src")
import numpy as np
from scipy.stats import wilcoxon
from rdkit import Chem
from suggest import _RX
S = json.load(open("data/processed/smiles.json")); Y = np.load("data/processed/Y.npy")[:, :12]; M = np.load("data/processed/mask.npy")[:, :12]
idx = {s: i for i, s in enumerate(S)}; res = {}
for name, rx in _RX.items():
    d = []
    for i, s in enumerate(S):
        m = Chem.MolFromSmiles(s)
        for prods in rx.RunReactants((m,)):
            try: p = prods[0]; Chem.SanitizeMol(p); j = idx.get(Chem.MolToSmiles(p))
            except Exception: continue
            if j is None or j == i: continue
            sh = (M[i] > 0) & (M[j] > 0)
            if sh.sum() >= 3: d.append(Y[j][sh].mean() - Y[i][sh].mean())   # product minus parent (negative = less toxic)
    d = np.array(d)
    if len(d) >= 5:
        nz = d[d != 0]; p = wilcoxon(nz).pvalue if len(nz) >= 5 else float("nan")
        res[name] = dict(pairs=len(d), mean_change=float(d.mean()), frac_less=float((d < 0).mean()), frac_more=float((d > 0).mean()), p=float(p))
    else: res[name] = dict(pairs=len(d))
    print(name, res[name], flush=True)
json.dump(res, open("results/rule_validation.json", "w"), indent=1)
