"""Cross-dataset validation of edit rules: matched pairs in Ames (mutagenicity) and ClinTox (clinical-trial toxicity). Negative change = less toxic."""
import sys, json; sys.path.insert(0, "src")
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from rdkit import Chem, RDLogger; RDLogger.DisableLog("rdApp.*")
from rdkit.Chem import rdChemReactions
from suggest import RULES
rx = {k: rdChemReactions.ReactionFromSmarts(v) for k, v in RULES.items()}
def load(p, sep, sc, yc):
    d = pd.read_csv(p, sep=sep)[[sc, yc]].rename(columns={sc: "s", yc: "y"}); d["m"] = d.s.map(Chem.MolFromSmiles); d = d.dropna(subset=["m"])
    d["can"] = d.m.map(Chem.MolToSmiles); return d.groupby("can").agg(y=("y", "mean"), m=("m", "first")).reset_index()
SETS = {"Ames": load("data/clinical/ames.tsv", "\t", "Drug", "Y"), "ClinTox": load("data/clintox.csv.gz", ",", "smiles", "CT_TOX")}
out = {}
for name, rule in rx.items():
    out[name] = {}
    for sn, d in SETS.items():
        idx = dict(zip(d.can, d.y)); ch = []
        for c, m, y in zip(d.can, d.m, d.y):
            for prods in rule.RunReactants((m,)):
                try: p = prods[0]; Chem.SanitizeMol(p); k = Chem.MolToSmiles(p)
                except Exception: continue
                if k in idx and k != c: ch.append(idx[k] - y)
        ch = np.array(ch)
        if len(ch) >= 8:
            nz = ch[ch != 0]; out[name][sn] = dict(pairs=len(ch), mean_change=float(ch.mean()), frac_less=float((ch < 0).mean()), frac_more=float((ch > 0).mean()), p=float(wilcoxon(nz).pvalue) if len(nz) >= 8 else None)
        else: out[name][sn] = dict(pairs=len(ch))
    print(name, out[name], flush=True)
json.dump(out, open("results/rule_validation2.json", "w"), indent=1)
