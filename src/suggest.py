"""Counterfactual detox suggestions: rule-based edits scored by the deployed ensemble (predictions, not lab results)."""
import numpy as np
from rdkit import Chem, DataStructs, RDLogger; RDLogger.DisableLog("rdApp.*")
from rdkit.Chem import AllChem, rdChemReactions

RULES = {  # name: reaction SMARTS
    "nitro -> H": "[c:1][N+](=O)[O-]>>[c:1]",
    "nitro -> NH2": "[c:1][N+](=O)[O-]>>[c:1][NH2]",
    "aryl Cl/Br/I -> H": "[c:1][Cl,Br,I]>>[c:1]",
    "aryl Cl/Br/I -> F": "[c:1][Cl,Br,I]>>[c:1]F",
    "aryl NH2 -> acetamide": "[c:1][NH2]>>[c:1]NC(C)=O",
    "aryl NH2 -> H": "[c:1][NH2]>>[c:1]",
    "enone C=C saturated": "[C:1]=[C:2][C:3]=[O:4]>>[C:1][C:2][C:3]=[O:4]",
    "aldehyde -> alcohol": "[CX3H1:1](=O)[#6:2]>>[C:1](O)[#6:2]",
    "aryl H -> OH": "[cH:1]>>[c:1]O",
    "aryl H -> COOH": "[cH:1]>>[c:1]C(=O)O",
    "aryl CH -> N (aza)": "[cH:1]>>[n:1]",
    "thiol -> alcohol": "[SX2H:1]>>[O:1]",
    "alkyl halide -> H": "[CX4:1][Cl,Br,I]>>[C:1]",
}
import json, os
_V = json.load(open("results/rule_validation.json")) if os.path.exists("results/rule_validation.json") else {}
_V2 = json.load(open("results/rule_validation2.json")) if os.path.exists("results/rule_validation2.json") else {}
def confirmed(name):
    a = _V2.get(name, {}).get("Ames", {}); return bool(a.get("pairs", 0) >= 20 and a.get("mean_change", 1) < 0 and (a.get("p") or 1) < 0.05)
# keep only rules whose measured Tox21 matched pairs show reduced toxicity (p<0.05, mean change<0, >=20 pairs)
KEEP = [k for k, v in _V.items() if v.get("pairs", 0) >= 20 and v.get("mean_change", 1) < 0 and v.get("p", 1) < 0.05] or list(RULES)
_RX = {k: rdChemReactions.ReactionFromSmarts(RULES[k]) for k in KEEP}
fp = lambda m: AllChem.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint(m)

def edits(smi):
    """All single-edit products: {product_smiles: rule_name}."""
    m = Chem.MolFromSmiles(smi); out = {}
    if m is None: return out
    base = Chem.MolToSmiles(m)
    for name, rx in _RX.items():
        for prods in rx.RunReactants((m,)):
            try:
                p = prods[0]; Chem.SanitizeMol(p); s = Chem.MolToSmiles(p)
                if s != base and Chem.MolFromSmiles(s) is not None: out.setdefault(s, name)
            except Exception: pass
    return out

def suggest(E, smi, k=5, min_sim=0.4, max_cand=60):
    r0 = E.predict(smi)
    if r0 is None: return None
    risk0 = float(np.mean(r0["score"])); f0 = fp(r0["mol"]); rows = []
    for s, name in list(edits(smi).items())[:max_cand]:
        m = Chem.MolFromSmiles(s); sim = DataStructs.TanimotoSimilarity(f0, fp(m))
        if sim < min_sim: continue
        try: r = E.predict(s)
        except Exception: continue
        if r is None: continue
        rows.append(dict(smiles=s, rule=name, evidence=_V.get(name, {}), evidence_ames=_V2.get(name, {}).get("Ames", {}), confirmed=confirmed(name), similarity=float(sim), risk=float(np.mean(r["score"])), delta=float(np.mean(r["score"]) - risk0),
                         max_endpoint=float(np.max(r["score"])), label=r["label"], in_domain=r["similarity"], _x=r["x"], _score=np.ravel(r["score"])))
    rows.sort(key=lambda d: d["delta"]); return dict(risk=risk0, label=r0["label"], suggestions=rows[:k])
