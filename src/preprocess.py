"""Module 1+2: standardize SMILES, merge Tox21 + ToxCast, scaffold split, fingerprints.

Outputs (data/processed/): X.npy, Y.npy, mask.npy, split.json, tasks.json, smiles.json,
and extra feature sets (desc.npy, maccs.npy) + scaffold ids for later modules.
"""
import json, os
import numpy as np, pandas as pd
from collections import defaultdict
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, MACCSkeys, Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")
D = "data"; OUT = f"{D}/processed"; os.makedirs(OUT, exist_ok=True)
N_AUX = 30          # number of ToxCast auxiliary tasks
SEED = 0

chooser = rdMolStandardize.LargestFragmentChooser()
uncharger = rdMolStandardize.Uncharger()

def standardize(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None: return None
    try:
        m = uncharger.uncharge(chooser.choose(m))
        out = Chem.MolToSmiles(m)
        return out if out and Chem.MolFromSmiles(out) is not None else None
    except Exception:
        return None

tox = pd.read_csv(f"{D}/tox21.csv.gz")
tc = pd.read_csv(f"{D}/toxcast_data.csv.gz")
tox_tasks = [c for c in tox.columns if c not in ("mol_id", "smiles")]

# choose auxiliary ToxCast assays: well covered and with enough positives
tcols = [c for c in tc.columns if c != "smiles"]
cov = tc[tcols].notna().mean(); pos = tc[tcols].mean()
cand = [c for c in tcols if cov[c] > 0.5 and 0.05 < pos[c] < 0.5]
aux_tasks = sorted(cand, key=lambda c: -cov[c])[:N_AUX]
print(f"{len(cand)} candidate ToxCast assays, using {len(aux_tasks)}")

tox["smiles"] = tox["smiles"].map(standardize); tc["smiles"] = tc["smiles"].map(standardize)
tox = tox.dropna(subset=["smiles"]); tc = tc.dropna(subset=["smiles"])
# duplicates: average labels then re-binarize (>=0.5 -> 1)
tox = tox.groupby("smiles")[tox_tasks].mean().round()
tc = tc.groupby("smiles")[aux_tasks].mean().round()
df = tox.join(tc, how="outer")          # union of compounds, NaN = missing
tasks = tox_tasks + aux_tasks
df = df[tasks]
df = df[df[tox_tasks].notna().any(axis=1)]  # keep molecules having >=1 Tox21 label
smiles = list(df.index)
Y = df.values.astype(np.float32); mask = (~np.isnan(Y)).astype(np.float32)
Y = np.nan_to_num(Y, nan=0.0)
print("molecules:", len(smiles), "tasks:", len(tasks), "label density:", mask.mean().round(3))

# scaffold split 80/10/10 (deterministic, big scaffolds -> train)
scaf = defaultdict(list); scaf_of = []
for i, s in enumerate(smiles):
    sc = MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s), includeChirality=False)
    scaf[sc].append(i); scaf_of.append(sc)
groups = sorted(scaf.values(), key=lambda g: (-len(g), g[0]))
n = len(smiles); tr, va, te = [], [], []
for g in groups:
    if len(tr) + len(g) <= 0.8 * n: tr += g
    elif len(va) + len(g) <= 0.1 * n: va += g
    else: te += g
print("split sizes", len(tr), len(va), len(te), "scaffolds", len(scaf))

# features
def morgan(m):
    return np.array(AllChem.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprintAsNumPy(m), dtype=np.uint8)
mols = [Chem.MolFromSmiles(s) for s in smiles]
X = np.stack([morgan(m) for m in mols])
maccs = np.stack([np.array(list(MACCSkeys.GenMACCSKeys(m)), dtype=np.uint8) for m in mols])
names = [d[0] for d in Descriptors._descList]
desc = np.array([[f(m) for _, f in Descriptors._descList] for m in mols], dtype=np.float64)
desc = np.nan_to_num(desc, nan=0.0, posinf=0.0, neginf=0.0)
desc = np.clip(desc, -1e6, 1e6)

np.save(f"{OUT}/X.npy", X); np.save(f"{OUT}/Y.npy", Y); np.save(f"{OUT}/mask.npy", mask)
np.save(f"{OUT}/maccs.npy", maccs); np.save(f"{OUT}/desc.npy", desc.astype(np.float32))
json.dump({"train": tr, "val": va, "test": te}, open(f"{OUT}/split.json", "w"))
json.dump({"tox21": tox_tasks, "aux": aux_tasks, "all": tasks}, open(f"{OUT}/tasks.json", "w"))
json.dump(smiles, open(f"{OUT}/smiles.json", "w"))
json.dump(scaf_of, open(f"{OUT}/scaffolds.json", "w"))
json.dump(names, open(f"{OUT}/desc_names.json", "w"))
print("saved", X.shape, maccs.shape, desc.shape)
