"""Runs every model / ablation on the identical scaffold split with 5 seeds."""
import sys, os, json, time, pickle
sys.path.insert(0, "src")
import numpy as np, pandas as pd, torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from mtl import *

RDLogger.DisableLog("rdApp.*")
os.makedirs("results/probs", exist_ok=True); os.makedirs("models", exist_ok=True)
SEEDS = [0, 1, 2, 3, 4]
D = load(); Xm = build_features(D, "morgan"); Xr = build_features(D, "rich")
tr, va, te = (np.array(D["split"][k]) for k in ["train", "val", "test"])
res = {}


def record(name, seed, pv, pt, extra=None):
    m = evaluate(D, pv, pt)
    res.setdefault(name, {})[seed] = m
    np.save(f"results/probs/{name}_s{seed}_val.npy", pv[:, :N_PRIMARY]); np.save(f"results/probs/{name}_s{seed}_test.npy", pt[:, :N_PRIMARY])
    print(f"{name:28s} seed{seed} ROC {np.nanmean(m['roc']):.3f} PR {np.nanmean(m['pr']):.3f}", flush=True)
    json.dump(res, open("results/metrics.json", "w"))


# ---- self-supervised pretraining on unlabeled ZINC molecules + training fingerprints
if not os.path.exists("models/pretrained_trunk.pt"):
    print("pretraining trunk ...", flush=True)
    z = pd.read_csv("data/zinc250k.csv")["smiles"].str.strip().sample(60000, random_state=0)
    gen = AllChem.GetMorganGenerator(radius=2, fpSize=2048)
    fps = []
    for s in z:
        m = Chem.MolFromSmiles(s)
        if m is not None: fps.append(gen.GetFingerprintAsNumPy(m).astype(np.float32))
    Xp = np.concatenate([np.stack(fps), Xm[tr]])
    torch.save(pretrain_trunk(Xp, epochs=12), "models/pretrained_trunk.pt")
init = torch.load("models/pretrained_trunk.pt")

# ---- classical baselines (one model per endpoint, labelled rows only)
for seed in SEEDS:
    for name, mk in [("RandomForest", lambda s: RandomForestClassifier(300, class_weight="balanced_subsample", n_jobs=-1, random_state=s, min_samples_leaf=1)),
                     ("XGBoost", lambda s: XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5, n_jobs=1, random_state=s, verbosity=0))]:
        pv, pt = np.zeros((len(va), N_PRIMARY)), np.zeros((len(te), N_PRIMARY))
        for t in range(N_PRIMARY):
            m = D["mask"][tr, t] > 0; y = D["Y"][tr, t][m]
            clf = mk(seed)
            if name == "XGBoost": clf.set_params(scale_pos_weight=(y == 0).sum() / max((y == 1).sum(), 1))
            clf.fit(Xm[tr][m], y)
            pv[:, t] = clf.predict_proba(Xm[va])[:, 1]; pt[:, t] = clf.predict_proba(Xm[te])[:, 1]
        record(name, seed, pv, pt)

# ---- neural models and ablations
CONFIGS = {
    "NN_Tox21_only":            (Xm, dict(aux=False)),
    "MTL_conventional":         (Xm, dict()),
    "MTL_adaptive":             (Xm, dict(adaptive=True)),
    "Adaptive+ScaffoldRW":      (Xm, dict(adaptive=True, scaf_rw=True)),
    "Adaptive+RichFeatures":    (Xr, dict(adaptive=True)),
    "Adaptive+Hierarchy":       (Xm, dict(adaptive=True, hier=True)),
    "Adaptive+Pretrained":      (Xm, dict(adaptive=True, init=init)),
    "Full(all four)":           (Xr, dict(adaptive=True, scaf_rw=True, hier=True)),
    "Conventional+RichFeatures": (Xr, dict()),
}
weights_log = {}
for name, (x, kw) in CONFIGS.items():
    for seed in SEEDS:
        t0 = time.time(); r = train(D, x, seed, **kw)
        record(name, seed, r["val"], r["test"])
        if kw.get("adaptive") and name in ("MTL_adaptive", "Full(all four)"):
            weights_log.setdefault(name, {})[seed] = r["weights"]
        if seed == 0: torch.save(r["net"].state_dict(), f"models/{name}_s0.pt")
json.dump(weights_log, open("results/task_weights.json", "w"))
print("DONE")
