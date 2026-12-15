"""Final deployable system: 6-model uniform ensemble + Mondrian conformal prediction.
Build (train + save):  .venv/bin/python src/ensemble.py
Use in code / app:     Ensemble().predict(smiles)
"""
import sys, os, json, pickle, numpy as np
from xgboost import XGBClassifier   # must be imported before torch (OpenMP conflict on macOS)
import torch, joblib
sys.path.insert(0, "src")
from mtl import *
from gnn import mol_graph, collate, DMPNN, train_gnn
from rdkit import Chem
from sklearn.ensemble import RandomForestClassifier

torch.set_num_threads(1)   # avoids an OpenMP deadlock between torch and xgboost/sklearn at inference
K = N_PRIMARY; ALPHA = 0.2; DIR = "models/ens"
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
sg = lambda z: 1 / (1 + np.exp(-z))
NAMES = ["XGB", "RF", "NN_single", "MTL", "GNN", "GNN+feat"]


def build(seed=0):
    os.makedirs(DIR, exist_ok=True); D = load(); T = len(D["tasks"]["all"])
    tr, va, te = (np.array(D["split"][k]) for k in ["train", "val", "test"]); Xr = build_features(D, "rich")
    G = pickle.load(open("data/processed/graphs.pkl", "rb")); P = {}
    pv, pt = np.zeros((len(va), K)), np.zeros((len(te), K)); xg = []; rfs = []
    for t in range(K):
        m = D["mask"][tr, t] > 0; y = D["Y"][tr, t][m]
        c = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.3, n_jobs=1, random_state=seed, verbosity=0,
                          scale_pos_weight=(y == 0).sum() / max((y == 1).sum(), 1)).fit(Xr[tr][m], y)
        c.save_model(f"{DIR}/xgb_{t}.json"); pv[:, t] = c.predict_proba(Xr[va])[:, 1]; pt[:, t] = c.predict_proba(Xr[te])[:, 1]
    P["XGB"] = (pv, pt)
    pv, pt = np.zeros((len(va), K)), np.zeros((len(te), K))
    for t in range(K):
        m = D["mask"][tr, t] > 0
        c = RandomForestClassifier(300, class_weight="balanced_subsample", n_jobs=-1, random_state=seed, min_samples_leaf=1).fit(Xr[tr][m], D["Y"][tr, t][m])
        joblib.dump(c, f"{DIR}/rf_{t}.joblib", compress=3); pv[:, t] = c.predict_proba(Xr[va])[:, 1]; pt[:, t] = c.predict_proba(Xr[te])[:, 1]
    P["RF"] = (pv, pt)
    for name, kw in [("NN_single", dict(aux=False)), ("MTL", {})]:
        r = train(D, Xr, seed, **kw); torch.save(r["net"].state_dict(), f"{DIR}/{name}.pt"); P[name] = (r["val"][:, :K], r["test"][:, :K])
    r = train_gnn(D, G, seed); torch.save(r["net"].state_dict(), f"{DIR}/GNN.pt"); P["GNN"] = (r["val"][:, :K], r["test"][:, :K])
    r = train_gnn(D, G, seed, feats=Xr[:, 2048:]); torch.save(r["net"].state_dict(), f"{DIR}/GNN+feat.pt"); P["GNN+feat"] = (r["val"][:, :K], r["test"][:, :K])
    stats = {}; zv, zt = [], []
    for n in NAMES:
        v = lg(P[n][0]); mu, sd = v.mean(0), v.std(0) + 1e-6; stats[n] = (mu.tolist(), sd.tolist()); zv.append((v - mu) / sd); zt.append((lg(P[n][1]) - mu) / sd)
    pv, pt = sg(np.mean(zv, 0)), sg(np.mean(zt, 0)); m = evaluate(D, pv, pt)
    print("ensemble test ROC %.3f PR %.3f" % (np.nanmean(m["roc"]), np.nanmean(m["pr"])))
    q = []   # conformal quantiles per task and class
    for t in range(K):
        mv = D["mask"][va, t] > 0; yv = D["Y"][va, t][mv]; qq = []
        for c in (0, 1):
            s = np.sort(1 - (pv[mv, t] if c == 1 else 1 - pv[mv, t])[yv == c]); n = len(s)
            qq.append(float(s[min(int(np.ceil((n + 1) * (1 - ALPHA))) - 1, n - 1)]))
        q.append(qq)
    json.dump({"stats": stats, "q": q, "alpha": ALPHA}, open(f"{DIR}/meta.json", "w"))


class Ensemble:
    def __init__(self):
        self.D = load(); self.meta = json.load(open(f"{DIR}/meta.json")); T = len(self.D["tasks"]["all"]); self.names = self.D["tasks"]["tox21"]
        self.xgb = [XGBClassifier() for _ in range(K)]
        for t, c in enumerate(self.xgb): c.load_model(f"{DIR}/xgb_{t}.json"); c.set_params(n_jobs=1)
        self.rf = [joblib.load(f"{DIR}/rf_{t}.joblib") for t in range(K)]
        for c in self.rf: c.n_jobs = 1
        d_in = build_features(self.D, "rich").shape[1]
        self.nn = Net(d_in, K); self.nn.load_state_dict(torch.load(f"{DIR}/NN_single.pt")); self.mtl = Net(d_in, T); self.mtl.load_state_dict(torch.load(f"{DIR}/MTL.pt"))
        self.g1 = DMPNN(T); self.g1.load_state_dict(torch.load(f"{DIR}/GNN.pt")); self.g2 = DMPNN(T, d_feat=d_in - 2048); self.g2.load_state_dict(torch.load(f"{DIR}/GNN+feat.pt"))
        for n in (self.nn, self.mtl, self.g1, self.g2): n.eval()
        self.Xtr = self.D["X"][self.D["split"]["train"]].astype(np.float32)

    def predict(self, smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None: return None
        fp, feat = featurize_rich(self.D, mol); x = feat[None]; g = collate([mol_graph(Chem.MolToSmiles(mol))]); xt = torch.tensor(x)
        with torch.no_grad():
            raw = {"XGB": np.array([c.predict_proba(x)[0, 1] for c in self.xgb]), "RF": np.array([c.predict_proba(x)[0, 1] for c in self.rf]),
                   "NN_single": torch.sigmoid(self.nn(xt))[0].numpy(), "MTL": torch.sigmoid(self.mtl(xt))[0, :K].numpy(),
                   "GNN": torch.sigmoid(self.g1(g))[0, :K].numpy(), "GNN+feat": torch.sigmoid(self.g2(g, xt[:, 2048:]))[0, :K].numpy()}
        z = np.mean([(lg(raw[n]) - np.array(self.meta["stats"][n][0])) / np.array(self.meta["stats"][n][1]) for n in NAMES], 0); p = sg(z)
        q = np.array(self.meta["q"]); in1 = (1 - p) <= q[:, 1]; in0 = p <= q[:, 0]
        label = ["TOXIC" if a and not b else "non-toxic" if b and not a else "UNCERTAIN" for a, b in zip(in1, in0)]
        inter = self.Xtr @ fp; sim = float((inter / (self.Xtr.sum(1) + fp.sum() - inter + 1e-9)).max())
        ps = np.array([raw[n] for n in NAMES]); spread = np.std([(lg(raw[n]) - np.array(self.meta["stats"][n][0])) / np.array(self.meta["stats"][n][1]) for n in NAMES], 0)
        return dict(mol=mol, fp=fp, x=x, score=p, label=label, similarity=sim, model_spread=spread, per_model=raw)


if __name__ == "__main__":
    build()
