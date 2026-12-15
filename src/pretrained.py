import sys, os, pickle, copy, numpy as np, torch
sys.path.insert(0, "src")
from xgboost import XGBClassifier
from mtl import *
from improve_split import make_split
from sklearn.linear_model import LogisticRegression
from scipy.stats import wilcoxon
torch.set_num_threads(4)
D0 = load(); K = N_PRIMARY
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))); sg = lambda z: 1 / (1 + np.exp(-z))
f = "data/processed/chemberta.npy"
if not os.path.exists(f):
    from transformers import AutoTokenizer, AutoModel
    n = "DeepChem/ChemBERTa-77M-MTR"; tok = AutoTokenizer.from_pretrained(n); m = AutoModel.from_pretrained(n).eval(); out = []
    with torch.no_grad():
        for i in range(0, len(D0["smiles"]), 64):
            b = tok(D0["smiles"][i:i + 64], padding=True, truncation=True, max_length=256, return_tensors="pt")
            h = m(**b).last_hidden_state; a = b["attention_mask"].unsqueeze(-1).float(); out.append(((h * a).sum(1) / a.sum(1)).numpy())
    np.save(f, np.concatenate(out)); print("embedded", flush=True)
E_ = np.load(f); print("embedding dim", E_.shape, flush=True)
R = {}
for sp in [0, 1, 2]:
    D = copy.copy(D0); D["split"] = make_split(D0, sp); tr, va, te = (np.array(D["split"][k]) for k in ["train", "val", "test"])
    mu, sd = E_[tr].mean(0), E_[tr].std(0) + 1e-6; Es = ((E_ - mu) / sd).astype(np.float32); Xr = build_features(D, "rich"); Xc = np.concatenate([Xr, Es], 1)
    for seed in [0, 1, 2]:
        P = pickle.load(open(f"results/cache/s{sp}_{seed}.pkl", "rb")); P = {n: (P[n][0], P[n][1]) for n in ["XGB", "RF", "NN_single", "MTL", "GNN", "GNN+feat"]}
        new = {}
        r = train(D, Es, seed, aux=False); new["CB_MLP"] = (r["val"][:, :K], r["test"][:, :K])           # embeddings only
        r = train(D, Xc, seed, aux=False); new["Rich+CB_NN"] = (r["val"][:, :K], r["test"][:, :K])      # fingerprints+descriptors+embedding
        r = train(D, Xc, seed); new["Rich+CB_MTL"] = (r["val"][:, :K], r["test"][:, :K])
        pv, pt = np.zeros((len(va), K)), np.zeros((len(te), K))
        for t in range(K):
            m = D["mask"][tr, t] > 0; y = D["Y"][tr, t][m]
            c = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.3, n_jobs=1, random_state=seed, verbosity=0, scale_pos_weight=(y == 0).sum() / max((y == 1).sum(), 1)).fit(Xc[tr][m], y)
            pv[:, t] = c.predict_proba(Xc[va])[:, 1]; pt[:, t] = c.predict_proba(Xc[te])[:, 1]
        new["Rich+CB_XGB"] = (pv, pt); P.update(new)
        z = {}
        for n in P: v = lg(P[n][0]); mu_, sd_ = v.mean(0), v.std(0) + 1e-6; z[n] = ((v - mu_) / sd_, (lg(P[n][1]) - mu_) / sd_)
        ens = lambda ns: float(np.nanmean(evaluate(D, sg(np.mean([z[n][0] for n in ns], 0)), sg(np.mean([z[n][1] for n in ns], 0)))["roc"]))
        base = ["XGB", "RF", "NN_single", "MTL", "GNN", "GNN+feat"]
        for n in new: R.setdefault(n, []).append(float(np.nanmean(evaluate(D, *P[n])["roc"])))
        R.setdefault("Uniform-6 (before)", []).append(ens(base))
        R.setdefault("Uniform-6 + embedding models (after)", []).append(ens(base + list(new)))
        R.setdefault("Uniform-6 + CB_MLP only", []).append(ens(base + ["CB_MLP"]))
        print(f"s{sp} seed{seed}: before {R['Uniform-6 (before)'][-1]:.3f} after {R['Uniform-6 + embedding models (after)'][-1]:.3f} | CB_MLP {R['CB_MLP'][-1]:.3f} Rich+CB_NN {R['Rich+CB_NN'][-1]:.3f} Rich+CB_XGB {R['Rich+CB_XGB'][-1]:.3f}", flush=True)
b = np.array(R["Uniform-6 (before)"])
print("\nMEAN over 9 runs:")
for k, v in R.items():
    v = np.array(v); d = v - b; print(f"  {k:38s} {v.mean():.4f}  diff {d.mean():+.4f}  wins {(d > 0).sum()}/9" + (f"  p={wilcoxon(d).pvalue:.3f}" if np.any(d) and "before" not in k else ""))
