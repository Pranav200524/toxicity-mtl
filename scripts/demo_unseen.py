"""Live verification on UNSEEN molecules.
Run from the project root:  .venv/bin/python scripts/demo_unseen.py [n_molecules]
1. proves test scaffolds never appear in training, 2. predicts n unseen test molecules with the deployed ensemble,
3. compares to the measured Tox21 labels, 4. writes demo/unseen_molecules.csv to paste into the web app."""
import sys, os, json, numpy as np, csv
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, "src")
from ensemble import Ensemble
from sklearn.metrics import roc_auc_score
N = int(sys.argv[1]) if len(sys.argv) > 1 else 150
E = Ensemble(); D = E.D; K = len(E.names)
sc = json.load(open("data/processed/scaffolds.json")); sp = D["split"]
tr, te = set(sc[i] for i in sp["train"]), set(sc[i] for i in sp["test"])
print(f"train molecules {len(sp['train'])}, test molecules {len(sp['test'])}")
print(f"distinct scaffolds: train {len(tr)}, test {len(te)}; scaffolds shared between train and test: {len(tr & te)}")
rng = np.random.RandomState(7); rows = rng.choice(sp["test"], N, replace=False)
S, Y, M, out = [], [], [], []
for i in rows:
    R = E.predict(D["smiles"][i]); p = np.ravel(R["score"]); S.append(p); Y.append(D["Y"][i, :K]); M.append(D["mask"][i, :K] > 0)
    out.append((D["smiles"][i], p, R["label"], R["similarity"], D["Y"][i, :K], D["mask"][i, :K] > 0))
S, Y, M = np.array(S), np.array(Y), np.array(M)
print(f"\nPer-endpoint ROC-AUC on {N} unseen molecules (labels measured in the lab, never shown to the model):")
a = []
for t in range(K):
    m = M[:, t]; y = Y[m, t]
    if len(set(y)) > 1: v = roc_auc_score(y, S[m, t]); a.append(v); print(f"  {E.names[t]:14s} n={m.sum():3d} toxic={int(y.sum()):2d}  AUC {v:.3f}")
print(f"MEAN ROC-AUC {np.mean(a):.3f}   (full 762-molecule test set: 0.787; random guessing: 0.500)")
tot = dec = ok = 0
for _, p, lab, _, y, m in out:
    for t in range(K):
        if m[t]:
            tot += 1
            if lab[t] != "UNCERTAIN": dec += 1; ok += (lab[t] == "TOXIC") == bool(y[t])
print(f"Conformal: {dec/tot:.0%} of predictions decided, {ok/dec:.0%} of those decided correctly; {1-dec/tot:.0%} flagged UNCERTAIN")
os.makedirs("demo", exist_ok=True)
with open("demo/unseen_molecules.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["smiles", "measured_toxic_endpoints", "model_flagged_TOXIC", "similarity_to_training"])
    for s, p, lab, sim, y, m in out:
        w.writerow([s, " ".join(E.names[t] for t in range(K) if m[t] and y[t]), " ".join(E.names[t] for t in range(K) if lab[t] == "TOXIC"), f"{sim:.2f}"])
print("wrote demo/unseen_molecules.csv")
