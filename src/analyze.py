"""Person 4 + extras: comparison tables, ablation, plots, calibration, uncertainty / applicability domain, task map."""
import sys, json, numpy as np, pandas as pd, torch, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "src")
from mtl import *

D = load(); tasks = D["tasks"]["all"]; K = N_PRIMARY
res = json.load(open("results/metrics.json"))
rows = []
for name, runs in res.items():
    per = {k: np.array([runs[s][k] for s in runs], dtype=float) for k in ["roc", "pr", "f1", "bacc"]}  # seeds x tasks
    row = {"Model": name}
    for k, lab in [("roc", "ROC-AUC"), ("pr", "PR-AUC"), ("f1", "F1"), ("bacc", "Bal.Acc")]:
        seedmeans = np.nanmean(per[k], axis=1)
        row[lab] = f"{seedmeans.mean():.3f} ± {seedmeans.std():.3f}"
        row[lab + "_m"] = seedmeans.mean()
    rows.append(row)
T = pd.DataFrame(rows)
T.drop(columns=[c for c in T if c.endswith("_m")]).to_csv("results/comparison_table.csv", index=False)
print(T.drop(columns=[c for c in T if c.endswith("_m")]).to_string(index=False))

# per-endpoint ROC-AUC heatmap-style table
pe = pd.DataFrame({n: np.nanmean(np.array([r[s]["roc"] for s in r], dtype=float), axis=0) for n, r in res.items()}, index=tasks[:K]).T
pe.round(3).to_csv("results/per_endpoint_roc.csv")

# bar chart
fig, ax = plt.subplots(figsize=(10, 4.5)); order = T.sort_values("ROC-AUC_m")
ax.barh(order["Model"], order["ROC-AUC_m"], color="#2980b9"); ax.set_xlim(0.6, order["ROC-AUC_m"].max() + 0.02)
ax.set_xlabel("mean ROC-AUC over 12 Tox21 endpoints (scaffold test, 5 seeds)"); plt.tight_layout()
plt.savefig("results/figures/model_comparison.png", dpi=150); plt.close()

# task-weight evolution
try:
    wl = json.load(open("results/task_weights.json"))["MTL_adaptive"]["0"]
    W = np.array(wl); plt.figure(figsize=(8, 4))
    for j in range(W.shape[1]): plt.plot(W[:, j], lw=0.8, alpha=0.7)
    plt.xlabel("epoch"); plt.ylabel("auxiliary task weight"); plt.title("Adaptive task weights (30 ToxCast auxiliary tasks)")
    plt.tight_layout(); plt.savefig("results/figures/task_weights.png", dpi=150); plt.close()
    final = W[-1]; print("aux weights at end: min %.2f median %.2f max %.2f; downweighted(<0.5): %d / %d" %
                         (final.min(), np.median(final), final.max(), (final < 0.5).sum(), len(final)))
except Exception as e: print("weights plot skipped", e)

# ------- calibration + uncertainty + applicability domain on the best seed-0 model
best = T.sort_values("ROC-AUC_m").iloc[-1]["Model"]; print("best model:", best)
pv = np.load(f"results/probs/{best}_s0_val.npy"); pt = np.load(f"results/probs/{best}_s0_test.npy")
vi, ti = D["split"]["val"], D["split"]["test"]

def ece(p, y, bins=10):
    e = 0
    for b in range(bins):
        m = (p >= b / bins) & (p < (b + 1) / bins + (b == bins - 1))
        if m.sum(): e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
sg = lambda z: 1 / (1 + np.exp(-z))
before, after = [], []
for t in range(K):
    mv, mt = D["mask"][vi, t] > 0, D["mask"][ti, t] > 0
    yv, yt = D["Y"][vi, t][mv], D["Y"][ti, t][mt]
    if len(set(yv)) < 2 or len(set(yt)) < 2: continue
    nll = lambda T_: -np.mean(yv * np.log(sg(lg(pv[mv, t]) / T_) + 1e-9) + (1 - yv) * np.log(1 - sg(lg(pv[mv, t]) / T_) + 1e-9))
    Tt = minimize_scalar(nll, bounds=(0.3, 20), method="bounded").x
    before.append(ece(pt[mt, t], yt)); after.append(ece(sg(lg(pt[mt, t]) / Tt), yt))
print(f"ECE before/after temperature scaling: {np.mean(before):.3f} -> {np.mean(after):.3f}  (note: class-weighted loss inflates raw probabilities)")

# applicability domain: max Tanimoto to training set vs accuracy
Xtr = D["X"][D["split"]["train"]].astype(np.float32); Xte = D["X"][ti].astype(np.float32)
inter = Xte @ Xtr.T; sim = (inter / (Xte.sum(1)[:, None] + Xtr.sum(1)[None] - inter + 1e-9)).max(1)
aucs = []
q = np.quantile(sim, [0, .25, .5, .75, 1.0]); labels = []
for a, b in zip(q[:-1], q[1:]):
    sel = (sim >= a) & (sim <= b); s = []
    for t in range(K):
        m = (D["mask"][ti, t] > 0) & sel; y = D["Y"][ti, t][m]
        if len(set(y)) > 1: s.append(roc_auc_score(y, pt[m, t]))
    aucs.append(np.mean(s)); labels.append(f"{a:.2f}-{b:.2f}")
plt.figure(figsize=(6, 4)); plt.bar(labels, aucs, color="#27ae60"); plt.ylim(0.5, 1)
plt.xlabel("max Tanimoto similarity to training set (quartiles)"); plt.ylabel("mean ROC-AUC")
plt.title("Applicability domain: accuracy vs. similarity"); plt.tight_layout()
plt.savefig("results/figures/applicability_domain.png", dpi=150); plt.close()
print("AD quartile AUCs:", dict(zip(labels, np.round(aucs, 3))))

# MC-dropout uncertainty vs accuracy (MTL_adaptive seed-0 checkpoint)
try:
    X = build_features(D, "morgan"); net = Net(2048, len(tasks)); net.load_state_dict(torch.load("models/MTL_adaptive_s0.pt"));
    mu, sd = predict_mc(net, X[ti]); u = sd[:, :K].mean(1); q = np.quantile(u, [0, .5, 1]); r = []
    for a, b in zip(q[:-1], q[1:]):
        sel = (u >= a) & (u <= b); s = []
        for t in range(K):
            m = (D["mask"][ti, t] > 0) & sel; y = D["Y"][ti, t][m]
            if len(set(y)) > 1: s.append(roc_auc_score(y, mu[m, t]))
        r.append(np.mean(s))
    print(f"MC-dropout: ROC-AUC on low-uncertainty half {r[0]:.3f} vs high-uncertainty half {r[1]:.3f}")
except Exception as e: print("MC skipped", e)

# task-affinity map: gradient cosine between all tasks at the trained MTL_conventional model
try:
    net = Net(2048, len(tasks)); net.load_state_dict(torch.load("models/MTL_conventional_s0.pt")); net.eval()
    X = torch.tensor(build_features(D, "morgan")); tri = np.array(D["split"]["train"])[:2000]
    Y, M = torch.tensor(D["Y"]), torch.tensor(D["mask"]); pw = torch.ones(len(tasks))
    lgt = net(X[tri]); tl = masked_task_losses(lgt, Y[tri], M[tri], pw, torch.ones(len(tri)))
    gs = []
    for j in range(len(tasks)):
        g = torch.autograd.grad(tl[j], list(net.trunk.parameters()), retain_graph=True)
        gs.append(torch.cat([x.flatten() for x in g]))
    G = torch.stack(gs); G = G / G.norm(dim=1, keepdim=True); A = (G @ G.T).numpy()
    plt.figure(figsize=(8, 7)); plt.imshow(A, cmap="RdBu_r", vmin=-1, vmax=1); plt.colorbar(label="gradient cosine")
    plt.axhline(11.5, color="k", lw=.5); plt.axvline(11.5, color="k", lw=.5)
    plt.title("Task-affinity map (Tox21 | ToxCast aux)"); plt.tight_layout(); plt.savefig("results/figures/task_affinity.png", dpi=150); plt.close()
    off = A[np.triu_indices(len(tasks), 1)]; print(f"task pairs with negative gradient cosine: {(off < 0).mean() * 100:.1f}% (mean cos {off.mean():.3f})")
    np.save("results/task_affinity.npy", A)
except Exception as e: print("affinity skipped", e)
