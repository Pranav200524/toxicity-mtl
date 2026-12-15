"""Person 1 figures: class imbalance, missing labels, scaffold sizes, task correlation."""
import sys, json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from collections import Counter
sys.path.insert(0, "src"); from mtl import load
D = load(); tasks = D["tasks"]["all"]; Y, M = D["Y"], D["mask"]; K = 12
import os; os.makedirs("results/figures", exist_ok=True)

pos = (Y * M).sum(0); lab = M.sum(0)
fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(tasks[:K], 100 * pos[:K] / lab[:K], color="#c0392b"); ax.set_ylabel("% active (positive)")
ax.set_title("Tox21 class imbalance per endpoint"); plt.xticks(rotation=60, ha="right"); plt.tight_layout()
plt.savefig("results/figures/class_imbalance.png", dpi=150); plt.close()

plt.figure(figsize=(10, 4)); sns.heatmap((1 - M[:400].T), cmap="Greys", cbar=False, yticklabels=[t[:18] for t in tasks])
plt.title("Missing-label pattern (black = missing, first 400 molecules)"); plt.tight_layout()
plt.savefig("results/figures/missing_labels.png", dpi=150); plt.close()

c = Counter(D["scaf"]); sizes = sorted(c.values(), reverse=True)
plt.figure(figsize=(6, 4)); plt.loglog(range(1, len(sizes) + 1), sizes, ".", color="#2c3e50")
plt.xlabel("scaffold rank"); plt.ylabel("molecules per scaffold"); plt.title(f"{len(sizes)} unique scaffolds")
plt.tight_layout(); plt.savefig("results/figures/scaffold_sizes.png", dpi=150); plt.close()

C = np.full((K, K), np.nan)
for i in range(K):
    for j in range(K):
        m = (M[:, i] > 0) & (M[:, j] > 0)
        if m.sum() > 20: C[i, j] = np.corrcoef(Y[m, i], Y[m, j])[0, 1]
plt.figure(figsize=(7, 6)); sns.heatmap(C, xticklabels=tasks[:K], yticklabels=tasks[:K], cmap="RdBu_r", center=0, annot=True, fmt=".2f", annot_kws={"size": 6})
plt.title("Tox21 label correlation between endpoints"); plt.tight_layout()
plt.savefig("results/figures/task_correlation.png", dpi=150); plt.close()
print("split sizes", {k: len(v) for k, v in D["split"].items()})
print("molecules", len(Y), "positives % (tox21):", np.round(100 * pos[:K] / lab[:K], 1).tolist())
