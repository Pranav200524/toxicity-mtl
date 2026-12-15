import json, numpy as np
from scipy.stats import wilcoxon, ttest_rel
J = json.load(open("results/final2_metrics.json")); out, timing = J["out"], J["timing"]
models = [m for m in out["split0"] if not m.startswith("_")]
def runs(m, k="roc"): return np.array([r[k] for s in sorted(out) for r in out[s][m]])
print(f"{'model':28s} ROC-AUC        PR-AUC   F1    BalAcc   (mean over {len(runs(models[0]))} runs: 3 splits x 3 seeds)")
for m in sorted(models, key=lambda m: runs(m).mean()):
    print(f"{m:28s} {runs(m).mean():.3f}±{runs(m).std():.3f}  {runs(m,'pr').mean():.3f}  {runs(m,'f1').mean():.3f}  {runs(m,'bacc').mean():.3f}")
print("\nPaired tests on ROC-AUC across runs (positive diff = first better):")
best_single = max(["XGB", "RF", "NN_single", "MTL", "GNN", "GNN+feat"], key=lambda m: runs(m).mean()); print("best single model:", best_single)
for a, b in [("Uniform_ensemble", best_single), ("GAE", best_single), ("SG-CE (similarity-gated)", best_single), ("SG-CE (similarity-gated)", "GAE"),
             ("GAE", "Uniform_ensemble"), ("Uniform_ensemble", "GNN"), ("MTL", "NN_single"), ("Distilled student (1 MLP)", best_single)]:
    d = runs(a) - runs(b); p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    print(f"  {a:28s} vs {b:12s} diff {d.mean():+.4f}  wins {np.sum(d > 0)}/{len(d)}  Wilcoxon p={p:.4f}  paired-t p={ttest_rel(runs(a), runs(b)).pvalue:.4f}")
print("\nROC-AUC by similarity-to-training tercile (low/mid/high), mean over runs:")
for n in ["RF", "GNN", "GAE", "SG-CE (similarity-gated)"]:
    print(f"  {n:28s}", np.round(np.mean([r[n] for s in out for r in out[s]["_binauc"]], axis=0), 3))
print(f"\nConformal prediction (alpha=0.2, target coverage 0.80), mean over runs:")
for n in ["GAE", "SG-CE (similarity-gated)"]:
    cs = [r[n] for s in out for r in out[s]["_conformal"]]
    print(f"  {n:26s}", {k: round(float(np.mean([c[k] for c in cs])), 3) for k in cs[0]})
print("\nEfficiency:", timing)
