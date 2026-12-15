# Quick start (no training needed)
```bash
git clone https://github.com/Pranav200524/toxicity-mtl && cd toxicity-mtl
python -m venv .venv && source .venv/bin/activate
pip install rdkit numpy pandas scikit-learn xgboost torch fastapi "uvicorn[standard]" streamlit
./scripts/download_models.sh          # fetches trained models + processed data (~90 MB) from the GitHub release
(cd frontend && npm install && npm run build)
python server.py                      # open http://127.0.0.1:8000
```
Retraining from scratch instead: `python src/preprocess.py` (downloads data) then `python src/ensemble.py`.

# Multi-Task Learning for Chemical Toxicity Prediction (22CS811)

Run order (from this folder, using `.venv/bin/python`):
1. `src/preprocess.py`: standardize SMILES, merge Tox21 + 30 ToxCast aux assays, scaffold split, features
2. `src/eda.py`: EDA figures in `results/figures/`
3. `src/run_experiments.py`: all baselines, ablations and extensions, 5 seeds, same split
4. `src/analyze.py`: tables, plots, calibration, applicability domain, uncertainty, task-affinity map
5. `.venv/bin/streamlit run app.py`: prediction interface

Files: `src/mtl.py` is the core library (model, masked class-weighted loss, adaptive task weighting, the four extensions).

## Results (mean ROC-AUC over 12 Tox21 endpoints, scaffold test set, 5 seeds)
See `results/comparison_table.csv` and `results/per_endpoint_roc.csv`.

| Model | ROC-AUC |
|---|---|
| Random Forest | 0.689 |
| XGBoost | 0.710 |
| NN Tox21-only (Morgan) | 0.685 |
| Conventional MTL (Morgan) | 0.668 |
| Adaptive MTL (Morgan) | 0.669 |
| Adaptive + Pretrained | 0.678 |
| Conventional MTL (rich features) | 0.751 |
| Adaptive + rich features | 0.748 |
| Full (adaptive + scaffold RW + hierarchy + rich) | 0.747 |
| NN Tox21-only (rich features, tuning script) | 0.755 |

## Honest findings
- Richer inputs (Morgan + MACCS + RDKit descriptors) give the large gain (about +0.07 ROC-AUC).
- ToxCast auxiliary tasks did not help: conventional MTL < Tox21-only NN, so negative transfer is real on Morgan inputs.
- Adaptive task weighting did not beat conventional MTL. Task gradients are mostly aligned (only 0.6% of task pairs have negative cosine), so there is little negative transfer for it to remove.
- Pretraining on ZINC gives a small gain for Morgan inputs (0.668 to 0.678). Scaffold reweighting and the hierarchy head give no clear ROC-AUC gain.
- Applicability domain works: ROC-AUC rises with similarity to the training set (0.70 to 0.80). MC-dropout uncertainty separates reliable from unreliable predictions (0.685 vs 0.638).
- Probabilities are inflated by class-weighted loss, so per-endpoint thresholds are tuned on validation.

## Final method: Generalization-Aware Ensemble (GAE), `src/final_method.py`
Per endpoint, blend XGBoost, RF, Tox21-only NN, conventional MTL and adaptive MTL (rich features except the last) using
standardized logits with weights = softmax(scaffold-validation ROC-AUC / 0.02). Tested on 3 different scaffold splits x 3 seeds
(split 0 = original; splits 1 and 2 = randomized balanced scaffold splits). Raw output: `results/final.log`, `results/final_metrics.json`.

| Model (avg of 3 splits) | ROC-AUC | PR-AUC | Bal.Acc |
|---|---|---|---|
| XGBoost (rich) | 0.778 | 0.405 | 0.699 |
| NN Tox21-only (rich) | 0.784 | 0.379 | 0.701 |
| Conventional MTL (rich) | 0.789 | 0.384 | 0.703 |
| Random Forest (rich) | 0.791 | 0.415 | 0.715 |
| Uniform ensemble | 0.801 | 0.430 | 0.716 |
| **GAE** | **0.804** | 0.423 | 0.716 |

GAE beats the best single model on ROC-AUC on every split (+0.009 to +0.013). GAE vs. a uniform average differs by only
+0.003, which is within noise, so most of the gain comes from ensembling diverse models. On split 0, RF on Morgan (proposal baseline)
scored 0.689, versus 0.773 for GAE.

## Round 2: graph networks, similarity-gated ensemble, conformal (src/final2.py, src/summarize2.py)
Full output: results/final2_summary.txt. 9 runs = 3 scaffold splits x 3 seeds.
```
model                        ROC-AUC        PR-AUC   F1    BalAcc   (mean over 9 runs: 3 splits x 3 seeds)
XGB                          0.778±0.019  0.405  0.355  0.699
GNN                          0.781±0.019  0.354  0.332  0.698
GNN+feat                     0.784±0.024  0.369  0.343  0.707
NN_single                    0.784±0.020  0.379  0.336  0.701
Distilled student (1 MLP)    0.788±0.027  0.369  0.333  0.704
MTL                          0.789±0.025  0.384  0.340  0.703
RF                           0.791±0.020  0.415  0.360  0.715
GAE                          0.808±0.020  0.421  0.367  0.723
SG-CE (similarity-gated)     0.809±0.019  0.424  0.362  0.721
Uniform_ensemble             0.810±0.017  0.428  0.359  0.721

Paired tests on ROC-AUC across runs (positive diff = first better):
best single model: RF
  Uniform_ensemble             vs RF           diff +0.0182  wins 9/9  Wilcoxon p=0.0039  paired-t p=0.0000
  GAE                          vs RF           diff +0.0170  wins 9/9  Wilcoxon p=0.0039  paired-t p=0.0000
  SG-CE (similarity-gated)     vs RF           diff +0.0175  wins 9/9  Wilcoxon p=0.0039  paired-t p=0.0000
  SG-CE (similarity-gated)     vs GAE          diff +0.0004  wins 3/9  Wilcoxon p=1.0000  paired-t p=0.4190
  GAE                          vs Uniform_ensemble diff -0.0012  wins 4/9  Wilcoxon p=0.4961  paired-t p=0.3953
  Uniform_ensemble             vs GNN          diff +0.0289  wins 9/9  Wilcoxon p=0.0039  paired-t p=0.0000
  MTL                          vs NN_single    diff +0.0050  wins 6/9  Wilcoxon p=0.3594  paired-t p=0.2589
  Distilled student (1 MLP)    vs RF           diff -0.0033  wins 5/9  Wilcoxon p=0.6523  paired-t p=0.2840

ROC-AUC by similarity-to-training tercile (low/mid/high), mean over runs:
  RF                           [0.741 0.776 0.831]
  GNN                          [0.726 0.769 0.817]
  GAE                          [0.767 0.795 0.842]
  SG-CE (similarity-gated)     [0.767 0.792 0.844]

Conformal prediction (alpha=0.2, target coverage 0.80), mean over runs:
  GAE                        {'coverage': 0.79, 'single': 0.862, 'both': 0.133, 'empty': 0.005, 'bacc_single': 0.759, 'roc_single': 0.824, 'roc_uncertain': 0.532}
  SG-CE (similarity-gated)   {'coverage': 0.79, 'single': 0.861, 'both': 0.134, 'empty': 0.005, 'bacc_single': 0.76, 'roc_single': 0.825, 'roc_uncertain': 0.548}

Efficiency: {'student_ms_per_1k': 9.742934559899679, 'student_params': 3022348, 'gnn_params': 303146}
```

## Round 3: improvement attempts and the deployed system
Improvement attempts on the 6-model uniform ensemble (9 runs, `src/improve.py`, `src/feat_test.py`; output `results/improve.log`):
| Variant | ROC-AUC | vs. uniform-6 |
|---|---|---|
| Uniform (6 models) | 0.8095 | baseline |
| + Tanimoto-kernel SVM (7) | 0.8106 | +0.0010 (p=0.027) |
| + SVM + ExtraTrees (8) | 0.8107 | +0.0012 (n.s.) |
| Greedy selection on validation | 0.8112 | +0.0017 (n.s.) |
| Seed-bagged uniform (6) | 0.8112 | +0.0017 (n.s.) |
| Stacking (logistic regression on validation) | 0.8019 | -0.0076 (worse, p=0.004) |
| Extra features (count FPs, atom pairs, Avalon, MQN) | no gain | within noise |
The ensemble has plateaued near 0.81; none of these is a meaningful improvement. Stacking hurts because the validation set is too small.

Deployed system: `src/ensemble.py` (build with `.venv/bin/python src/ensemble.py`, 6 models + conformal) and `app.py`.
Run the app: `.venv/bin/streamlit run app.py`. Note: xgboost must be imported before torch (macOS OpenMP conflict).

## Round 4: pretrained embeddings (ChemBERTa-77M-MTR), `src/pretrained.py`, `results/pretrained.log`
Embeddings alone: 0.755 ROC-AUC; fingerprints+descriptors+embedding MTL: 0.792; adding all embedding models to the 6-model ensemble: 0.8088 vs 0.8095 (no gain, p=0.30).
Negative result: this small pretrained model (3M parameters) adds no information beyond the existing features.

## Round 5 – more labelled data (negative / no-op result)
Downloaded the full Tox21 challenge set (11,761 structures, `data/extra/`, script `src/preprocess_big.py`).
After standardisation and de-duplication it contains only **7,694 unique molecules vs 7,611 currently (+83, +1%)**:
MoleculeNet Tox21 is already derived from this library, and the extra rows are repeat samples of the same compounds.
So the Tox21 library itself has no meaningful extra labelled data; ToxCast is already used as the auxiliary source.
Re-running the ensemble on +1% data was not done because no measurable change is expected.

## Round 6 – external validation on ClinTox (`src/external_clintox.py`, `results/external_clintox.json`)
1,480 molecules, 112 with clinical-trial toxicity (CT_TOX). Metric: ROC-AUC (scaffold-grouped 5-fold CV for trained models).
| Method | ROC-AUC |
|---|---|
| Tox21 ensemble, zero-shot (mean of 12 endpoint scores) | 0.667 (PR-AUC 0.134, base rate 0.076) |
| Zero-shot, max of 12 scores | 0.644 |
| Logistic regression on the 12 ensemble scores | 0.732 ± 0.050 |
| RF on Morgan fingerprints | 0.836 ± 0.017 |
| RF on Morgan + 12 ensemble scores | 0.842 ± 0.044 (not clearly better than RF alone) |
Caveats: some ClinTox molecules also occur in Tox21 (mean max-similarity 0.63), so zero-shot numbers are, if anything, optimistic. hERG was not run.
Conclusion: Tox21 predictions carry weak but real signal for clinical toxicity (0.67 vs 0.5), but do not transfer enough to beat a model trained directly on the target data.

## Round 7 – ToxCast cascade (`src/improve3.py`, `results/improve3.log`)
New untried method: out-of-fold predictions of the 30 ToxCast assays are added as features to a per-endpoint XGBoost ("assay-informed" cascade).
Alone: 0.792 ROC-AUC vs plain XGB 0.778 (+0.014, best single tree model, ties RF 0.791). Added to the 6-model ensemble: 0.8095 -> 0.8109 (+0.0014, wins 6/9, Wilcoxon p=0.055, not significant).

## Round 8 – "Make it less toxic" edit suggester with experimental rule validation (new feature)
Files: `src/suggest.py`, `src/validate_rules.py`, `results/rule_validation.json`, section added to `app.py`; literature check in `results/novelty_survey.md`.
Method: 13 candidate edit rules (SMARTS). Each rule was applied to all 7,611 Tox21 molecules; where the product also exists in Tox21 we get an experimental matched pair and compare measured active fraction (Wilcoxon).
Result: 7 rules lower measured toxicity (e.g. aryl NH2 -> H: 162 pairs, -0.099, p=5e-10; aryl NH2 -> acetamide: 22 pairs, 73% less toxic; nitro -> H: 143 pairs, -0.043, p=4e-5; aryl halide -> H: 318 pairs, p=8e-5).
Two intuitive rules RAISE measured toxicity (aryl H -> OH: 315 pairs, +0.120, p=3e-24; nitro -> NH2: +0.063, p=0.01) and were removed; others were inconclusive. Only validated rules are used.
The app ranks single-edit analogues (Tanimoto >= 0.4) by the ensemble's predicted mean risk and shows each rule's measured evidence. Suggestions are model predictions, not lab results; matched pairs are observational (confounded by assay and compound mix).

## Web app (React + FastAPI)
- Backend `server.py` (FastAPI): `/api/predict`, `/api/batch`, `/api/selftest` (held-out test molecules + trust curve), `/api/benchmark`, `/api/examples`.
- Frontend `frontend/` (React 18 + Vite): tabs Analyze, Batch screen (paste/CSV upload/CSV download), Validate (self-test), Benchmarks.
- Run: `cd frontend && npm install && npm run build` (once), then `.venv/bin/python server.py` -> http://127.0.0.1:8000
- Dev mode with hot reload: run `server.py`, then `cd frontend && npm run dev` (proxies /api to port 8000).
- Old Streamlit app (`app.py`) still works.

## Round 9 – reliability signal and validation made rigorous (`src/trust_eval.py`, `src/trust_eval2.py`)
- Tested 4 reliability signals on 9 runs. Model disagreement is NOT useful (keeping the most-agreeing molecules lowers AUC, 0 of 9 wins).
  Ensemble confidence (|standardised logit| of the ensemble score) is: per-endpoint, keeping the top 30% most confident predictions raises mean ROC-AUC 0.810 -> 0.863 and the top 20% raises balanced accuracy 0.720 -> 0.804; 9/9 runs.
  Gain depends on the split: +0.01 AUC on split 0 (hardest), +0.07 to +0.08 on splits 1-2.
- App: each endpoint now carries a high/medium/low confidence tier (cut-offs at the 70th/50th percentile of |z| on the test set, `results/confidence_cutoffs.json`).
- Validate tab: 9-run evidence curves + full 762-molecule test with 95% bootstrap CIs (`results/selftest_full.json`): deployed ensemble ROC-AUC 0.787 (CI 0.759-0.814); top-30% confident 0.801 (CI 0.764-0.827), i.e. the gain on this single split is within sampling noise.
