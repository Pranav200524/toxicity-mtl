# Pitch guide: module-by-module, with file locations

One-line pitch: *a toxicity predictor for 12 Tox21 assays, tested on molecules with unseen core structures (scaffold split), that says how far each prediction can be trusted, suggests structural edits that were validated on measured data, and is delivered as a web app.*

Order to speak in: problem -> data -> features -> models -> ensemble -> trust layer -> edit suggester -> clinical models -> web app -> results -> honest limits.

---

## Module 1: Data pipeline  (`src/preprocess.py`, `src/eda.py`)
- Inputs: `data/tox21.csv.gz` (12 assays), `data/toxcast_data.csv.gz` (ToxCast).
- RDKit standardisation: keep largest fragment, uncharge, canonical SMILES; unparsable molecules dropped.
- Duplicates: labels averaged per SMILES then rounded to 0/1.
- 30 ToxCast assays picked as auxiliary tasks (coverage > 50%, positive rate between 5% and 50%).
- Union of compounds, missing label = NaN, kept only molecules with at least one Tox21 label. Result: **7,611 molecules x 42 tasks**.
- `mask.npy` marks which labels exist (used in the masked loss).
- **Scaffold split 80/10/10**: Bemis-Murcko scaffolds (no chirality), groups sorted by size, largest groups go to train, remaining to val then test. Test scaffolds never appear in train.
- Outputs in `data/processed/`: `X.npy` (Morgan r=2, 2048 bits), `maccs.npy`, `desc.npy` (RDKit descriptors, clipped), `Y.npy`, `mask.npy`, `split.json`, `tasks.json`, `scaffolds.json`.
- EDA figures (class imbalance, missing labels, scaffold sizes): `results/figures/`.
- Extra scaled-up data attempt: `src/preprocess_big.py` (found only 83 extra unique molecules, so not used).

## Module 2: Feature extraction  (`src/mtl.py::build_features`, `featurize_rich`; `src/gnn.py::mol_graph`)
- "rich" tabular vector = Morgan + MACCS + RDKit descriptors. This alone gave about +0.07 ROC-AUC over Morgan only.
- Graph form for GNN: atom features (33 dims) and bond features (7 dims); `data/processed/graphs.pkl`.
- Test of other fingerprints (count, atom-pair, torsion, Avalon, MQN): no gain (`src/feat_test.py`).

## Module 3: Baselines and multi-task network  (`src/mtl.py`, `src/run_experiments.py`)
- `Net`: MLP trunk 1024 -> 512 (ReLU, dropout 0.3) and one linear output per task (separate heads).
- `masked_task_losses`: BCE per task, multiplied by class weight and sample weight, divided by the number of labelled entries, so missing labels do not contribute.
- `train(...)`: options `aux` (use ToxCast tasks), `adaptive` (the proposal's task weighting, step `eta`), `scaf_rw` (scaffold reweighting), `hier` (pathway head), `init` (pretrained trunk). Early stopping on validation ROC-AUC.
- `pretrain_trunk`: denoising autoencoder on ZINC250k fingerprints (`data/zinc250k.csv`) for pretraining experiments.
- `run_experiments.py`: RF, XGBoost, single-task NN, multi-task NN, adaptive weighting, 5 seeds. Results: `results/comparison_table.csv`, `results/per_endpoint_roc.csv`, `results/metrics.json`, `results/run.log`.
- `analyze.py`: tables, calibration, applicability domain, task-affinity map (`results/figures/task_affinity.png`, `results/task_affinity.npy`, `task_weights.png`).
- **Finding to state clearly:** adaptive weighting 0.669 vs conventional 0.668 (no gain). Negative transfer exists on Morgan inputs (-0.017 vs single-task) but only 0.6% of task pairs conflict (mean gradient cosine 0.41).

## Module 4: Graph network  (`src/gnn.py`)
- D-MPNN written from scratch in PyTorch (no library): directed bond messages, 3 steps, hidden 256, reverse-edge exclusion (`m = agg[S] - h[rev]`), atom readout, mean pooling, FFN 512 -> outputs.
- `collate` batches graphs into index tensors; `train_gnn` trains 40 epochs with patience 8.
- Variant with descriptors: pooled graph vector concatenated with the tabular descriptors (`d_feat`).
- Scores: D-MPNN 0.781, D-MPNN + descriptors 0.784.

## Module 5: Ensemble  (`src/ensemble.py`, `src/final2.py`, `src/summarize2.py`)
- Members (`NAMES`): XGB, RF, NN_single, MTL, GNN, GNN+feat. XGB and RF are one model per assay (12 each: `models/ens/xgb_*.json`, `rf_*.joblib`); networks in `NN_single.pt`, `MTL.pt`, `GNN.pt`, `GNN+feat.pt`.
- Combination: logit of each model, standardised with that model's validation mean/std (`models/ens/meta.json`), uniform average, sigmoid.
- `final2.py` runs 3 scaffold splits x 3 seeds and compares ensemble variants; `summarize2.py` does paired Wilcoxon and t-tests. Output: `results/final2_summary.txt`, `final2_metrics.json`.
- Result: **0.810 +/- 0.017**, beats best single model (RF 0.791) in 9/9 runs, p = 0.004. Stacking 0.0076 worse; gating/weighting no gain.
- Distilled student MLP (3.0M params): 0.788, 9.7 ms per 1,000 molecules.
- Extra experiments that did not help: `src/improve.py`, `improve3.py`, `pretrained.py` (ChemBERTa), logs in `results/`.

## Module 6: Trust layer  (`src/ensemble.py::Ensemble.predict`, `build`; `src/trust_eval.py`, `trust_eval2.py`)
- **Mondrian conformal prediction**: calibrated per task and per class on validation scaffolds, alpha = 0.2 (target coverage 80%); quantiles stored as `q` in `meta.json`. Output label: TOXIC / non-toxic / UNCERTAIN.
- **Applicability domain**: max Tanimoto similarity to training molecules (`sim`), flag below 0.5.
- **Confidence selection**: cutoffs in `results/confidence_cutoffs.json`; keep top 30% confident per endpoint: 0.810 -> 0.863.
- Measured: coverage 0.79, 86% single-label (ROC-AUC 0.82), uncertain 14% (ROC-AUC 0.53). Model disagreement tested and rejected (worse in 0/9 runs). Results: `results/trust_eval2.json`.

## Module 7: Edit suggester  (`src/suggest.py`, `src/validate_rules.py`, `src/validate_rules2.py`)
- 13 reaction-SMARTS rules (`RULES`), applied with RDKit `RunReactants`.
- Rule filter: matched molecular pairs in Tox21 (`results/rule_validation.json`): at least 20 pairs, mean change < 0, p < 0.05. Rejected: aryl H -> OH (+0.120), nitro -> NH2 (+0.063).
- Second check on Ames pairs (`rule_validation2.json`) gives the "confirmed" badge (`confirmed()`): nitro -> H, aryl NH2 -> H, NH2 -> acetamide, alkyl halide -> H.
- `suggest()`: product must keep Tanimoto >= 0.4, is re-scored by the ensemble, ranked by change in mean risk.

## Module 8: Clinical-facing models  (`src/clinical.py`, `clinical_lib.py`, `clinical_tiers.py`, `external_clintox.py`)
- Ames (7,255 molecules) and ClinTox (1,461) from `data/clinical/`, `data/clintox.csv.gz`; models saved in `models/clinical/ames.joblib`, `clintox.joblib`.
- Scaffold-grouped 5-fold CV x 3: ClinTox 0.905, Ames 0.849. Adding Tox21 scores: not significant (p 0.11, 0.14), so structure only.
- Tiers (low / medium / high) with measured toxic rates: ClinTox 0.5% / 4% / 24%, Ames 21% / 67% / 90%.
- `external_clintox.py`: Tox21 ensemble applied to ClinTox directly, 0.667 (weak transfer).
- hERG and DILI dropped: no dataset whose labels passed spot checks.

## Module 9: Web application  (`server.py`, `frontend/src/`, `app.py`)
- Back end `server.py` (FastAPI): `POST /api/predict` (full analysis), `POST /api/batch` (up to 500 SMILES), `GET /api/selftest`, `/api/trust`, `/api/benchmark`, `/api/clinical`, `/api/examples`. Model loaded once, calls guarded by a lock. Also: alerts (Brenk/PAINS), nearest neighbours, drug-likeness (QED, Lipinski, SA), GO / CAUTION / STOP verdict (`verdict()`).
- Front end (React + Vite): `Analyze.jsx`, `Batch.jsx`, `Validate.jsx`, `About.jsx`, built to `frontend/dist`.
- Older Streamlit version: `app.py`.
- Run: `python server.py` then open http://127.0.0.1:8000.

---

## Numbers to remember
| Item | Value |
|---|---|
| Molecules / tasks | 7,611 / 42 (12 Tox21 + 30 ToxCast) |
| Split | scaffold, 80/10/10 |
| Proposal baseline (RF, split 0) | 0.689 |
| Best single model (RF, 9 runs) | 0.791 |
| Ensemble (9 runs) | 0.810 (split 0 alone: 0.786). Compare 0.689 only with the split-0 figure |
| Deployed ensemble, held-out 762 molecules | 0.787 (CI 0.759-0.814) |
| Top-30% confident | 0.863 |
| GROVER (published) | 0.819 base / 0.831 large (comparable, not better) |

## Questions you will probably get
- **Why did adaptive weighting fail?** Little gradient conflict between tasks (0.6% of pairs), so nothing to fix; richer features also removed the benefit of auxiliary tasks.
- **Why scaffold split?** Random splits leak near-identical molecules and overstate accuracy.
- **Is it better than GROVER?** No. Comparable, and splits differ. They use large-scale pretraining.
- **Why average in logit space?** Models output probabilities on different scales; standardising logits makes the average fair.
- **Is the edit suggestion a proven way to detoxify?** No. It is a model prediction backed by observational matched pairs.
- **What is not done?** hERG/liver endpoints, prospective lab testing, load testing, full-ensemble speed benchmark.

---

# Efficiency: how good is the solution, and what the implementation does

## What the system does end to end (say this as the walkthrough)
1. User pastes a SMILES (or uploads a CSV of up to 500).
2. RDKit parses and standardises it; invalid input returns a clear error (HTTP 422).
3. Features are built: Morgan + MACCS + descriptors, and the molecular graph.
4. Six models score all 12 Tox21 assays; scores are standardised and averaged into one probability per assay.
5. Conformal calibration turns each probability into TOXIC / non-toxic / UNCERTAIN.
6. Similarity to the training set is computed; low similarity raises an "outside applicability domain" warning.
7. Ames and ClinTox models give clinical-facing risk tiers with measured toxic rates.
8. Edit rules generate modified molecules, each re-scored by the ensemble, ranked by change in risk, with warnings when an edit lowers one risk but raises another.
9. Structural alerts (Brenk/PAINS), 5 nearest known compounds, drug-likeness (QED, Lipinski, SA) and a GO / CAUTION / STOP verdict are added.
10. The React interface shows everything; the Validate tab re-runs the held-out test with confidence intervals.

## Accuracy efficiency (measured)
| Claim | Evidence |
|---|---|
| +0.10 ROC-AUC on split 0 (RF 0.689 -> ensemble 0.786); 9-run ensemble mean 0.810 vs best single model 0.791 | `results/comparison_table.csv`, `results/final2_summary.txt` |
| Ensemble beats best single model in 9/9 runs | Wilcoxon p = 0.004 |
| Most of the gain is cheap: richer features (+0.07), then averaging (+0.02) | ablations in `results/` |
| Confidence filter: keep 30% most confident -> 0.863 | `results/trust_eval2.json` |
| Conformal coverage 0.79 vs target 0.80 | same file |
| Similarity matters: ROC-AUC 0.74-0.77 (low) to 0.83-0.84 (high similarity) | `results/final2_summary.txt` |
| Edit rules checked on measured pairs; 2 plausible rules rejected | `results/rule_validation*.json` |

## Speed and size (measured today on the project machine: Apple M1, 8 cores, 8 GB RAM, CPU only)
| Item | Value |
|---|---|
| Ensemble load time | about 6 s (once, at server start) |
| Full 6-model ensemble inference | **about 186 ms per molecule, about 5 molecules/s** (50 molecules in 9.3 s, single thread) |
| Distilled student MLP (one model) | 9.7 ms per 1,000 molecules (0.788 ROC-AUC, only 0.022 below the ensemble) |
| Ensemble model files | 92 MB |
| Clinical model files | 19 MB |
| Processed data | 269 MB |
| GPU needed | No |

How to present speed: the full ensemble is slower because it runs 12 XGBoost + 12 random forests + 4 networks per molecule, and feature building is per molecule. Two options already exist: the distilled student for bulk screening, and batch mode (cap of 500 per request). A single Analyze call also scores up to 60 edited molecules for suggestions, so it takes longer than one prediction; that full-page latency was **not** measured, so do not quote a number for it.

## Why the design is efficient
- **No GPU or pretraining**: everything trains and runs on a laptop CPU.
- **Cheap features carry most of the gain**: no extra data needed to get +0.07.
- **Models loaded once**, guarded by a lock, instead of per request.
- **Distillation** gives a 1-model path with near-ensemble accuracy for large libraries.
- **Selective prediction** saves lab effort: act on the confident 30% (0.863) and send the rest to testing.
- **Rule validation avoids wasted chemistry**: only edits with measured evidence are suggested.

## Be careful with these claims
- Not measured: full-page Analyze latency, behaviour with many simultaneous users, GPU speed.
- Accuracy is comparable to pretrained models (GROVER 0.819-0.831), not better.
- Test numbers come from held-out scaffolds of Tox21; they are not lab validation.
