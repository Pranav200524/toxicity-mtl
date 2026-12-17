# Models: who explains what, how each was trained, and why

The system uses **six prediction models** that are averaged into one ensemble, plus the confidence layer and two clinical-facing models. The work is split into four parts, one per team member, so each person can explain their part end to end. All numbers below come from the result files in `results/` and the code in `src/`.

| Part | Presenter | Models and components | Main files |
|---|---|---|---|
| 1 | Member 1 | Tree models: XGBoost, random forest (and the rejected ToxCast-cascade model) | `src/ensemble.py`, `src/final2.py`, `src/improve3.py` |
| 2 | Member 2 | Neural networks: single-task NN, multi-task NN, adaptive task weighting, distilled student | `src/mtl.py`, `src/run_experiments.py`, `src/tune_adaptive.py`, `src/final2.py` |
| 3 | Member 3 | Graph networks: D-MPNN and D-MPNN with descriptors | `src/gnn.py` |
| 4 | Member 4 | Ensemble, conformal prediction, edit suggester, Ames and ClinTox models | `src/ensemble.py`, `src/suggest.py`, `src/clinical.py`, `src/clinical_tiers.py` |

(Put the real names against Member 1 to 4 yourselves; the split is by topic, not by who typed which file.)

---

## Shared setup (everyone should know this)

**Data.** 7,611 molecules, 42 tasks: the 12 Tox21 assays (the ones we predict) plus 30 ToxCast assays used as extra training signal for the multi-task models. Split by Bemis-Murcko scaffold, 80/10/10: **6,088 train, 761 validation, 762 test**. Test scaffolds never appear in training (checked: 0 shared). Code: `src/preprocess.py`.

**Missing labels.** Most molecules were not tested in every assay. A mask (`mask.npy`) records which labels exist, and every model ignores the missing ones.

**Class imbalance.** Only 3% to 16% of molecules are active in each Tox21 assay (for example PPAR-gamma 2.9%, SR-ARE 16%). Every model compensates: trees use `scale_pos_weight` or `balanced_subsample`; neural networks use a positive-class weight of (negatives / positives), clipped to the range 1 to 50.

**Input features ("rich" = 2,432 numbers per molecule):** 2,048 Morgan fingerprint bits (radius 2) + 167 MACCS keys + 217 RDKit descriptors (log-scaled and standardised with training-set statistics, clipped to ±5). Graph models use the molecule graph instead (33 atom features, 7 bond features).

**Metric used throughout:** ROC-AUC averaged over the 12 Tox21 assays (1.0 perfect, 0.5 coin flip), measured on the held-out scaffold test set. Final numbers are the mean of **9 runs = 3 different scaffold splits x 3 random seeds** (`src/final2.py`). Also reported: PR-AUC, F1 and balanced accuracy.

**Where the models were trained.** On the project laptop (CPU only, Apple M1). The runs happened on 14 and 15 December 2026 (see the log timestamps in `results/`). Per-model training durations were not recorded, so we make no claim about them.

**Summary table (mean of 9 runs, from `results/final2_summary.txt`)**

| Model | ROC-AUC | PR-AUC | F1 | Balanced acc. |
|---|---|---|---|---|
| XGBoost | 0.778 ± 0.019 | 0.405 | 0.355 | 0.699 |
| D-MPNN | 0.781 ± 0.019 | 0.354 | 0.332 | 0.698 |
| D-MPNN + descriptors | 0.784 ± 0.024 | 0.369 | 0.343 | 0.707 |
| Single-task NN | 0.784 ± 0.020 | 0.379 | 0.336 | 0.701 |
| Distilled student (1 MLP) | 0.788 ± 0.027 | 0.369 | 0.333 | 0.704 |
| Multi-task NN | 0.789 ± 0.025 | 0.384 | 0.340 | 0.703 |
| Random forest | 0.791 ± 0.020 | 0.415 | 0.360 | 0.715 |
| **6-model ensemble (deployed)** | **0.810 ± 0.017** | **0.428** | 0.359 | 0.721 |

---

## Part 1: Tree models (XGBoost and random forest)

**What they are.** One classifier per Tox21 assay (12 each), trained only on molecules that have a label for that assay. Saved as `models/ens/xgb_0..11.json` and `rf_0..11.joblib`.

**How they were trained** (`src/ensemble.py::build`, `src/final2.py::base_models`)
- Input: the 2,432-number rich feature vector.
- Run for 3 scaffold splits x 3 seeds, results cached in `results/cache/`.

**Hyperparameters**

| | XGBoost | Random forest |
|---|---|---|
| Trees | 300 (`n_estimators`) | 300 |
| Depth | 5 (`max_depth`) | unlimited (default) |
| Learning rate | 0.05 | not applicable |
| Row sampling | 0.8 (`subsample`) | bootstrap (default) |
| Column sampling | 0.3 (`colsample_bytree`) | square-root rule (default) |
| Imbalance handling | `scale_pos_weight` = negatives / positives per assay | `class_weight="balanced_subsample"` |
| Leaf size | default | `min_samples_leaf=1` |

**Why these choices.**
- *Why trees at all:* with only about 6,000 training molecules and 2,400 features, tree ensembles are strong and need no GPU. In our runs the random forest was the **best single model (0.791)**, better than the graph and neural models.
- *Low column sampling (0.3) in XGBoost* stops it from fixating on the 2,048 sparse fingerprint bits and reduces overfitting.
- *Class-balanced weighting* because actives are rare; without it the trees would predict "non-toxic" for everything.
- *Honest note:* the tree hyperparameters are standard settings, no grid search was logged for them. Do not claim they were tuned.

**Why they were chosen over other options**
- SVM and ExtraTrees were tested as extra members: gain only +0.001 to +0.002, mostly not significant (`results/improve.log`), so not added.
- A **ToxCast-cascade XGBoost** (`src/improve3.py`: 80 trees, depth 4, learning rate 0.1, using out-of-fold predictions on the 30 ToxCast assays as extra features) scored 0.792 alone, the best single tree model, but added only +0.0014 to the ensemble (p = 0.055, better in 6 of 9 runs). Not significant, so it is not deployed.

**How well they performed.** Random forest 0.791, XGBoost 0.778 (9-run mean). On Morgan fingerprints only (the original proposal setting, split 0) they scored 0.689 and 0.710. Richer features lifted them to the high 0.70s.

**Efficiency steps.** One small model per assay keeps each fast and independent; `n_jobs=1` at inference avoids thread clashes with PyTorch; models are loaded once when the server starts; XGBoost models are stored as compact JSON, random forests compressed (`compress=3`).

---

## Part 2: Neural networks (single-task, multi-task, adaptive weighting, distilled student)

**Architecture** (`src/mtl.py::Net`): input 2,432 -> Linear 1024 -> ReLU -> Dropout 0.3 -> Linear 512 -> ReLU -> Dropout 0.3 -> one output unit per task. About 3.02 million parameters.
- **Single-task NN:** 12 outputs (Tox21 only) -> `models/ens/NN_single.pt`.
- **Multi-task NN (MTL):** 42 outputs (Tox21 + 30 ToxCast) -> `models/ens/MTL.pt`. The shared layers learn from all assays at once.

**Training** (`mtl.train`): AdamW optimiser, learning rate 1e-3, weight decay 1e-5, batch size 128, up to 60 epochs, **early stopping** with patience 12 on validation ROC-AUC (the best epoch's weights are restored). Loss = masked, class-weighted binary cross-entropy per task (`masked_task_losses`): missing labels contribute nothing, rare actives get weight up to 50.

**The project's original idea: adaptive task weighting.** After each epoch the code compares, on the shared layers, the gradient of every auxiliary ToxCast task with the gradient of the Tox21 loss measured on validation scaffolds (cosine similarity, smoothed with factor 0.7/0.3). Tasks that point the same way get a larger weight (`weight x exp(eta x cosine)`, eta = 5.0 by default, clipped to 0 to 2). The tuning scripts `src/tune_adaptive.py` and `src/tune2.py` tried eta between 0.5 and 5, weight floors 0.1 to 0.3, warm-up 5 to 10 epochs, and learning rate 3e-4 against 1e-3.
- **Result: no gain.** Morgan features, split 0: conventional multi-task 0.668 vs adaptive 0.669. Only 0.6% of task pairs have conflicting gradients (mean cosine 0.41), so there is little conflict to fix. Variants also failed: scaffold reweighting 0.665, pathway hierarchy head 0.664, autoencoder pretraining 0.678 (all with Morgan features). Reported openly as a negative result.
- With rich features the multi-task network (0.751 conventional, 0.748 adaptive, split 0) was no better than the single-task one, so auxiliary assays did not help.

**Why these choices.** A 2-hidden-layer MLP with dropout is the simplest network that handles 2,432 inputs; dropout 0.3 fights overfitting on about 6,000 molecules; early stopping on validation scaffolds picks the epoch that generalises best to new structures. We kept both NN variants in the ensemble because they make different mistakes from the trees, which is what an ensemble needs.

**How well they performed.** Single-task 0.784, multi-task 0.789 (9-run mean). The multi-task model is not significantly better than single-task (+0.005, 6 of 9 runs, p = 0.36).

**Distilled student** (`src/final2.py`): one MLP of the same shape trained to imitate the average of four teachers (XGBoost, RF, single-task NN, multi-task NN) on **12,000 unlabelled ZINC molecules** (`data/zinc250k.csv`) with soft targets: 25 epochs, AdamW lr 1e-3, batch 256, binary cross-entropy on the teachers' probabilities. Result: **0.788 ROC-AUC (only 0.022 below the ensemble) at 9.7 ms per 1,000 molecules** for the model itself. Use it for scanning big libraries. It is not part of the deployed ensemble.

**Other things tried and rejected:** ChemBERTa-77M embeddings (about 3M parameters): 0.755 alone, ensemble 0.8095 -> 0.8088 (p = 0.30); extra fingerprints (count, atom-pair, torsion, Avalon, MQN): no gain.

**Efficiency steps.** Masked loss avoids imputing labels; weight clamping stops extreme class weights from destabilising training; early stopping saves epochs; features are precomputed and stored as arrays; `torch.set_num_threads(1)` at inference; distillation gives a 1-model fast path.

---

## Part 3: Graph networks (D-MPNN)

**What it is** (`src/gnn.py`). A directed message-passing network written from scratch in PyTorch (following the D-MPNN idea of Yang et al., 2019). Each directed bond carries a message; atoms collect incoming messages; the molecule vector is the mean of its atom vectors; a small network turns it into 42 outputs.

**Architecture:** atom features 33, bond features 7, hidden size 256, **3 message-passing steps**, dropout 0.2 inside the message passing, readout network 512 units (ReLU, dropout 0.3) -> 42 outputs. A message to a neighbour excludes the message that came from that neighbour (`agg[S] - h[rev]`), so information does not bounce straight back.
- **D-MPNN:** 303,146 parameters -> `models/ens/GNN.pt`.
- **D-MPNN + descriptors:** the pooled graph vector is joined with the 2,265 MACCS + descriptor numbers before the readout (499,754 parameters) -> `models/ens/GNN+feat.pt`.

**Training** (`train_gnn`): AdamW, lr 1e-3, weight decay 1e-5, batch size 64, up to 40 epochs, early stopping patience 8 on validation ROC-AUC, the same masked class-weighted loss as the other networks, trained on all 42 tasks.

**Why a graph network.** Fingerprints only record which substructures exist; a graph network learns its own substructure features and sees how atoms are connected. It is the most different model in the ensemble, which adds diversity. We wrote it ourselves instead of using a library so we understand every line.

**Why these hyperparameters.** Hidden 256 and 3 steps follow common D-MPNN practice (a few steps is enough to see the neighbourhood of an atom in a small molecule); the model is small (0.3M parameters) so it trains on CPU. We did not run a hyperparameter search for it.

**How well it performed.** D-MPNN 0.781, with descriptors 0.784. Slightly below the best tree and multi-task models, which is expected on a small dataset without pretraining. Large pretrained graph models (GROVER) reach 0.819 to 0.831 but use about ten million molecules for pretraining that we do not have.

**Efficiency steps.** Graphs are converted once to index tensors and stored in `data/processed/graphs.pkl`; batches are assembled by `collate` with `index_add_` (no Python loops per atom); small hidden size; early stopping.

---

## Part 4: Ensemble, uncertainty, edit suggester and clinical models

### 4a. Ensemble (`src/ensemble.py`)
- Members: XGB, RF, NN_single, MTL, GNN, GNN+feat.
- Method: convert each model's probability to a logit, **standardise it with that model's mean and standard deviation on the validation set** (stored in `models/ens/meta.json`), average the six with equal weights, apply a sigmoid.
- *Why standardise first:* the models output probabilities on different scales (class-weighted trees and networks are over-confident on rare classes). Standardising makes the average fair.
- *Why equal weights:* we tried similarity-gated weighting (0.809), generalisation-aware weighting (0.808) and stacking (about 0.0076 worse, p = 0.004). None beat the plain average significantly (p = 0.50 to 1.0).
- **Result: 0.810 ± 0.017.** Beats the best single model (RF 0.791) in **9 of 9 runs** (+0.018, Wilcoxon p = 0.004). On split 0 alone the improvement over the proposal baseline is 0.689 -> 0.786. The ensemble has plateaued near 0.81.

### 4b. Uncertainty layer (`src/ensemble.py`)
- **Mondrian conformal prediction:** calibrated on the validation scaffolds, separately for the toxic and non-toxic class, at target coverage 80% (alpha = 0.2). Each assay call is TOXIC, non-toxic or UNCERTAIN. Measured over 9 runs: coverage 0.79, 86% of calls single-label (balanced accuracy 0.76, ROC-AUC 0.82), the 14% marked uncertain have ROC-AUC about 0.53, so they really are the unreliable ones.
- **Applicability domain:** highest Tanimoto similarity to any training molecule; below 0.5 means "unfamiliar structure". Accuracy by similarity tercile (low / mid / high): ensemble 0.767 / 0.795 / 0.842, random forest 0.741 / 0.776 / 0.831.
- **Confidence tiers:** by how far the ensemble logit is from zero. Keeping the 30% most confident predictions raises ROC-AUC from 0.810 to 0.863 (better in 9/9 runs).
- **Model disagreement** was tested as a confidence signal and rejected (worse in 0 of 9 runs).
- *Known trade-off:* conformal targets 80% coverage of the toxic class, so it over-calls (flags some assays measured inactive). The app counts only high-confidence calls toward its STOP verdict.

### 4c. Edit suggester (`src/suggest.py`, `src/validate_rules.py`, `src/validate_rules2.py`)
Thirteen reaction rules were written; seven survived validation on **measured matched pairs** (at least 20 pairs, mean change < 0, p < 0.05). Two plausible-sounding rules were removed because the data showed they raise toxicity: aryl H -> OH (+0.120, 315 pairs) and nitro -> NH2 (+0.063, 71 pairs). Four rules were also confirmed on independent Ames pairs (nitro -> H 576 pairs, aryl NH2 -> H 315, NH2 -> acetamide 63, alkyl halide -> H 303). Products must stay at Tanimoto >= 0.4 to the original and are re-scored by the ensemble. These are model-predicted hypotheses, not lab results.

### 4d. Clinical-facing models (`src/clinical.py`, `src/clinical_lib.py`, `src/clinical_tiers.py`)
- **Ames mutagenicity** (7,255 molecules, 3,951 mutagenic) and **ClinTox** clinical-trial toxicity (1,461 molecules, 112 toxic).
- Each model is an average (in logit space) of a random forest (400 trees, `balanced_subsample`, `min_samples_leaf=2`, `max_features="sqrt"`) and an XGBoost (250 trees, depth 4, lr 0.06, `colsample_bytree` 0.3, subsample 0.8), on the rich features. Saved as `models/clinical/ames.joblib` and `clintox.joblib`.
- **Evaluation:** scaffold-grouped 5-fold cross-validation, 3 repeats. ClinTox ROC-AUC **0.905 ± 0.032**, Ames **0.849 ± 0.022**.
- **Do Tox21 scores help?** Adding the 12 in-vitro scores as features gave 0.909 and 0.851: not significant (p = 0.107 and 0.135), so the final models use structure only.
- **Risk tiers:** low (below the 40th percentile of out-of-fold scores), medium, high (above the 75th), each with the toxic rate measured on held-out scaffolds. ClinTox 0.5% / 4% / 24% (overall 7.7%); Ames 21% / 67% / 90% (overall 54%). Even the ClinTox high tier is 76% non-toxic, so it prioritises, it does not decide.
- **External check** (`src/external_clintox.py`): using the Tox21 ensemble directly on ClinTox gives only 0.667, so Tox21 knowledge transfers weakly; a random forest trained on ClinTox reaches 0.836.
- *Why RF + XGBoost here:* the best single model families on the small Tox21 data, and ClinTox is small (112 positives) so a light, robust model suits it better than a network.

**Efficiency steps for Part 4.** Calibration and normalisation constants are stored once in `meta.json` and `results/confidence_cutoffs.json`, so inference needs no recomputation; clinical features are cached (`results/cache/clin_feats.pkl`); the server holds one `Ensemble` object behind a lock.

---

## Speed and size (measured on the project laptop, CPU)
| Item | Value |
|---|---|
| Full 6-model ensemble inference | about 186 ms per molecule (about 5 molecules/s, one thread) |
| Ensemble load time | about 6 s, once at server start |
| Distilled student | 9.7 ms per 1,000 molecules (model only) |
| Model files | ensemble 92 MB, clinical 19 MB |
| GPU | not needed |

## One-minute summary for the viva
Six different models (two tree ensembles, two neural networks, two graph networks) are trained on 6,088 molecules with unseen-scaffold validation. Their standardised outputs are averaged. The average beats every single model in all nine runs (0.810 vs 0.791). The original adaptive-weighting idea gave no gain and we report that. A conformal layer, a similarity check and confidence tiers say which predictions to trust. Our accuracy is comparable to, not better than, large pretrained models.
