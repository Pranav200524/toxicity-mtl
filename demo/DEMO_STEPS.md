# Demo commands (copy and paste in order)

Terminal 1: get the project and start the app
```bash
git clone https://github.com/Pranav200524/toxicity-mtl && cd toxicity-mtl
python -m venv .venv && source .venv/bin/activate
pip install rdkit numpy pandas scikit-learn xgboost torch fastapi "uvicorn[standard]" scipy joblib
(cd frontend && npm install && npm run build)
python server.py
```
Open http://127.0.0.1:8000 in the browser. Models and data are already in the repo, no training needed.

Terminal 2: verification on unseen molecules (same folder, venv active)
```bash
python scripts/demo_unseen.py 150
```
It prints that train and test share 0 scaffolds, the AUC against real lab labels, and writes `demo/unseen_molecules.csv`.

In the browser: Analyze (paste a SMILES from the CSV), Batch (paste the SMILES column), Validate (full 762-molecule test with confidence intervals).

---

# Live demo: real data, verified on unseen molecules

## 0. Before the review (once)
```bash
cd /Users/pranav/Documents/Toxicity_MTL
source .venv/bin/activate
python scripts/demo_unseen.py 150     # about 1 min; rehearse it, writes demo/unseen_molecules.csv
python server.py                      # http://127.0.0.1:8000 (about 6 s to load)
```
Open the app once and click Validate so `results/selftest_full.json` is cached (it already is in the repo).

## 1. Prove the data is unseen (terminal, 30 s)
`python scripts/demo_unseen.py 150` prints "scaffolds shared between train and test: 0". Say: the 762 test molecules have core structures the model never trained on; their lab labels were never shown to it.

## 2. Show the model vs real lab labels (same script output)
Per-endpoint ROC-AUC on 150 random unseen molecules, then the share of conformal decisions that were correct and the share flagged UNCERTAIN. A 150-molecule sample moves around (our run: 0.846); the full 762-molecule figure is 0.787 (95% CI 0.759-0.814). Quote 0.787 as the headline.
Run all 762 live if time allows: `python scripts/demo_unseen.py 762` (about 3 min).

## 3. One molecule in the web app (Analyze tab)
- Open `demo/unseen_molecules.csv`, pick a row with a non-empty `measured_toxic_endpoints`, paste the SMILES into Analyze.
- Compare the app's TOXIC endpoints with the column of measured lab results. Show the similarity score and the UNCERTAIN flags.
- Good picks: one it gets right, and one low-similarity molecule where it says UNCERTAIN or is wrong. Showing an error openly is more convincing.
- Then show edit suggestions, Ames / ClinTox tier, structural alerts, verdict.

## 4. Batch screen (Batch tab)
Paste the SMILES column (or upload as CSV). The table ranks by risk. Check the top ranks against `measured_toxic_endpoints`.

## 5. Validate tab
Re-runs the held-out test on all 762 unseen molecules with confidence intervals and the accuracy-vs-confidence curve. Click refresh only if you have 3 minutes; otherwise show the cached result.

## 6. Optional: a second, independent dataset
Edit rules were re-tested on Ames matched pairs, and the ClinTox transfer check is in `results/external_clintox.json`.

## Say these honestly
- Unseen = unseen scaffolds from the same Tox21 library, not new lab experiments.
- Validation scaffolds were used for calibration; test scaffolds were not touched.
- Predictions are a screening aid. Edit suggestions are model hypotheses.
