# Frontend guide: every section, every number, and why it is there

The web app (`frontend/src/`, served by `server.py`) has four tabs: **Analyze**, **Batch screen**, **Validate**, **Benchmarks**. This guide walks through each tab section by section. For every item it says **what it is**, **how it is calculated**, **how to read it**, and **how it helps in real work**.

**Who would use this.** A medicinal chemist who has drawn a new molecule and wants to know if it is worth making; a toxicologist who must rank a list of candidates before ordering lab tests; a safety scientist who wants to see why a compound is a concern; a student or reviewer who wants to check the tool is honest about its accuracy.

**The one rule to remember.** The app is a *screening and prioritisation* aid. It helps decide **what to test first and what to look at carefully**. It does not replace laboratory tests, clinical trials, or regulatory assessment. The footer of the page says this.

**Words you will see everywhere**
- **SMILES**: a line of text that describes a molecule, for example aspirin is `CC(=O)Oc1ccccc1C(=O)O`. It is the standard way to type a molecule into software.
- **Endpoint / assay**: one laboratory test. Tox21 has 12 (listed in the Analyze section below).
- **Active / TOXIC**: the compound triggered that test's signal in cells. It does not mean it harms people.
- **Scaffold**: the ring-and-linker core of a molecule. Models are tested on molecules whose core was never seen in training, which is the realistic situation for a *new* compound.

---

# Tab 1: Analyze (one molecule in depth)

### 1.1 Input box and example chips
- **What:** a text field for a SMILES string, an Analyze button, and chips: Aspirin, Benzidine, 4-Chloro-2-nitroaniline, Bisphenol A, Caffeine, Benzo[a]pyrene, Tributyltin chloride, Paracetamol.
- **Behaviour:** pressing Enter or clicking a chip runs the analysis. A badly written SMILES returns the message "Could not parse this SMILES string" instead of a wrong answer.
- **Why useful:** the chips are known compounds, so you can instantly check that the tool behaves sensibly (safe ones GO, known hazardous ones STOP). Seven of the eight are in the training data, so they show the display, not unseen performance.

### 1.2 Verdict banner (GO / CAUTION / STOP)
- **What:** one coloured line that summarises everything: **GO** (green), **CAUTION** (amber), **STOP** (red), with a one-sentence reason.
- **How it is decided (`verdict()` in `server.py`):**
  - A Tox21 assay call counts as *strong* only if the ensemble is also in its **high-confidence** tier.
  - **STOP** if at least 3 strong calls, or Ames risk is high and at least one strong call.
  - **CAUTION** if any toxic call, or Ames risk is high, or the structure is unfamiliar, or 6 or more endpoints are uncertain.
  - **GO** if none of the above. A high ClinTox tier on its own is shown as a *note*, because only about 24% of molecules in that tier were toxic in held-out data.
- **Clinical use:** a triage light. A chemist can sort a bench of candidates into "carry on", "check first", "stop and rethink" in seconds, and the reason line says what drove the colour.
- **Honest limit:** it is a transparent rule, not a validated clinical decision. The conformal setting favours catching toxic molecules, so safe compounds can get a few weak toxic calls (paracetamol gets CAUTION).

### 1.3 Structure panel (left card)
- **Molecule drawing:** drawn from the SMILES so you can check the tool understood the molecule you meant (a typo can silently describe a different molecule).
- **Canonical SMILES:** the standard unique spelling of the molecule. The same molecule always gets the same string, which lets you match records across databases.
- **Mol. weight (g/mol):** the mass. Under 500 is typical of oral drugs; large molecules are absorbed poorly.
- **logP:** how fat-loving the molecule is (octanol-water partition). High logP (above 5) means it tends to accumulate in fat and membranes and is more often linked to toxicity and poor solubility.
- **Heavy atoms:** the number of non-hydrogen atoms. A quick size measure.

### 1.4 Headline numbers (right card, top)
- **Moderate / High / Low concern line:** a plain-language label that matches the verdict (STOP = High, CAUTION = Moderate, GO = Low), with "N endpoints predicted toxic, M uncertain of 12".
- **Mean risk score:** the average of the 12 ensemble probabilities (0 to 1). An overall "how much does this molecule light up the panel" number. Good for ranking many molecules (it is what Batch sorts by).
- **Highest endpoint:** the largest of the 12 probabilities. A molecule can have a low mean but one alarming assay (for example only SR-p53, a DNA-damage signal). This number catches that.
- **Similarity to training set:** the highest Tanimoto similarity (0 to 1) between this molecule's fingerprint and any of the 6,088 training molecules. 1.0 means an identical molecule was seen in training.

### 1.5 Reliability line (applicability domain)
- **What:** says whether the molecule is "structurally similar to the training data" (similarity 0.5 or higher) or "an unfamiliar structure, lower accuracy expected", plus how many of the 12 calls are high-confidence.
- **Why:** accuracy really does fall as molecules become less familiar. Measured ROC-AUC for the ensemble by similarity band (low / mid / high): **0.767 / 0.795 / 0.842**. A model that never admits "I haven't seen anything like this" is dangerous; this line is that admission.
- **High-confidence count:** "top 30% most decisive scores, where measured accuracy is highest". Computed from how far the ensemble logit is from zero, compared with the held-out test distribution for that assay.
- **Clinical use:** if the line says unfamiliar, treat every prediction as a hint and plan a lab test earlier.

### 1.6 Endpoint predictions (12 rows)
Each row shows the assay name with its full name, a bar, a label, a confidence tag and, for compounds that exist in the Tox21 data, the **lab result**.
- **Bar:** the ensemble probability from 0 to 1, coloured by label.
- **Label:** produced by conformal prediction at 80% target coverage. **TOXIC**: the evidence supports "active". **NON-TOXIC**: supports "inactive". **UNCERTAIN**: the evidence does not support a confident call, so test or review it. Measured: the calls the system does make are right far more often than the uncertain ones (ROC-AUC 0.82 on decided calls vs about 0.53 on uncertain ones).
- **Confidence tag (high / medium / low):** from the size of the ensemble score's distance from neutral. High = top 30% of decisiveness. Keeping only high-confidence predictions lifts ROC-AUC from 0.810 to 0.863 over the nine test runs.
- **Lab result:** for molecules that are in Tox21, the measured result is shown beside the prediction so you can check the model against real data right on screen. A note under the panel says whether the compound was in training (then it is not an unseen test).
- **Click a row** to see:
  - what the assay measures (the plain-language description),
  - **Ensemble score** and **model disagreement** (spread of the six models' standardised outputs, in z-units; shown for information, it was tested as a confidence signal and rejected because it did not improve accuracy),
  - **per-model bars**: XGB, RF, NN_single, MTL, GNN, GNN+feat. If all six agree the call is solid; if one model is far from the others, look closer.
- **Clinical use:** each assay points to a different biological concern, so the pattern matters more than any single number. See the assay guide in 1.7.

### 1.7 "What the 12 assays mean" card
All 12 are cell-based laboratory screens from the Tox21 programme. The same text is in `review2/ASSAYS_AND_EXAMPLES.md`.

| Assay | Meaning | Why a clinician or safety scientist cares |
|---|---|---|
| NR-AR | Androgen receptor (male sex hormone receptor), full-length | Activation can disturb hormone-controlled development and fertility |
| NR-AR-LBD | Same receptor, hormone-binding part only | Second, more specific readout |
| NR-AhR | Aryl hydrocarbon receptor, sensor of aromatic pollutants (dioxins, PAHs) | Strong activation links to those pollutants' toxicity; often flags planar aromatic structures |
| NR-Aromatase | Aromatase enzyme (CYP19A1) inhibition; the enzyme makes estrogens from androgens | Inhibition upsets estrogen/androgen balance |
| NR-ER | Estrogen receptor alpha, in cells | Estrogen mimicry, a classic endocrine-disruptor effect (for example bisphenol A) |
| NR-ER-LBD | Same receptor, hormone-binding part only | Confirms estrogen-like activity |
| NR-PPAR-gamma | Receptor controlling fat-cell development and sugar/fat metabolism | Activation can disturb metabolism |
| SR-ARE | Antioxidant response (Nrf2) pathway | Oxidative stress, typical of reactive chemicals |
| SR-ATAD5 | ATAD5 protein level | Rises when DNA replication is stressed, a genotoxicity signal |
| SR-HSE | Heat-shock response | Protein damage, heat, toxic metals |
| SR-MMP | Mitochondrial membrane potential | A drop signals damage to the cell's energy producers (a link to organ toxicity such as liver) |
| SR-p53 | p53 pathway, the cell's DNA-damage guardian | Signals DNA damage or cell-cycle stress |

Rule of thumb for reading the pattern: several **SR** (stress) assays together suggest general cell stress or DNA damage; **NR** hits suggest hormone-system (endocrine) concern; **SR-p53 + SR-ATAD5** together point to genotoxicity.

### 1.8 Clinical-facing endpoints and drug-likeness card
**Ames mutagenicity** and **ClinTox** are *not* Tox21 assays; they are separate models.
- **Ames (bacterial mutation test):** does the chemical cause DNA mutations in bacteria? Mutagens are possible carcinogens, so regulators require this test for drugs. Model measured ROC-AUC 0.849.
- **ClinTox (clinical-trial toxicity):** did a drug fail a clinical trial because of toxicity? Model measured ROC-AUC 0.905.
- **Row layout:** name, a bar of the model score, and a **LOW / MEDIUM / HIGH RISK** tag. Under the name: "in validation, X% of this tier were toxic (overall Y%)". This is the key honesty feature: it tells you the **real measured toxic rate** of molecules in that tier on unseen scaffolds.
  - ClinTox: low 0.5%, medium 4%, high 24% (overall 7.7%).
  - Ames: low 21%, medium 67%, high 90% (overall 54%).
  - So a high ClinTox tier still means 76% of such molecules were *not* toxic. It prioritises; it does not decide.
- **Clinical use:** in-vitro assays are far from the clinic. This panel is the bridge: a molecule quiet in Tox21 but high on Ames deserves a mutagenicity test before anything else.

**Drug-likeness tiles (six boxes)**
- **QED (0 to 1):** a single score of how drug-like the properties are (weight, logP, donors, acceptors, polar area, rotatable bonds, rings, alerts). Closer to 1 is more drug-like.
- **Lipinski violations (0 to 4):** counts breaks of the "rule of five" (weight over 500, logP over 5, more than 5 H-bond donors, more than 10 acceptors). 0 or 1 is typical for oral drugs.
- **Synthetic accessibility (1 easy to 10 hard):** how hard the molecule is to make. A low-toxicity idea that nobody can make is useless.
- **TPSA (polar surface area, square angstroms):** below about 140 suggests good gut absorption; below about 90 is a common target for brain-penetrating drugs.
- **H-bond donors / acceptors:** how many hydrogen-bond "hands" the molecule has; affects absorption and binding.
- **Rotatable bonds:** how floppy it is; many (over 10) tends to reduce oral absorption.
- **Clinical use:** toxicity is only one reason compounds fail. Putting these next to the risk numbers shows whether a candidate is both safe-looking *and* a realistic drug.

### 1.9 Structural alerts (Brenk / PAINS)
- **What:** rule-based filters, not machine learning. **Brenk** lists chemical groups that often cause toxicity or instability (for example nitro groups, reactive aldehydes). **PAINS** lists groups that make compounds look active in many lab tests for the wrong reasons.
- **Display:** the molecule is redrawn with the offending atoms highlighted and the alert name.
- **Clinical use:** gives a second, independent opinion with an explanation chemists already trust. If the model says safe but an alert fires (or the other way round), that disagreement is a reason for manual review.

### 1.10 Evidence by example: most similar known compounds
- **What:** the 5 most similar molecules from the training data with their drawings, **similarity percentage**, and "Active in n/N tested endpoints" or "Inactive in all N tested endpoints".
- **How:** Tanimoto similarity between fingerprints (read-across style).
- **Clinical use:** this is how toxicologists reason by hand ("this looks like that known compound, which was active in the stress assays"). It makes the prediction checkable rather than a black box. If the neighbours are all far away (low percentages), the reliability line will already be warning you.

### 1.11 "Make it less toxic: suggested edits"
- **What:** up to 5 modified versions of the molecule, each produced by a chemistry rule (for example nitro to H, aromatic NH2 to acetamide) and re-scored by the ensemble.
- **Per suggestion:**
  - **Risk change tag** (for example -0.12): predicted change in mean risk. Negative is better.
  - **Rule name** and drawing of the new structure.
  - **Predicted risk, similarity and uncertain count:** how risky the new molecule is, how close it stays to the original (must be 0.4 or more so you are not designing a different drug), how many calls are still uncertain.
  - **"Tox21 pairs: lowered toxicity in X%, raised in Y% of N"**: real measured evidence for this rule. Rules were kept only if, across at least 20 real molecule pairs in Tox21, toxicity dropped (p below 0.05).
  - **Confirmed badge (green):** the rule also lowered mutagenicity in real Ames pairs (an independent second dataset). Confirmed rules: nitro to H, aryl NH2 to H, NH2 to acetamide, alkyl halide to H.
  - **Clinical tags (Ames / ClinTox change):** the predicted change in those two risks for the edited molecule.
  - **Trade-off warning:** appears if an edit lowers the Tox21 risk but raises a clinical-facing risk, so you do not trade one problem for another.
- **Why some rules are missing:** two plausible edits were removed because real data showed they make things *worse* (aryl H to OH: +0.120 measured; nitro to NH2: +0.063).
- **Clinical use:** it turns a "no" into a next step. Medicinal chemists get concrete, evidence-backed ideas for a safer analogue. **Always shown as a hypothesis, not a lab result.**

---

# Tab 2: Batch screen (many molecules at once)

### 2.1 Input area
- Paste SMILES, one per line, or **Upload CSV** (the column named `smiles` is used; otherwise the first column). **Load sample set** fills in examples including a deliberately invalid line, to show how errors are handled. Limit: 500 per run.
- **Clinical use:** a compound library or a list of vendor catalogue hits can be ranked before ordering lab tests, which is exactly the "prioritisation" job this system is built for.

### 2.2 Summary tiles
- **Molecules:** how many lines were processed.
- **With at least 1 toxic call:** how many have at least one assay called TOXIC.
- **Outside applicability domain:** how many are unfamiliar structures (similarity below 0.5), so their numbers are less reliable.
- **Invalid SMILES:** lines that could not be read (typos, not molecules). Flagged rather than silently skipped.

### 2.3 Results table (sorted by mean risk, highest first)
| Column | Meaning |
|---|---|
| # | rank |
| SMILES | the input (hover for the full text) |
| Mean risk | average of 12 probabilities, with a bar (red if any toxic call, blue otherwise) |
| Top endpoint (score) | the assay with the highest probability and its value |
| Toxic | number of TOXIC calls |
| Uncertain | number of UNCERTAIN calls |
| Reliability | **IN DOMAIN** (similar to training data) or **LOW** (unfamiliar) |
- **Download results (CSV):** saves `smiles, valid, mean_risk, max_risk, top_endpoint, n_toxic, n_uncertain, similarity, in_domain` for records and further analysis.
- **Clinical use:** review the top of the list first; treat any row marked LOW reliability as a hint, not a measurement.

---

# Tab 3: Validate (is the confidence signal trustworthy?)

This tab exists so a sceptical reader can check the system's claims for themselves.

### 3.1 "Does the confidence signal work?" (9 independent runs)
- **What:** results from 3 different scaffold splits x 3 random seeds. For each assay we keep only the most confident fraction of predictions and re-measure accuracy.
- **Two curves:** **ROC-AUC vs share of predictions kept** and **balanced accuracy vs share kept**. As you keep fewer, more confident predictions the curve rises.
- **Tiles:**
  - **ROC-AUC all to top 30% (0.81 to 0.86):** ROC-AUC measures how well active molecules are ranked above inactive ones (1.0 perfect, 0.5 random).
  - **Balanced accuracy all to top 20% (0.72 to 0.80):** average of how many actives and how many inactives are correctly caught; used because actives are rare, so plain accuracy would be misleadingly high.
  - **9 / 9:** the confident predictions were more accurate in every run.
  - **Gain on split 0:** the smaller gain (+0.01) on the hardest split, shown on purpose.
- **Honest reading (printed on the page):** the gain depends on the split (+0.01 on the hardest, about +0.07 to +0.08 on the others). Model disagreement was tested and did not work, so it is not used.
- **Clinical use:** it justifies acting on the "high confidence" tag. In practice: trust and act on the confident 30%, send the rest for lab confirmation.

### 3.2 "Live test on the full held-out test set"
- **Button "Run full test":** runs the deployed ensemble on all **762 test molecules** that were never used for training or calibration (cached after the first run; the first run takes about 90 seconds). "Re-run from scratch" repeats it.
- **Tiles:**
  - **Mean ROC-AUC with 95% confidence interval:** 0.787 (0.759 to 0.814). The interval is a bootstrap estimate of how much the number could move with a different sample of molecules.
  - **Top-30% confident:** 0.801 (0.764 to 0.827).
  - **Calls made (rest uncertain):** share of predictions the conformal layer commits to.
  - **Accuracy of those calls:** how often the committed calls are right.
- **Note on the page:** this is one model on the single hardest split, so it sits below the 9-run average of 0.81.
- **Per-endpoint ROC-AUC bars:** green 0.8 or more, blue 0.7 to 0.8, amber below 0.7, with the number of tested molecules (`n=`). Shows which assays are strong and which are weak, so you know where to be more cautious.
- **Confidence curve on this test set:** the same "keep fewer, more confident" analysis on the single live run.
- **Clinical use:** independent evidence a reviewer can reproduce, on molecules with structures the model never saw.

---

# Tab 4: Benchmarks (how good is it, compared with what?)

### 4.1 Benchmark bars
- **What:** mean ROC-AUC of each model over 9 runs: XGBoost 0.778, D-MPNN 0.781, D-MPNN + descriptors 0.784, single-task NN 0.784, distilled student 0.788, multi-task NN 0.789, random forest 0.791, ToxCast cascade 0.792, **ensemble 0.8095 (highlighted)**.
- **Line underneath:** the original proposal baseline (random forest, Morgan fingerprints, split 0) was **0.689**; this system on the same split is **0.786**.
- **Reading:** combining different models beats every single one (in all 9 runs, p = 0.004).
- **Honest context:** large pretrained models (GROVER 0.819 to 0.831) are comparable; we do not claim to beat them.

### 4.2 External check: ClinTox
- Using the Tox21 predictions directly to flag clinical-trial toxicity gives ROC-AUC **0.667** (0.5 = chance). A model trained directly on ClinTox gets 0.836.
- **Meaning:** cell assays carry only weak signal about clinical outcomes. This is why the app has separate clinical-facing models.

### 4.3 Edit rules checked against measured data
- **Table:** Rule, **Pairs** (number of real molecule pairs differing only by that edit), **Less toxic** (% of pairs where measured toxicity fell), **More toxic**.
- **Clinical use:** shows exactly how much evidence stands behind each suggestion from the Analyze tab.

### 4.4 Clinical-facing models: measured accuracy
| Column | Meaning |
|---|---|
| Endpoint, Molecules (positives) | ClinTox 1,461 (112 positive); Ames 7,255 (3,951 positive) |
| ROC-AUC fingerprints + descriptors | ClinTox 0.905 ± 0.032; Ames 0.849 ± 0.022 (scaffold-grouped 5-fold cross-validation, 3 repeats; "±" is the spread across folds) |
| ROC-AUC + Tox21 scores | 0.909 and 0.851; with p-value (0.107 and 0.135) and wins out of 15 folds. Not significant, so the final models do not use Tox21 scores |
| Held-out toxic rate low / medium / high | the tier table from 1.8 |
| Top-10% enrichment | the highest-risk 10% of molecules contain this many times the average toxic rate: ClinTox **6.0x**, Ames **1.8x**. A direct "how much does ranking help" number for screening |

### 4.5 Which in-vitro assays predict the clinical-facing endpoints?
- **Table:** for each of the 12 assays, the ROC-AUC you get by using that assay's score alone to predict ClinTox or Ames (no extra training). Bold green is 0.65 or higher, red is below 0.5.
- **Finding:** the DNA-damage and stress assays are strongest: SR-p53 (0.72 ClinTox, 0.69 Ames) and SR-ATAD5 (0.71 and 0.71). Estrogen-receptor and mitochondrial-membrane assays are weakest on ClinTox (0.58 to 0.59).
- **Clinical use:** tells a lab which cheap in-vitro test is worth running first if clinical-facing toxicity is the worry. It fits biology: DNA damage signals track mutagenicity and trial failures.

### 4.6 Edit rules confirmed on a second dataset (Ames)
- Same style table with **p-values** from Ames pairs. A rule that works in two independent datasets is far more believable than one tested once.

### 4.7 "How it works" card
A short plain-language summary: six models averaged, conformal prediction for calls with a guaranteed error rate, unfamiliar compounds flagged. It also lists the honest limits (matches the best published scores rather than beating them; the original adaptive-weighting idea gave no gain).

---

# Where each number comes from (so you can defend it)
| Number on screen | Source file |
|---|---|
| Endpoint scores, labels, similarity | `src/ensemble.py::Ensemble.predict` |
| Confidence tiers | `results/confidence_cutoffs.json` (from the held-out test set) |
| Verdict | `server.py::verdict` |
| Ames / ClinTox tiers and rates | `results/clinical.json`, `models/clinical/*.joblib` |
| Alerts, neighbours, drug-likeness | `server.py` (`alerts`, `neighbors`, `druglike`) |
| Edit suggestions and evidence | `src/suggest.py`, `results/rule_validation.json`, `results/rule_validation2.json` |
| Validate tab curves | `results/trust_eval2.json`, `results/selftest_full.json` |
| Benchmark bars | `/api/benchmark` in `server.py`, from `results/final2_summary.txt` |

# A 2-minute demo story
1. Click **Caffeine**: verdict GO, no toxic calls, lab results all inactive. *The tool does not cry wolf on a safe compound.*
2. Click **Benzidine**: verdict STOP, Ames tier HIGH, many stress and AhR assays active, alert for the aromatic amine. *Several independent signals agree, which is a genuine concern (benzidine is a known carcinogen).*
3. Open an endpoint row: read the assay meaning, the six per-model bars and the lab result.
4. Scroll to **edit suggestions**: read the Tox21 pair evidence and the Ames "confirmed" badge.
5. Go to **Validate**: show the confident-predictions curve and the 762-molecule live test with confidence intervals.
6. Close with the limits: a screening aid, accuracy comparable to published models, edits are hypotheses, lab tests still required.
