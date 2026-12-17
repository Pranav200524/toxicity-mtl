# The 12 Tox21 assays (what each "receptor" means)

All twelve are cell-based laboratory screens from the Tox21 programme. "Active" means the chemical triggered that signal in cells. It does **not** mean the chemical is poisonous to people. The app shows the same text under each endpoint (click a row) and in a "What the 12 assays mean" card.

## Nuclear receptors (hormone and metabolic sensors)
| Assay | What it is | Why activity matters |
|---|---|---|
| NR-AR | Androgen receptor, full-length, in cells | Receptor for male sex hormones (testosterone). Activation can disturb hormone-controlled development and fertility. |
| NR-AR-LBD | Androgen receptor, ligand-binding domain only | Same receptor tested on its hormone-binding part; a second readout of androgen-like activity. |
| NR-AhR | Aryl hydrocarbon receptor | Sensor for aromatic pollutants (dioxins, polycyclic aromatic hydrocarbons). Switches on detoxifying enzymes; strong activation is linked to those pollutants' toxicity. |
| NR-Aromatase | Aromatase (CYP19A1) inhibition | Enzyme that turns androgens into estrogens. Inhibitors upset the estrogen/androgen balance. |
| NR-ER | Estrogen receptor alpha, in cells | Activation means the chemical mimics estrogen (endocrine disruption, e.g. bisphenol A). |
| NR-ER-LBD | Estrogen receptor alpha, ligand-binding domain only | Confirms estrogen-like activity. |
| NR-PPAR-gamma | Peroxisome proliferator-activated receptor gamma | Controls fat-cell development and sugar/fat metabolism; activation can disturb metabolism. |

## Stress-response pathways
| Assay | What it is | Why activity matters |
|---|---|---|
| SR-ARE | Antioxidant response element (Nrf2 pathway) | Switches on under oxidative stress, e.g. from reactive chemicals. |
| SR-ATAD5 | ATAD5 protein level | Builds up when DNA replication is stressed; points to possible genotoxicity (DNA damage). |
| SR-HSE | Heat shock response element | Reacts to misfolded proteins, heat, toxic metals and chemicals. |
| SR-MMP | Mitochondrial membrane potential | A drop signals damage to the cell's energy-producing mitochondria. |
| SR-p53 | p53 pathway | p53 is the cell's DNA-damage guardian; activation signals DNA damage or cell-cycle stress. |

Clinical-facing models (not Tox21): **Ames** = bacterial test for mutagenicity (DNA mutations, linked to cancer risk); **ClinTox** = whether a drug failed a clinical trial for toxicity reasons.

# Checking the predefined example compounds against the original Tox21 data
Measured = lab labels in `data/tox21.csv.gz` (identical to the original file). Predicted = TOXIC calls of the deployed ensemble. Seven of the eight are in the training data (similarity 1.00), so these are **not unseen tests**; they show the display. The unseen test is `scripts/demo_unseen.py`.

| Compound | Measured active assays | Predicted TOXIC | App verdict |
|---|---|---|---|
| Aspirin | none (12/12 measured) | none | GO |
| Caffeine | none (12/12) | none | GO |
| Paracetamol | none (12/12) | NR-AhR, NR-ER, SR-ATAD5 (false alarms) | CAUTION |
| Benzidine | NR-AhR, NR-Aromatase, SR-ARE, SR-ATAD5, SR-MMP | those 5 plus 6 more | STOP (Ames tier high) |
| Bisphenol A | NR-ER, NR-ER-LBD, SR-ARE, SR-MMP (10/12 measured) | those 4 plus 5 more | STOP |
| Benzo[a]pyrene | 6 of 8 measured assays incl. NR-AhR | all 12 | STOP (Ames tier high) |
| Tributyltin chloride | NR-PPAR-gamma, SR-ARE, SR-MMP (6/12 measured) | those 3 plus 6 more | STOP |
| 4-Chloro-2-nitroaniline | not in Tox21 | NR-AhR, SR-ARE, SR-MMP | STOP (Ames tier high) |

What this shows honestly: the model gets the safe compounds right and finds every measured active for the toxic ones, but it **over-calls**: it flags more assays than were measured active (the conformal setting favours catching toxic molecules). Say this if asked.
