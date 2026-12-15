# Novelty survey for features 1, 2, 4 (own web search, Dec 2026)

| Feature | Does it exist? | Closest prior work | What is left as our contribution |
|---|---|---|---|
| 1. Make-it-less-toxic suggestions | Partly | MEG counterfactual generator (arXiv 2011.05134, 2104.08060); contrastive explanations on Tox21 (arXiv 2009.12199, Sci Rep s41598-023-31169-8); mutagenicity optimisation by matched molecular pairs (PMC10029263); MolDeTox 52K detox pairs (arXiv 2605.12181, preprint) | A rule-based edit search scored by a validated ensemble, with conformal and applicability-domain flags on each suggestion, in an interactive app. Edits are model-predicted hypotheses, not measured. |
| 2. Evidence by example (nearest neighbours) | Yes | Read-across tools, e.g. EPA GenRA (similarity-weighted neighbours, neighbourhood explorer) | Not novel. Include as a standard feature, not a claim. |
| 4. Trust curve (accuracy vs coverage) | Partly | Conformal prediction on Tox21 (Zhang, Norinder, Svensson, JCIM 2021); selective regression (arXiv 2402.16300) | A coverage-vs-ROC-AUC curve for the multi-model ensemble, with split-level paired statistics, on scaffold splits. The method is standard, the evaluation is ours. |

Caveats: this is a keyword search, not a systematic review; several sources are preprints. A claim of "does not exist" is not supported.
