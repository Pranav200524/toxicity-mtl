#!/usr/bin/env bash
# Datasets for retraining the clinical-facing models (Ames from Therapeutics Data Commons, ClinTox from MoleculeNet)
set -euo pipefail; mkdir -p data/clinical
curl -L -o data/clinical/ames.tsv "https://dataverse.harvard.edu/api/access/datafile/4259564"
curl -L -o data/clintox.csv.gz "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/clintox.csv.gz"
