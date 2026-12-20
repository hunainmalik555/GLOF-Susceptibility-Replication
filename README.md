# Do Machine-Learning GLOF Susceptibility Scores Replicate? A Leakage Audit and Independent Rebuild for High Mountain Asia

**Authors:** Hunain Malik, Muhammad Junaid Khan, Aftab Hussain  
**Affiliation:** Department of Artificial Intelligence, Beaconhouse National University (BNU), Lahore, Pakistan  
**Course:** Programming for AI (3rd Semester) | **Instructor:** Amber Razzaq  

## Overview
Machine-learning models for **Glacial Lake Outburst Flood (GLOF)** susceptibility frequently report high accuracy (>95%) on random train–test splits. This repository evaluates how much of that predictive skill survives spatial cross-validation, artifact removal, and independent replication from raw satellite inventories across High Mountain Asia (HMA) and Northern Pakistan.

1. **Part 1 — Leakage Audit (`glof_leakage_audit.py`):** Audits a compiled dataset of **2,652 glacial lakes** (`hazard_df_lg_2023.csv`). Stripping binary imputation flags (`is_imputed_*`), incomplete rows, and source-correlated lake types cuts XGBoost's spatially blocked PR-AUC from **0.916 to 0.411** while random-split accuracy stays near **94.9%**.
2. **Part 2 — Independent Rebuild & Domain Benchmark (`glof_independent.py`):** Reconstructs a **5,535-lake dataset** directly from raw public inventories (*Third Pole Glacial Lake Inventory 1990–2022* + *HMAGLOFDB*) via Haversine spatial matching (`<= 1 km`). Across unseen map clusters, four classifiers reach **0.07–0.08 PR-AUC** (vs. `0.028` random baseline) and trail the inventory authors' non-ML physical hazard index (**0.745 ROC-AUC, 0.104 PR-AUC**).

## Key Results Summary

| Experiment / Dataset | Best Model / Benchmark | Spatial ROC-AUC | Spatial PR-AUC | Random Baseline PR-AUC |
| :--- | :--- | :---: | :---: | :---: |
| **Compiled Table — Setting 1 (As Submitted)** | XGBoost | 0.980 | 0.916 | 0.091 |
| **Compiled Table — Setting 4 (Conservative)** | LightGBM | 0.871 | 0.433 | 0.038 |
| **Independent Rebuild (5,535 Lakes, Core)** | Random Forest / XGBoost | 0.700 | 0.078 | 0.028 |
| **Independent Rebuild — Domain Benchmark** | **Authors' Hazard Index** | **0.745** | **0.104** | **0.028** |

## Repository Structure
```text
├── glof_leakage_audit.py     # Part 1: 4-stage leakage audit, spatial CV & Pakistan hold-out
├── glof_independent.py       # Part 2: Raw inventory spatial join, expert benchmark & robustness sweeps
├── outputs_hazard/           # CSV tables, ROC/PR curves, confusion matrices, SHAP plots & logs (Part 1)
└── outputs_independent/      # CSV tables, ROC/PR curves, SHAP plots, robustness sweeps & logs (Part 2)
```

## Public Data Sources
To reproduce both pipelines from raw files, place the following public datasets into a `data/` directory next to the scripts:
* **Compiled Lake Table (`hazard_df_lg_2023.csv`):** [SoulNims/GLOF_Risk_ML_Pipeline](https://github.com "SoulNims GLOF Risk ML Pipeline")
* **Third Pole Glacial Lake Inventory (1990–2022):** [Zenodo Record 8369314](https://zenodo.org "Zenodo Record 8369314") (`Third_Pole_Glacial Lake_2022.dbf` and `Third_Pole_Glacial Lake_Hazard.dbf` inside `data/Third Pole/`)
* **HMAGLOFDB Outburst Catalogue:** [Zenodo Record 7271187](https://zenodo.org "Zenodo Record 7271187") / [fidelsteiner/HMAGLOFDB](https://github.com "HMAGLOFDB GitHub") (`HMAGLOFDB.csv` inside `data/`)


## Running the Code
```bash
pip install pandas numpy scikit-learn imbalanced-learn xgboost lightgbm shap matplotlib pyogrio reverse_geocoder geopandas
python glof_leakage_audit.py
python glof_independent.py
```

## AI Assistance Acknowledgment
AI tools (Claude by Anthropic, Google Gemini, and GitHub Copilot) were used for brainstorming, literature discovery, code debugging, and editorial refinement. All data processing, experiments, and result verifications were executed by the authors.
