# Data Directory

This directory contains the processed datasets used for training and evaluating the ML models.

## Available Files

| File | Description |
|------|-------------|
| `data_procesada.csv` | Preprocessed synthetic photoionization models (~9,165 rows) |
| `STAD2447_TABLE.csv` | Observational data — 22 galaxies with simultaneous optical + MIR coverage |
| `STAD2447_TABLE.xlsx` | Same data in Excel format |
| `SVM_ANN_LX_OPT.csv` | Training results for SVM & ANN (Target X) |
| `SVM_ANN_LY_OPT.csv` | Training results for SVM & ANN (Target Y) |
| `SVM_ANN_LX_LY_OPT.csv` | Training results for SVM & ANN (Target XY) |
| `RF_Models_LX_OPT.csv` | Training results for Random Forest (Target X) |
| `RF_Models_LY_OPT.csv` | Training results for Random Forest (Target Y) |
| `RF_Models_LX_LY_OPT.csv` | Training results for Random Forest (Target XY) |
| `BGT_Models_LX_OPT.csv` | Training results for XGBoost (Target X) |
| `BGT_Models_LY_OPT.csv` | Training results for XGBoost (Target Y) |
| `BGT_Models_LX_LY_OPT.csv` | Training results for XGBoost (Target XY) |
| `stats.csv` | Aggregated performance statistics (R², MAE, MSE) across all algorithms |

## Target Definitions

- **Target X** → `log([NII]6584Å / Hα)` — horizontal axis of the optical BPT diagram
- **Target Y** → `log([OIII]5007Å / Hβ)` — vertical axis of the optical BPT diagram
- **Target XY** → Both X and Y predicted simultaneously (multivariate regression)

## Feature Definitions

The models use two mid-infrared (MIR) emission-line ratios as input features:

- `log([OIV]25µm / [NeIII]15µm)` — sensitive to the hardness of the ionizing field
- `log([NeIII]15µm / [NeII]12µm)` — indicator of ionization parameter

## Raw Data Availability

> ⚠️ **The raw spectral dataset (`mariela_4.dat`, ~1.6 GB) is proprietary and is NOT included in this repository.**

The raw data belongs to the research group of Dra. Mariela Martínez-Paredes. The synthetic photoionization models (`data_procesada.csv`) are derived from the publicly available **Mexican Million Models Database (3MdB)** under the reference code `CB19`, as described in [Martínez-Paredes et al. (2023)](https://doi.org/10.1093/mnras/stad2447).
