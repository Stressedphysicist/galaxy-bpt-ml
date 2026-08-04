# 🔭 Galaxy BPT Classification via Machine Learning

> **Classifying galaxies in dust-obscured environments using infrared emission-line ratios and supervised machine learning**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.0-189AB4)](https://xgboost.readthedocs.io/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Published%20Thesis-blueviolet)](https://www.ucv.ve/)

**Universidad Central de Venezuela — Escuela de Física**
*Trabajo Especial de Grado · George Naim Embaid Martin · September 2025*
*Advisors: Dra. Mariela Martínez-Paredes · Dra. Rosa Mujica*

---

## The Problem

The **BPT diagram** (Baldwin, Phillips & Terlevich, 1981) is the gold-standard tool for classifying galaxies by their ionization mechanism. It plots two optical emission-line ratios against each other to separate:

- **Star-forming (HII) galaxies** — ionized by UV photons from young OB stars
- **Active Galactic Nuclei (AGN)** — powered by accretion onto a supermassive black hole
- **Composite galaxies** and **LINERs** — intermediate ionization states

The problem: **optical lines are heavily attenuated by interstellar dust** (extinction AV > 5 mag), making them undetectable in dusty galaxies — precisely where the most interesting astrophysics often happens.

**Infrared lines penetrate dust.** This project trains machine learning models to *predict the unobservable optical line ratios from the observable infrared ones*, recovering the ability to place dust-obscured galaxies on the BPT diagram.

---

*El diagrama BPT es la herramienta estándar para clasificar galaxias según su mecanismo de ionización (regiones HII vs. AGN). Sin embargo, las líneas ópticas se atenúan severamente en entornos con alta extinción por polvo. Este trabajo entrena cuatro algoritmos de aprendizaje automático para predecir los cocientes ópticos ([NII]/Hα y [OIII]/Hβ) a partir de datos infrarrojos ([OIV]/[NeIII] y [NeIII]/[NeII]), permitiendo clasificar galaxias con espectros incompletos.*

---

## Approach

```
  Infrared (observable)              Optical (predicted)
  ─────────────────────              ────────────────────
  log([OIV]25µm / [NeIII]15µm)  ──►  log([NII]6584Å / Hα)    ← BPT x-axis
  log([NeIII]15µm / [NeII]12µm) ──►  log([OIII]5007Å / Hβ)   ← BPT y-axis
```

Four regression algorithms are trained and compared on three prediction tasks:

| Task | Input | Output |
|------|-------|--------|
| **Target X** | IR ratios + optical Y | log([NII]/Hα) |
| **Target Y** | IR ratios + optical X | log([OIII]/Hβ) |
| **Target XY** | IR ratios only | Both optical axes simultaneously |

---

## Dataset

### Synthetic Data (Training)
- **Source:** Martínez-Paredes et al. (2023) — [MNRAS 525, 2916](https://doi.org/10.1093/mnras/stad2447)
- **Generator:** CLOUDY v17.03 photoionization code (Ferland et al.)
- **Database:** Mexican Million Models Database (3MdB), reference `CB19_SSP_kroup_MU100`
- **Scale:** 2,358,330 total models → **9,165 physically detectable models** after filtering
- **Galaxy types:** 49% SF, 42% AGN, 7% Composite, 3% HOLMES

### Observational Data (Validation)
- **22 galaxies** from the Spitzer SINGS survey with simultaneous optical + MIR coverage
- Includes 14 AGN, 4 starburst galaxies, 4 HII galaxies
- JWST/MIRI observations of NGC 6552 and NGC 7319 (spatially resolved)

> ⚠️ The raw spectral dataset (~1.6 GB) is proprietary. Processed CSVs are included in `data/`.

---

## Models & Results

600 regression models were trained per algorithm (200 per target) using **GridSearchCV** with 5-fold cross-validation, optimizing for negative MSE.

### R² Score Summary

| Algorithm | Target X (obs) | Target Y (obs) | Target XY (obs) |
|-----------|:--------------:|:--------------:|:---------------:|
| Random Forest | -0.062 ± 0.43 | -0.462 ± 0.97 | -0.160 ± 0.42 |
| XGBoost | -0.115 ± 0.74 | -0.497 ± 1.02 | -0.402 ± 1.02 |
| **SVM** | -0.377 ± 1.78 | -0.681 ± 1.35 | **-0.065 ± 0.51** |
| ANN | -0.192 ± 0.79 | -0.491 ± 1.24 | -0.320 ± 0.62 |

> With mixed (observational + synthetic) data, average R² rises to ~0.4–0.5 for univariate targets.

### Key Findings

- 🏆 **No single algorithm dominates universally** — performance depends on task type and data composition
- 🎯 **SVM excels at multivariate prediction** — 60% better R² than Random Forest on target XY (observational data)
- 🛡️ **SVM is most robust to outliers** — 94% reduction in MSE for [NII]/Hα at best configuration
- ⚡ **SVM is also the fastest** — training time ~0.5s vs. ~69s for XGBoost (99× faster)
- 📉 **Synthetic data improves univariate performance** (MAE ~10% lower), while observational data is better for multivariate tasks
- 🔍 **XGBoost best handles [NII]/Hα negative values** — its iterative residual correction manages the AGN-dominated imbalance

### Performance Visualization

| R² Comparison | MAE Comparison | MSE Comparison |
|:---:|:---:|:---:|
| ![R2 Mean](results/bar_graphs/R2_comparison-Mean.png) | ![MAE Mean](results/bar_graphs/MAE_comparison-Mean.png) | ![MSE Mean](results/bar_graphs/MSE_comparison-Mean.png) |

---

## Project Structure

```
.
├── notebooks/                          # Supplementary Jupyter notebooks
│   ├── 01_data_preprocessing.ipynb     # Data loading, filtering, EDA
│   ├── 02_rf_xgboost_models.ipynb      # RF and XGBoost training runs
│   ├── 03_svm_ann_models.ipynb         # SVM and ANN training runs
│   └── 04_visualization.ipynb          # Result plots and BPT diagrams
│
├── src/                                # Clean pipeline scripts
│   ├── pipeline.py                     # End-to-end training pipeline
│   ├── stat-grapher.py                 # Performance bar chart generator
│   └── stat-grapher-time.py            # Training time visualization
│
├── results/                            # Output figures
│   ├── bar_graphs/                     # R², MAE, MSE comparison charts
│   ├── graphs/                         # BPT placement and parity plots
│   └── ppt_graphs/                     # Presentation-quality figures
│
├── data/                               # Datasets (see data/README.md)
│   ├── README.md                       # Data description and availability
│   ├── data_procesada.csv              # Preprocessed synthetic models
│   ├── STAD2447_TABLE.csv              # Observational galaxy sample
│   └── [algorithm result CSVs]         # Per-algorithm training results
│
├── requirements.txt                    # Pinned Python dependencies
├── .gitignore
└── README.md
```

---

## Quickstart

### 1. Clone and install

```bash
git clone https://github.com/stressedphysicist/galaxy-bpt-ml.git
cd galaxy-bpt-ml
pip install -r requirements.txt
```

### 2. Run the pipeline

```bash
# Train all algorithms on both BPT axes (default)
python src/pipeline.py

# Train on a single target with a custom seed and fewer runs
python src/pipeline.py --target X --n-runs 50 --seed 42

# See all options
python src/pipeline.py --help
```

### 3. Explore the notebooks

Open the notebooks in `notebooks/` for step-by-step exploration:

| Notebook | Contents |
|----------|----------|
| [`01_data_preprocessing.ipynb`](notebooks/01_data_preprocessing.ipynb) | Data loading, filtering (9165 models), BPT diagram recreation |
| [`02_rf_xgboost_models.ipynb`](notebooks/02_rf_xgboost_models.ipynb) | Random Forest & XGBoost training with GridSearchCV |
| [`03_svm_ann_models.ipynb`](notebooks/03_svm_ann_models.ipynb) | SVM (SVR) & MLP (ANN) training and comparison |
| [`04_visualization.ipynb`](notebooks/04_visualization.ipynb) | Full results visualization suite |

### Reproducibility

Results were produced on an Intel Core i5-3330 (3.00 GHz), 8GB DDR3, Windows 10, Python 3.12. See `Appendix C` of the thesis for hardware/software specifications. Library versions are pinned in `requirements.txt`.

---

## Scientific Context

The **BPT diagram** was introduced by Baldwin, Phillips & Terlevich (1981). The demarcation lines used in this work are:

- **Kewley et al. (2001)** — theoretical starburst maximum line
- **Kauffmann et al. (2003)** — empirical star-forming galaxy boundary
- **Martínez-Paredes et al. (2023)** — HOLMES contribution boundary (infrared)

The motivating problem is addressed in **Melendez et al. (2014)**, which formalized the use of mid-infrared diagnostics as dust-penetrating alternatives to the optical BPT. The James Webb Space Telescope (JWST) has since made IR spectroscopy routine for high-redshift galaxies, making this approach increasingly timely.

---

## References

1. Baldwin, J. A., Phillips, M. M., & Terlevich, R. (1981). *PASP*, 93, 5. https://doi.org/10.1086/130766
2. Melendez, M., et al. (2014). *MNRAS*, 443, 1358. https://doi.org/10.1093/mnras/stu1242
3. Kewley, L. J., et al. (2001). *ApJ*, 556, 121. https://doi.org/10.1086/321545
4. Kauffmann, G., et al. (2003). *MNRAS*. https://doi.org/10.48550/ARXIV.ASTRO-PH/0304239
5. **Martínez-Paredes, M., et al. (2023).** *MNRAS*, 525, 2916. https://doi.org/10.1093/mnras/stad2447
6. Ferland, G. J., et al. (2017). *CLOUDY v17.03*. https://doi.org/10.48550/arXiv.1705.10877
7. Bruzual, G. & Charlot, S. (2003). *MNRAS*, 344, 1000. https://doi.org/10.1046/j.1365-8711.2003.06897.x

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

The observational dataset belongs to the research group of Dra. Mariela Martínez-Paredes. The synthetic photoionization models are from the publicly available [3MdB database](https://sites.google.com/site/mexicanmillionmodels/).

---

<div align="center">

Made with 🔭 and too many late nights | Universidad Central de Venezuela, 2025

</div>
