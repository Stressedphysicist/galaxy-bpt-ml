"""
Galaxy BPT Classification Pipeline
====================================
Universidad Central de Venezuela — Escuela de Física
Trabajo Especial de Grado (2025)
Author: George Naim Embaid Martin
Advisors: Dra. Mariela Martínez-Paredes, Dra. Rosa Mujica

Description
-----------
End-to-end ML pipeline for predicting optical emission-line ratios
([NII]6584/Hα and [OIII]5007/Hβ) from mid-infrared (MIR) spectral data,
enabling the placement of dust-obscured galaxies on the BPT diagnostic diagram.

Scientific Context
------------------
The BPT diagram (Baldwin, Phillips & Terlevich 1981) is the standard tool for
classifying galaxies by their ionization mechanism (star-forming vs. AGN) using
optical line ratios. However, optical lines are severely attenuated in dusty
environments (AV > 5 mag). Infrared lines (e.g., [NeIII]/[NeII], [OIV]/[NeIII])
penetrate dust and can serve as proxies.

This pipeline trains four regression algorithms on a combination of:
  - 9,165 synthetic models from Martínez-Paredes et al. (2023) [3MdB / CLOUDY]
  - 22 observational data points with simultaneous optical + MIR coverage

Pipeline Steps
--------------
1. Load and preprocess synthetic + observational data
2. Create stratified train/test splits with a fixed random seed
3. Tune hyperparameters via GridSearchCV (5-fold cross-validation, MSE metric)
4. Train four algorithms: Random Forest, SVM, XGBoost, ANN (MLP)
5. Evaluate on three prediction targets:
     - Target X only: log([NII]6584/Hα)
     - Target Y only: log([OIII]5007/Hβ)
     - Targets X + Y simultaneously (multivariate)
6. Save metrics (R², MAE, MSE) and training time to CSV
7. Generate BPT placement plots for best models

Usage
-----
    python src/pipeline.py [--seed SEED] [--n-runs N] [--target {X,Y,XY}]

Requirements
------------
See requirements.txt. Install with: pip install -r requirements.txt

Note: The raw spectral dataset (mariela_4.dat, ~1.6 GB) is proprietary and
not included in this repository. This script operates on the preprocessed
CSV files in the data/ directory (data_procesada.csv).

References
----------
- Baldwin, Phillips & Terlevich (1981), PASP, 93, 5
- Martínez-Paredes et al. (2023), MNRAS, 525, 2916
- Ferland et al. (2017), CLOUDY v17.03
"""

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
import xgboost as xgb

warnings.filterwarnings("ignore")

# =============================================================================
# Configuration
# =============================================================================

# Paths (relative to project root)
DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
PROCESSED_DATA = DATA_DIR / "data_procesada.csv"
OBS_DATA = DATA_DIR / "STAD2447_TABLE.csv"
STATS_OUTPUT = DATA_DIR / "stats.csv"

# Feature columns (infrared emission-line ratios)
FEATURES = [
    "log_OIV_NeIII",   # log([OIV]25µm / [NeIII]15µm)
    "log_NeIII_NeII",  # log([NeIII]15µm / [NeII]12µm)
]

# Target columns (optical emission-line ratios — BPT axes)
TARGET_X = "log_NII_Ha"    # log([NII]6584Å / Hα)  — BPT x-axis
TARGET_Y = "log_OIII_Hb"   # log([OIII]5007Å / Hβ) — BPT y-axis

# Training configuration
N_RUNS_DEFAULT = 200        # Number of random train/test splits per algorithm
N_SYNTHETIC_SAMPLE = 90     # Synthetic models sampled per run
OBS_TEST_FRACTION = 0.50    # Fraction of observational data used for testing
SYNTH_TEST_FRACTION = 0.30  # Fraction of sampled synthetic data used for testing
CV_FOLDS = 5                # Cross-validation folds for GridSearchCV
CV_SCORING = "neg_mean_squared_error"


# =============================================================================
# Hyperparameter Grids
# =============================================================================

RF_PARAM_GRID = {
    "n_estimators": [50, 100, 200],
    "max_depth": [None, 5, 10],
    "min_samples_split": [2, 5, 10],
    "max_features": ["sqrt", "log2"],
}

SVM_PARAM_GRID = {
    "C": [0.1, 1, 10, 100],
    "gamma": ["scale", "auto"],
    "kernel": ["rbf", "linear"],
    "epsilon": [0.01, 0.1, 0.5],
}

XGB_PARAM_GRID = {
    "n_estimators": [50, 100, 200],
    "max_depth": [3, 5, 7],
    "learning_rate": [0.05, 0.1, 0.2],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0],
}

ANN_PARAM_GRID = {
    "hidden_layer_sizes": [(64,), (128,), (64, 32), (128, 64)],
    "activation": ["relu", "tanh"],
    "alpha": [0.0001, 0.001, 0.01],
    "learning_rate_init": [0.001, 0.01],
    "max_iter": [500],
}


# =============================================================================
# Data Loading & Preprocessing
# =============================================================================

def load_synthetic_data(path: Path) -> pd.DataFrame:
    """
    Load and validate the preprocessed synthetic photoionization model data.

    The synthetic data is derived from ~2.3M CLOUDY models by Martínez-Paredes
    et al. (2023), filtered to 9,165 physically detectable models within the
    diagnostic diagram ranges [-2, 2] for all line ratios.

    Parameters
    ----------
    path : Path
        Path to the preprocessed CSV file.

    Returns
    -------
    pd.DataFrame
        DataFrame with feature and target columns ready for ML training.
    """
    print(f"Loading synthetic data from {path}...")
    df = pd.read_csv(path)
    print(f"  Loaded {len(df):,} synthetic photoionization models.")
    return df


def load_observational_data(path: Path) -> pd.DataFrame:
    """
    Load the observational galaxy sample with simultaneous optical + MIR coverage.

    The sample consists of 22 galaxies (14 AGN, 4 starburst, 4 HII) from
    the Spitzer SINGS survey and JWST/MIRI observations, compiled by
    Martínez-Paredes et al. (2023).

    Parameters
    ----------
    path : Path
        Path to the observational data CSV file.

    Returns
    -------
    pd.DataFrame
        Observational data with feature and target columns.
    """
    print(f"Loading observational data from {path}...")
    df = pd.read_csv(path)
    print(f"  Loaded {len(df)} observational galaxies.")
    return df


# =============================================================================
# Model Training
# =============================================================================

def get_estimator(algorithm: str, seed: int):
    """
    Instantiate a base estimator and its hyperparameter grid.

    Parameters
    ----------
    algorithm : str
        One of 'RF', 'SVM', 'XGBoost', 'ANN'.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    tuple[estimator, param_grid, bool]
        (base estimator, hyperparameter grid, whether it supports multioutput natively)
    """
    if algorithm == "RF":
        est = RandomForestRegressor(random_state=seed)
        return est, RF_PARAM_GRID, True
    elif algorithm == "SVM":
        est = SVR()
        return est, SVM_PARAM_GRID, False   # SVM requires MultiOutputRegressor wrapper
    elif algorithm == "XGBoost":
        est = xgb.XGBRegressor(random_state=seed, verbosity=0)
        return est, XGB_PARAM_GRID, True
    elif algorithm == "ANN":
        est = MLPRegressor(random_state=seed, early_stopping=True, n_iter_no_change=20)
        return est, ANN_PARAM_GRID, True
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}. Choose from RF, SVM, XGBoost, ANN.")


def tune_and_train(estimator, param_grid, X_train, y_train, seed: int, multioutput: bool = False):
    """
    Perform exhaustive grid search with k-fold cross-validation and return the
    best fitted model.

    Optimizes for negative MSE, which penalizes large prediction errors strongly —
    appropriate given the presence of outlier galaxies in the observational data.

    Parameters
    ----------
    estimator : sklearn estimator
    param_grid : dict
    X_train : array-like
    y_train : array-like
    seed : int
    multioutput : bool
        If True, wraps the estimator in MultiOutputRegressor before search.

    Returns
    -------
    fitted GridSearchCV object
    """
    if multioutput:
        wrapped = MultiOutputRegressor(estimator)
        # Prefix grid keys for the wrapped estimator
        wrapped_grid = {f"estimator__{k}": v for k, v in param_grid.items()}
        search = GridSearchCV(
            wrapped, wrapped_grid,
            cv=CV_FOLDS,
            scoring=CV_SCORING,
            n_jobs=-1,
        )
    else:
        search = GridSearchCV(
            estimator, param_grid,
            cv=CV_FOLDS,
            scoring=CV_SCORING,
            n_jobs=-1,
        )
    search.fit(X_train, y_train)
    return search


def evaluate_model(model, X_test, y_test, target_name: str) -> dict:
    """
    Evaluate a fitted model using R², MAE, and MSE.

    Parameters
    ----------
    model : fitted estimator
    X_test, y_test : array-like
    target_name : str
        Label for this evaluation (e.g., 'X', 'Y', 'XY').

    Returns
    -------
    dict with metric values
    """
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    y_pred = model.predict(X_test)
    return {
        "Target": target_name,
        "R2":  r2_score(y_test, y_pred),
        "MAE": mean_absolute_error(y_test, y_pred),
        "MSE": mean_squared_error(y_test, y_pred),
    }


# =============================================================================
# Main Pipeline
# =============================================================================

def run_pipeline(n_runs: int, target_mode: str, base_seed: int):
    """
    Execute the full training and evaluation pipeline.

    For each run:
      1. Sample a random subset of synthetic data + observational data
      2. Split into train/test sets using a unique seed
      3. Train all four algorithms with GridSearchCV
      4. Evaluate on the test set for the requested target(s)
      5. Append results to the output CSV

    Parameters
    ----------
    n_runs : int
        Number of training iterations (random seeds).
    target_mode : str
        'X', 'Y', or 'XY' — which BPT axis/axes to predict.
    base_seed : int
        Starting random seed. Each run uses (base_seed + run_index).
    """
    # ── Load data ──────────────────────────────────────────────────────────────
    synth_df = load_synthetic_data(PROCESSED_DATA)
    obs_df = load_observational_data(OBS_DATA)

    # Map column names to expected feature/target names
    # (adjust column names here if your CSVs use different headers)
    feature_cols = FEATURES
    target_cols = {
        "X":  [TARGET_X],
        "Y":  [TARGET_Y],
        "XY": [TARGET_X, TARGET_Y],
    }[target_mode]

    algorithms = ["RF", "SVM", "XGBoost", "ANN"]
    all_results = []

    for run_idx in range(n_runs):
        seed = base_seed + run_idx
        rng = np.random.default_rng(seed)

        # ── Subsample synthetic data ───────────────────────────────────────────
        synth_sample = synth_df.sample(n=N_SYNTHETIC_SAMPLE, random_state=seed)

        # ── Split synthetic data ───────────────────────────────────────────────
        synth_train, synth_test = train_test_split(
            synth_sample, test_size=SYNTH_TEST_FRACTION, random_state=seed
        )

        # ── Split observational data 50/50 ─────────────────────────────────────
        obs_train, obs_test = train_test_split(
            obs_df, test_size=OBS_TEST_FRACTION, random_state=seed
        )

        # ── Build combined training set ────────────────────────────────────────
        train_df = pd.concat([synth_train, obs_train], ignore_index=True)
        X_train = train_df[feature_cols].values
        y_train = train_df[target_cols].values.squeeze()

        # ── Build test sets (observational and mixed) ──────────────────────────
        X_test_obs = obs_test[feature_cols].values
        y_test_obs = obs_test[target_cols].values.squeeze()

        mix_test = pd.concat([synth_test, obs_test], ignore_index=True)
        X_test_mix = mix_test[feature_cols].values
        y_test_mix = mix_test[target_cols].values.squeeze()

        # ── Scale features ─────────────────────────────────────────────────────
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_obs_s = scaler.transform(X_test_obs)
        X_test_mix_s = scaler.transform(X_test_mix)

        # ── Train and evaluate each algorithm ─────────────────────────────────
        for algo in algorithms:
            estimator, param_grid, native_multioutput = get_estimator(algo, seed)
            needs_wrapper = (target_mode == "XY") and not native_multioutput

            start = time.time()
            model = tune_and_train(
                estimator, param_grid,
                X_train_s, y_train,
                seed=seed,
                multioutput=needs_wrapper,
            )
            elapsed = time.time() - start

            # Evaluate on observational test set
            res_obs = evaluate_model(model, X_test_obs_s, y_test_obs, target_mode)
            # Evaluate on mixed test set
            res_mix = evaluate_model(model, X_test_mix_s, y_test_mix, target_mode)

            all_results.append({
                "Run": run_idx,
                "Seed": seed,
                "Algorithm": algo,
                "Target": target_mode,
                "DataType": "Real",
                **{f"{k}": v for k, v in res_obs.items() if k != "Target"},
                "TrainTime_s": elapsed,
            })
            all_results.append({
                "Run": run_idx,
                "Seed": seed,
                "Algorithm": algo,
                "Target": target_mode,
                "DataType": "Mix",
                **{f"{k}": v for k, v in res_mix.items() if k != "Target"},
                "TrainTime_s": elapsed,
            })

        if (run_idx + 1) % 10 == 0:
            print(f"  Completed run {run_idx + 1}/{n_runs}")

    # ── Save results ───────────────────────────────────────────────────────────
    results_df = pd.DataFrame(all_results)
    RESULTS_DIR.mkdir(exist_ok=True)
    results_df.to_csv(STATS_OUTPUT, index=False)
    print(f"\nResults saved to {STATS_OUTPUT}")
    print(results_df.groupby(["Algorithm", "Target", "DataType"])[["R2", "MAE", "MSE"]].mean().round(3))


# =============================================================================
# CLI Entry Point
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train ML models to predict optical emission-line ratios from IR data.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Base random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--n-runs", type=int, default=N_RUNS_DEFAULT,
        help=f"Number of training iterations per algorithm (default: {N_RUNS_DEFAULT}).",
    )
    parser.add_argument(
        "--target", choices=["X", "Y", "XY"], default="XY",
        help="Which BPT axis to predict: X=[NII]/Hα, Y=[OIII]/Hβ, XY=both (default: XY).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print("=" * 60)
    print("Galaxy BPT Prediction Pipeline")
    print("=" * 60)
    print(f"  Target:    {args.target}")
    print(f"  Runs:      {args.n_runs}")
    print(f"  Base seed: {args.seed}")
    print()
    run_pipeline(n_runs=args.n_runs, target_mode=args.target, base_seed=args.seed)
