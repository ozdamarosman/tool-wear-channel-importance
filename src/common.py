"""Shared settings for all analysis scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "phm2010_pass_features.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

TARGET = "VB_max"                      # maximum flank wear over the three flutes (um)
TOOLS = ["c1", "c4", "c6"]             # labelled tools of the PHM 2010 dataset
SEEDS = [0, 1, 2]                      # random seeds for the final models
N_PERM = 30                            # repeats of the grouped permutation

CHANNEL_PREFIX = ["force_x", "force_y", "force_z", "vib_x", "vib_y", "vib_z", "ae_rms"]
CHANNELS = ["Fx", "Fy", "Fz", "VibX", "VibY", "VibZ", "AE"]
STATS = ["mean", "std", "rms", "kurtosis", "skewness"]
CHANNEL_COLS = {ch: [f"{p}_{s}" for s in STATS] for ch, p in zip(CHANNELS, CHANNEL_PREFIX)}
SENSOR_COLS = [c for ch in CHANNELS for c in CHANNEL_COLS[ch]]          # 35 sensor features
FULL_COLS = ["pass_number"] + SENSOR_COLS                               # 36 features
GROUPS = {"Force": ["Fx", "Fy", "Fz"], "Vibration": ["VibX", "VibY", "VibZ"], "AE": ["AE"]}

# Hyperparameter grid for the gradient boosting regressor (selected by inner LOTO)
GBR_GRID = {"n_estimators": [200, 400], "max_depth": [3, 5],
            "learning_rate": [0.05, 0.1], "subsample": [0.8, 1.0],
            "min_samples_leaf": [3]}
