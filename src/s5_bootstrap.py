"""Step 5 - Uncertainty of the model comparisons (moving-block bootstrap).

Residuals of consecutive passes on one wear trajectory are strongly autocorrelated, so per-pass paired
tests are not valid. Instead, the residual series of each held-out tool is resampled with a moving-block
bootstrap (block length 20 passes, 2,000 resamples), using the same block draws for all models (paired).
For each comparison the RMSE difference is computed per fold and as the mean over the three folds,
which is the summary statistic of Table 2. For seeded models (GBR) the RMSE is averaged over the three
seeds in every resample, so the point estimates equal those of Tables 2 and 5.

Requires results/selected_hyperparameters.csv (step 1) and results/baselines_by_fold.csv (step 2).
Output: results/bootstrap_comparisons.csv
"""
import ast
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR

from common import CHANNEL_COLS, FULL_COLS, RESULTS, SEEDS, SENSOR_COLS, TARGET, TOOLS, DATA

warnings.filterwarnings("ignore")
BLOCK, N_BOOT, BOOT_SEED = 20, 2000, 0

df = pd.read_csv(DATA).sort_values(["tool", "pass_number"]).reset_index(drop=True)
hp = pd.read_csv(RESULTS / "selected_hyperparameters.csv")
bl = pd.read_csv(RESULTS / "baselines_by_fold.csv")


def gbr_params(tool, model):
    r = hp[(hp.test_tool == tool) & (hp.model == model)].iloc[0]
    p = {k: r[k] for k in ["n_estimators", "max_depth", "learning_rate", "subsample", "min_samples_leaf"]}
    return {k: (int(v) if k in ("n_estimators", "max_depth", "min_samples_leaf") else float(v)) for k, v in p.items()}


FULL = "GBR pass number + sensors (36)"
OTHER = {"Random Forest (36)": lambda p: RandomForestRegressor(random_state=0, n_jobs=-1, **p),
         "SVR, RBF (36)": lambda p: make_pipeline(StandardScaler(), SVR(**p)),
         "Ridge (36)": lambda p: make_pipeline(StandardScaler(), Ridge(**p))}
REDUCED = {"Pass number + VibX only": ["pass_number"] + CHANNEL_COLS["VibX"],
           "Pass number + VibZ only": ["pass_number"] + CHANNEL_COLS["VibZ"],
           "Pass number + VibY only": ["pass_number"] + CHANNEL_COLS["VibY"],
           "Without vibration channels": [c for c in FULL_COLS if c not in sum((CHANNEL_COLS[c] for c in
                                                                                ["VibX", "VibY", "VibZ"]), [])]}

# ---- residuals per model, tool and seed: res[model][tool] = array (n_seeds, 315)
res, y_by_tool = {}, {}
for tool in TOOLS:
    tr, te = df[df.tool != tool], df[df.tool == tool]
    y = te[TARGET].values; y_by_tool[tool] = y
    add = lambda m, preds: res.setdefault(m, {}).__setitem__(tool, np.atleast_2d(np.asarray(preds) - y))
    add("Pass number only (polynomial)",
        make_pipeline(PolynomialFeatures(2), LinearRegression()).fit(tr[["pass_number"]], tr[TARGET])
        .predict(te[["pass_number"]]))
    for name, cols in [("GBR sensors only (35)", SENSOR_COLS), (FULL, FULL_COLS)]:
        p = gbr_params(tool, name)
        add(name, [GradientBoostingRegressor(random_state=s, **p).fit(tr[cols], tr[TARGET]).predict(te[cols])
                   for s in SEEDS])
    for name, make in OTHER.items():
        p = ast.literal_eval(bl[(bl.model == name) & (bl.test_tool == tool)].params.iloc[0])
        add(name, make(p).fit(tr[FULL_COLS], tr[TARGET]).predict(te[FULL_COLS]))
    p_full = gbr_params(tool, FULL)           # reduced models use the full model's hyperparameters (Table 5)
    for name, cols in REDUCED.items():
        add(name, [GradientBoostingRegressor(random_state=s, **p_full).fit(tr[cols], tr[TARGET]).predict(te[cols])
                   for s in SEEDS])
    print(f"fitted fold {tool}", flush=True)


def rmse_seedmean(r, idx):
    return float(np.mean(np.sqrt(np.mean(r[:, idx] ** 2, axis=1))))


rng = np.random.default_rng(BOOT_SEED)
n = len(y_by_tool[TOOLS[0]])
draws = []
for _ in range(N_BOOT):
    starts = rng.integers(0, n - BLOCK + 1, size=(len(TOOLS), int(np.ceil(n / BLOCK))))
    draws.append({t: np.concatenate([np.arange(s, s + BLOCK) for s in starts[i]])[:n] for i, t in enumerate(TOOLS)})
full_idx = {t: np.arange(n) for t in TOOLS}

COMPARISONS = ([(m, "Pass number only (polynomial)") for m in [FULL, "GBR sensors only (35)", *OTHER]] +
               [(m, FULL) for m in REDUCED] + [("Random Forest (36)", FULL)])
rows = []
for m, ref in COMPARISONS:
    point = {t: rmse_seedmean(res[m][t], full_idx[t]) - rmse_seedmean(res[ref][t], full_idx[t]) for t in TOOLS}
    boot = {t: [] for t in TOOLS}; boot_mean = []
    for d in draws:
        dd = {t: rmse_seedmean(res[m][t], d[t]) - rmse_seedmean(res[ref][t], d[t]) for t in TOOLS}
        for t in TOOLS:
            boot[t].append(dd[t])
        boot_mean.append(np.mean(list(dd.values())))
    row = dict(model=m, reference=ref, dRMSE_mean=np.mean(list(point.values())),
               CI_low_mean=np.percentile(boot_mean, 2.5), CI_high_mean=np.percentile(boot_mean, 97.5))
    for t in TOOLS:
        row[f"dRMSE_{t}"] = point[t]
        row[f"CI_low_{t}"], row[f"CI_high_{t}"] = np.percentile(boot[t], 2.5), np.percentile(boot[t], 97.5)
    rows.append(row)
out = pd.DataFrame(rows).round(2)
out.to_csv(RESULTS / "bootstrap_comparisons.csv", index=False)
print(out.to_string(index=False))
