"""Step 2 - Baseline models (Random Forest, SVR, Ridge) under three-fold LOTO,
mean signed error (bias) per fold, and correlation summaries."""
import itertools
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from common import DATA, FULL_COLS, RESULTS, SENSOR_COLS, TARGET, TOOLS

warnings.filterwarnings("ignore")
rmse = lambda y, p: float(np.sqrt(mean_squared_error(y, p)))

MODELS = {
    "Random Forest (36)": (lambda p: RandomForestRegressor(random_state=0, n_jobs=-1, **p),
                           {"n_estimators": [300], "max_depth": [None, 10], "min_samples_leaf": [1, 3],
                            "max_features": [0.33, 1.0]}),
    "SVR, RBF (36)": (lambda p: make_pipeline(StandardScaler(), SVR(**p)),
                      {"C": [10, 100, 1000], "gamma": ["scale", 0.01], "epsilon": [1.0, 5.0]}),
    "Ridge (36)": (lambda p: make_pipeline(StandardScaler(), Ridge(**p)), {"alpha": [0.1, 1, 10, 100]}),
}


def grid(g):
    keys = list(g)
    for v in itertools.product(*(g[k] for k in keys)):
        yield dict(zip(keys, v))


def main():
    df = pd.read_csv(DATA)
    rows = []
    for name, (make, g) in MODELS.items():
        for test_tool in TOOLS:
            train, test = df[df.tool != test_tool], df[df.tool == test_tool]
            best, best_score = None, np.inf
            for p in grid(g):   # inner LOTO between the two training tools
                score = np.mean([rmse(train[train.tool == v][TARGET],
                                      make(p).fit(train[train.tool != v][FULL_COLS], train[train.tool != v][TARGET])
                                      .predict(train[train.tool == v][FULL_COLS])) for v in train.tool.unique()])
                if score < best_score:
                    best, best_score = p, score
            pred = make(best).fit(train[FULL_COLS], train[TARGET]).predict(test[FULL_COLS])
            y = test[TARGET].values
            rows.append(dict(model=name, test_tool=test_tool, RMSE=rmse(y, pred), MAE=mean_absolute_error(y, pred),
                             R2=r2_score(y, pred), bias=float(np.mean(pred - y)), params=str(best)))
            print(f"{name:20s} {test_tool}: RMSE = {rows[-1]['RMSE']:.2f} um", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "baselines_by_fold.csv", index=False)

    # bias of the GBR and pass-number-only models
    t = pd.read_csv(RESULTS / "predictions.csv")
    t = t.assign(bias_full=t.pred_full - t.measured, bias_sensor=t.pred_sensor - t.measured,
                 bias_pass=t.pred_pass - t.measured)
    t.groupby("test_tool")[["bias_full", "bias_sensor", "bias_pass"]].mean().round(2).to_csv(RESULTS / "bias_by_fold.csv")

    # wear range of each tool (for nRMSE) and RMS correlations
    df.groupby("tool")[TARGET].agg(lambda s: s.max() - s.min()).rename("VB_range").to_csv(RESULTS / "vb_range_by_tool.csv")
    rms = [c for c in SENSOR_COLS if c.endswith("_rms")] + [TARGET]
    df[rms].corr(method="spearman").round(3).to_csv(RESULTS / "rms_correlation_all_tools.csv")
    df.groupby("tool")[rms].corr(method="spearman").round(3).to_csv(RESULTS / "rms_correlation_by_tool.csv")


if __name__ == "__main__":
    main()
