"""Step 1 - Three-fold leave-one-tool-out (LOTO) evaluation and channel importance.

For each held-out tool (c1, c4, c6):
  * pass-number-only reference model (2nd-order polynomial regression)
  * GBR with sensor features only (35) and with pass number + sensors (36);
    hyperparameters chosen by an inner LOTO over the two training tools
  * channel ablation (leave-one-channel-out, single channel + pass number, group removal)
  * channel-grouped permutation importance (30 repeats)
  * MDI and TreeSHAP channel importance
Outputs are written to results/.
"""
import itertools
import warnings

import numpy as np
import pandas as pd
import shap
from scipy.stats import kendalltau, spearmanr
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from common import (CHANNEL_COLS, CHANNELS, CHANNEL_PREFIX, DATA, FULL_COLS, GBR_GRID, GROUPS, N_PERM,
                    RESULTS, SEEDS, SENSOR_COLS, STATS, TARGET, TOOLS)

warnings.filterwarnings("ignore")


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def gbr(params, seed):
    return GradientBoostingRegressor(random_state=seed, **params)


def grid():
    keys = list(GBR_GRID)
    for values in itertools.product(*(GBR_GRID[k] for k in keys)):
        yield dict(zip(keys, values))


def inner_selection(train, cols):
    """Select hyperparameters with LOTO between the two training tools only."""
    best, best_score = None, np.inf
    for params in grid():
        scores = []
        for val_tool in train.tool.unique():
            a, b = train[train.tool != val_tool], train[train.tool == val_tool]
            scores.append(rmse(b[TARGET], gbr(params, 0).fit(a[cols], a[TARGET]).predict(b[cols])))
        if np.mean(scores) < best_score:
            best, best_score = params, np.mean(scores)
    return best


def fit_seeds(train, test, cols, params):
    models = [gbr(params, s).fit(train[cols], train[TARGET]) for s in SEEDS]
    pred = np.mean([m.predict(test[cols]) for m in models], axis=0)
    rmses = [rmse(test[TARGET], m.predict(test[cols])) for m in models]
    return pred, models, rmses


def main():
    df = pd.read_csv(DATA)
    perf, ablation, permutation, importance, predictions, selected = [], [], [], [], [], []
    mdi_cells, shap_cells = [], []

    for test_tool in TOOLS:
        train, test = df[df.tool != test_tool], df[df.tool == test_tool]
        y = test[TARGET].values
        print(f"=== test tool {test_tool} ===", flush=True)

        # pass-number-only reference
        base = make_pipeline(PolynomialFeatures(2), LinearRegression()).fit(train[["pass_number"]], train[TARGET])
        p_pass = base.predict(test[["pass_number"]])
        perf.append(dict(test_tool=test_tool, model="Pass number only (polynomial)", RMSE=rmse(y, p_pass),
                         MAE=mean_absolute_error(y, p_pass), R2=r2_score(y, p_pass), seed_std=0.0))

        for name, cols in [("GBR sensors only (35)", SENSOR_COLS), ("GBR pass number + sensors (36)", FULL_COLS)]:
            params = inner_selection(train, cols)
            selected.append(dict(test_tool=test_tool, model=name, **params))
            pred, models, rmses = fit_seeds(train, test, cols, params)
            perf.append(dict(test_tool=test_tool, model=name, RMSE=float(np.mean(rmses)),
                             MAE=mean_absolute_error(y, pred), R2=r2_score(y, pred), seed_std=float(np.std(rmses))))
            print(f"  {name}: RMSE = {np.mean(rmses):.2f} um  {params}", flush=True)
            if cols is FULL_COLS:
                main_params, main_models, main_rmse, p_full = params, models, float(np.mean(rmses)), pred
            else:
                p_sensor = pred
        predictions.append(pd.DataFrame(dict(test_tool=test_tool, pass_number=test.pass_number.values, measured=y,
                                             pred_full=p_full, pred_sensor=p_sensor, pred_pass=p_pass)))

        # ablation with the hyperparameters of the full model (no retuning)
        def abl(cols):
            return float(np.mean(fit_seeds(train, test, cols, main_params)[2]))
        for ch in CHANNELS:
            ablation.append(dict(test_tool=test_tool, scheme="leave_one_channel_out", channel=ch,
                                 RMSE=abl([c for c in FULL_COLS if c not in CHANNEL_COLS[ch]]), RMSE_full=main_rmse))
            ablation.append(dict(test_tool=test_tool, scheme="single_channel_plus_pass", channel=ch,
                                 RMSE=abl(["pass_number"] + CHANNEL_COLS[ch]), RMSE_full=main_rmse))
        for group, chs in GROUPS.items():
            drop = [c for ch in chs for c in CHANNEL_COLS[ch]]
            ablation.append(dict(test_tool=test_tool, scheme="group_removed", channel=group,
                                 RMSE=abl([c for c in FULL_COLS if c not in drop]), RMSE_full=main_rmse))

        # grouped permutation importance
        rng = np.random.default_rng(42)
        X = test[FULL_COLS].copy()
        for ch in CHANNELS:
            increases = []
            for _ in range(N_PERM):
                Xp = X.copy()
                Xp[CHANNEL_COLS[ch]] = X[CHANNEL_COLS[ch]].values[rng.permutation(len(Xp))]
                pp = np.mean([m.predict(Xp) for m in main_models], axis=0)
                increases.append(rmse(y, pp) - rmse(y, np.mean([m.predict(X) for m in main_models], axis=0)))
            permutation.append(dict(test_tool=test_tool, channel=ch, dRMSE=np.mean(increases),
                                    dRMSE_std=np.std(increases)))

        # MDI and TreeSHAP
        mdi = pd.Series(np.mean([m.feature_importances_ for m in main_models], axis=0), index=FULL_COLS)
        sv = pd.Series(np.mean([np.abs(shap.TreeExplainer(m).shap_values(X)).mean(axis=0) for m in main_models],
                               axis=0), index=FULL_COLS)
        for ch in CHANNELS:
            importance.append(dict(test_tool=test_tool, channel=ch, MDI=mdi[CHANNEL_COLS[ch]].sum(),
                                   TreeSHAP=sv[CHANNEL_COLS[ch]].sum()))
        importance.append(dict(test_tool=test_tool, channel="pass_number", MDI=mdi["pass_number"],
                               TreeSHAP=sv["pass_number"]))
        mdi_cells.append([[mdi[f"{p}_{s}"] for s in STATS] for p in CHANNEL_PREFIX])
        shap_cells.append([[sv[f"{p}_{s}"] for s in STATS] for p in CHANNEL_PREFIX])

    # ---- save ----
    perf = pd.DataFrame(perf); perf.to_csv(RESULTS / "performance_by_fold.csv", index=False)
    pd.DataFrame(selected).to_csv(RESULTS / "selected_hyperparameters.csv", index=False)
    pd.concat(predictions).to_csv(RESULTS / "predictions.csv", index=False)
    abl_df = pd.DataFrame(ablation); abl_df["dRMSE"] = abl_df.RMSE - abl_df.RMSE_full
    abl_df.to_csv(RESULTS / "ablation_by_fold.csv", index=False)
    perm = pd.DataFrame(permutation); perm.to_csv(RESULTS / "permutation_by_fold.csv", index=False)
    imp = pd.DataFrame(importance); imp.to_csv(RESULTS / "mdi_shap_by_fold.csv", index=False)
    pd.DataFrame(np.mean(mdi_cells, 0), index=CHANNELS, columns=STATS).to_csv(RESULTS / "heatmap_mdi.csv")
    pd.DataFrame(np.mean(shap_cells, 0), index=CHANNELS, columns=STATS).to_csv(RESULTS / "heatmap_shap.csv")

    # channel importance by four methods (fold mean, negatives set to 0, normalized)
    k = imp[imp.channel != "pass_number"].groupby("channel")[["MDI", "TreeSHAP"]].mean()
    k["Grouped permutation"] = perm.groupby("channel").dRMSE.mean().clip(lower=0)
    k["Leave-one-channel-out ablation"] = abl_df[abl_df.scheme == "leave_one_channel_out"].groupby("channel").dRMSE.mean().clip(lower=0)
    k = (k.loc[CHANNELS] / k.loc[CHANNELS].sum())
    k.round(4).to_csv(RESULTS / "channel_importance_four_methods.csv")
    agree = [dict(method_1=a, method_2=b, spearman=spearmanr(k[a], k[b])[0], kendall=kendalltau(k[a], k[b])[0])
             for a, b in itertools.combinations(k.columns, 2)]
    pd.DataFrame(agree).round(3).to_csv(RESULTS / "method_rank_agreement.csv", index=False)
    stab = imp[imp.channel != "pass_number"].pivot(index="channel", columns="test_tool", values="MDI").loc[CHANNELS]
    (stab / stab.sum()).round(4).to_csv(RESULTS / "mdi_weights_by_fold.csv")

    pd.set_option("display.width", 160)
    print(perf.groupby("model", sort=False)[["RMSE", "MAE", "R2"]].agg(["mean", "std"]).round(2))


if __name__ == "__main__":
    main()
