"""Step 6 - Sensitivity of the sensor benefit to the label budget and to nested feature selection.

Two departures from the main protocol, each compared with the pass-number-only model fitted on the
same training data, with the moving-block bootstrap of step 5:
  (a) few-shot: only every 20th pass of each training tool (passes 1, 21, ..., 301; 16 per tool) is
      kept, signal and label; the GBR is retuned with the same inner LOTO; the test tool is complete.
  (b) nested feature selection: the 35 sensor features are ranked by |Pearson r| with VB_max on the
      training tools, and a forward selection (up to 20 features) chooses the subset size that
      minimises the inner-LOTO RMSE of a Ridge model (alpha = 1, standardised inputs); the GBR is then
      tuned on the pass number plus the selected features. All passes are used.
Output: results/label_budget_selection.csv
"""
import itertools
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from common import DATA, FULL_COLS, GBR_GRID, RESULTS, SEEDS, SENSOR_COLS, TARGET, TOOLS

warnings.filterwarnings("ignore")
BLOCK, N_BOOT, BOOT_SEED, K_FEW = 20, 2000, 0, 20
df = pd.read_csv(DATA).sort_values(["tool", "pass_number"]).reset_index(drop=True)
rmse = lambda y, p: float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))
GRID = [dict(zip(GBR_GRID, v)) for v in itertools.product(*GBR_GRID.values())]


def inner(make, train, cols):
    return np.mean([rmse(train[train.tool == v][TARGET],
                         make().fit(train[train.tool != v][cols], train[train.tool != v][TARGET])
                         .predict(train[train.tool == v][cols])) for v in train.tool.unique()])


def tune_gbr(train, cols):
    sc = [inner(lambda p=p: GradientBoostingRegressor(random_state=0, **p), train, cols) for p in GRID]
    return GRID[int(np.argmin(sc))]


def select(train):
    r = train[SENSOR_COLS].corrwith(train[TARGET]).abs().fillna(0).sort_values(ascending=False)
    order = r.index.tolist()
    curve = [inner(lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)), train, order[:m]) for m in range(1, 21)]
    return order[:int(np.argmin(curve)) + 1]


res, log = {}, []
for scen in ["few-shot (every 20th pass)", "nested feature selection"]:
    for tool in TOOLS:
        tr, te = df[df.tool != tool], df[df.tool == tool]
        if scen.startswith("few"):
            tr = tr[(tr.pass_number - 1) % K_FEW == 0]; cols = FULL_COLS
        else:
            sel = select(tr); cols = ["pass_number"] + sel
        y = te[TARGET].values
        base = make_pipeline(PolynomialFeatures(2), LinearRegression()).fit(tr[["pass_number"]], tr[TARGET])
        p = tune_gbr(tr, cols)
        gb = [GradientBoostingRegressor(random_state=s, **p).fit(tr[cols], tr[TARGET]).predict(te[cols]) for s in SEEDS]
        res[(scen, tool)] = (np.atleast_2d(base.predict(te[["pass_number"]]) - y), np.array(gb) - y)
        log.append(dict(scenario=scen, test_tool=tool, n_train=len(tr), features=len(cols) - 1,
                        selected=";".join(cols[1:]) if not scen.startswith("few") else "all 35"))
        print(scen, tool, len(tr), len(cols) - 1, flush=True)

rmse_sm = lambda r, idx: float(np.mean(np.sqrt(np.mean(r[:, idx] ** 2, axis=1))))
rng = np.random.default_rng(BOOT_SEED); n = 315
draws = [{t: np.concatenate([np.arange(s, s + BLOCK) for s in rng.integers(0, n - BLOCK + 1, int(np.ceil(n / BLOCK)))])[:n]
          for t in TOOLS} for _ in range(N_BOOT)]
rows = []
for scen in ["few-shot (every 20th pass)", "nested feature selection"]:
    allidx = np.arange(n)
    row = dict(scenario=scen)
    point = {}
    for t in TOOLS:
        b, g = res[(scen, t)]
        row[f"RMSE_GBR_{t}"], row[f"RMSE_pass_{t}"] = rmse_sm(g, allidx), rmse_sm(b, allidx)
        point[t] = row[f"RMSE_GBR_{t}"] - row[f"RMSE_pass_{t}"]
    bt = {t: [] for t in TOOLS}; bm = []
    for d in draws:
        dd = {t: rmse_sm(res[(scen, t)][1], d[t]) - rmse_sm(res[(scen, t)][0], d[t]) for t in TOOLS}
        [bt[t].append(dd[t]) for t in TOOLS]; bm.append(np.mean(list(dd.values())))
    row.update(RMSE_GBR_mean=np.mean([row[f"RMSE_GBR_{t}"] for t in TOOLS]),
               RMSE_pass_mean=np.mean([row[f"RMSE_pass_{t}"] for t in TOOLS]),
               dRMSE_mean=np.mean(list(point.values())), CI_low_mean=np.percentile(bm, 2.5),
               CI_high_mean=np.percentile(bm, 97.5))
    for t in TOOLS:
        row[f"dRMSE_{t}"] = point[t]; row[f"CI_{t}"] = f"[{np.percentile(bt[t], 2.5):.2f}, {np.percentile(bt[t], 97.5):.2f}]"
    rows.append(row)
out = pd.DataFrame(rows).round(2)
out.to_csv(RESULTS / "label_budget_selection.csv", index=False)
pd.DataFrame(log).to_csv(RESULTS / "label_budget_selection_log.csv", index=False)
print(out.T.to_string())
