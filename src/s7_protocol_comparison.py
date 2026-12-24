"""Step 7 - Effect of the validation protocol (Section 4.6, Table 6) and the
tool-wise normalization and VB_avg checks reported in Sections 4.7 and 5.

The same gradient boosting regressor (one fixed configuration) is evaluated under
  * three-fold leave-one-tool-out (LOTO),
  * random 5-fold CV over the pooled passes of all tools,
  * random 5-fold CV within each tool,
for four input sets. Random splits are repeated with three partitions.
Outputs: results/protocol_comparison.csv, results/protocol_comparison_raw.csv,
         results/tool_normalization_loto.csv
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from common import DATA, RESULTS, SENSOR_COLS, TARGET, TOOLS

warnings.filterwarnings("ignore")
PARAMS = dict(n_estimators=400, max_depth=3, learning_rate=0.05, subsample=0.8, min_samples_leaf=3)
REPS = [0, 1, 2]
VIBX = [f"vib_x_{s}" for s in ["mean", "std", "rms", "kurtosis", "skewness"]]
SETS = {"full (pass+35)": ["pass_number"] + SENSOR_COLS,
        "sensors only (35)": SENSOR_COLS,
        "pass + VibX": ["pass_number"] + VIBX,
        "pass number only": None}


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def gbr(seed):
    return GradientBoostingRegressor(random_state=seed, **PARAMS)


def pass_model():
    return make_pipeline(StandardScaler(), PolynomialFeatures(2), LinearRegression())


def per_tool(df, pred, target=TARGET):
    return {t: rmse(df[target].values[df.tool.values == t], pred[df.tool.values == t]) for t in TOOLS}


def loto(df, cols, target=TARGET):
    y, pred = df[target].values, np.zeros(len(df))
    for t in TOOLS:
        tr, te = (df.tool != t).values, (df.tool == t).values
        if cols is None:
            pred[te] = pass_model().fit(df.loc[tr, ["pass_number"]], y[tr]).predict(df.loc[te, ["pass_number"]])
        else:
            pred[te] = np.mean([gbr(s).fit(df.loc[tr, cols], y[tr]).predict(df.loc[te, cols]) for s in REPS], 0)
    return per_tool(df, pred, target)


def random_cv(df, cols, within_tool, rep):
    y, pred = df[TARGET].values, np.zeros(len(df))
    groups = [np.where(df.tool.values == t)[0] for t in TOOLS] if within_tool else [np.arange(len(df))]
    X = df[["pass_number"]] if cols is None else df[cols]
    for idx in groups:
        for a, b in KFold(5, shuffle=True, random_state=rep).split(idx):
            tr, te = idx[a], idx[b]
            model = pass_model() if cols is None else gbr(rep)
            pred[te] = model.fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
    return per_tool(df, pred)


def main():
    df = pd.read_csv(DATA)
    rows = []
    for name, cols in SETS.items():
        rows += [dict(protocol="LOTO (3-fold)", model=name, tool=t, RMSE=v, rep=np.nan)
                 for t, v in loto(df, cols).items()]
        for proto, within in [("Random 5-fold, pooled", False), ("Random 5-fold, within tool", True)]:
            for rep in REPS:
                rows += [dict(protocol=proto, model=name, tool=t, RMSE=v, rep=rep)
                         for t, v in random_cv(df, cols, within, rep).items()]
        print(f"{name}: done", flush=True)
    raw = pd.DataFrame(rows)
    raw.to_csv(RESULTS / "protocol_comparison_raw.csv", index=False)
    summary = raw.groupby(["protocol", "model", "tool"]).RMSE.mean().unstack("tool")
    summary["mean"] = summary.mean(axis=1)
    summary.round(2).to_csv(RESULTS / "protocol_comparison.csv")
    print(summary.round(2).to_string())

    # tool-wise normalization against the first N (unlabelled) passes of each tool, and VB_avg target
    out = []
    for n in [10, 30, 50]:
        dn = df.copy()
        for t in TOOLS:
            m = dn.tool == t
            ref = dn.loc[m & (dn.pass_number <= n), SENSOR_COLS]
            dn.loc[m, SENSOR_COLS] = (dn.loc[m, SENSOR_COLS] - ref.mean()) / ref.std().replace(0, 1)
        for name in ["full (pass+35)", "pass + VibX", "sensors only (35)"]:
            out.append(dict(setting=f"tool-normalized (first {n} passes), {name}", **loto(dn, SETS[name])))
    out.append(dict(setting="raw features, full (pass+35), target VB_avg",
                    **loto(df, SETS["full (pass+35)"], target="VB_avg")))
    norm = pd.DataFrame(out).set_index("setting")
    norm["mean"] = norm.mean(axis=1)
    norm.round(2).to_csv(RESULTS / "tool_normalization_loto.csv")
    print(norm.round(2).to_string())


if __name__ == "__main__":
    main()
