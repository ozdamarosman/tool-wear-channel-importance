"""Step 3 - Computation time of the four channel importance methods (one trained model per fold)."""
import time

import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import GradientBoostingRegressor

from common import CHANNEL_COLS, CHANNELS, DATA, FULL_COLS, N_PERM, RESULTS, TARGET


def median_time(fn, n):
    out = []
    for _ in range(n):
        t0 = time.perf_counter(); fn(); out.append(time.perf_counter() - t0)
    return float(np.median(out))


def main():
    df = pd.read_csv(DATA)
    sel = pd.read_csv(RESULTS / "selected_hyperparameters.csv")
    sel = sel[sel.model.str.contains("pass number")]
    rows = []
    for _, r in sel.iterrows():
        params = dict(n_estimators=int(r.n_estimators), max_depth=int(r.max_depth), learning_rate=float(r.learning_rate),
                      subsample=float(r.subsample), min_samples_leaf=int(r.min_samples_leaf))
        train, test = df[df.tool != r.test_tool], df[df.tool == r.test_tool]
        t0 = time.perf_counter()
        model = GradientBoostingRegressor(random_state=0, **params).fit(train[FULL_COLS], train[TARGET])
        t_fit = time.perf_counter() - t0
        X = test[FULL_COLS]
        rng = np.random.default_rng(0)

        def mdi():
            imp = model.feature_importances_
            return [imp[1 + i * 5: 6 + i * 5].sum() for i in range(7)]

        def tree_shap():
            return np.abs(shap.TreeExplainer(model).shap_values(X)).mean(0)

        def permutation():
            model.predict(X)
            for ch in CHANNELS:
                for _ in range(N_PERM):
                    Xp = X.copy(); Xp[CHANNEL_COLS[ch]] = X[CHANNEL_COLS[ch]].values[rng.permutation(len(X))]
                    model.predict(Xp)

        def ablation():
            for ch in CHANNELS:
                cols = [c for c in FULL_COLS if c not in CHANNEL_COLS[ch]]
                GradientBoostingRegressor(random_state=0, **params).fit(train[cols], train[TARGET]).predict(test[cols])

        rows.append(dict(test_tool=r.test_tool, fit_s=t_fit, MDI_s=median_time(mdi, 20),
                         TreeSHAP_s=median_time(tree_shap, 5), permutation_s=median_time(permutation, 3),
                         ablation_s=median_time(ablation, 1)))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "timing.csv", index=False)


if __name__ == "__main__":
    main()
