"""Step 4 - Manuscript figures (Fig1-Fig6) as PNG (300 dpi), TIFF (600 dpi) and vector PDF."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

from common import CHANNELS, DATA, FIGURES, RESULTS, SENSOR_COLS, TOOLS

available = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"] if f in available), "DejaVu Sans")
plt.rcParams.update({"font.family": FONT, "font.size": 8, "axes.titlesize": 8.5, "legend.fontsize": 7,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.0})
W = 174 / 25.4          # full page width (174 mm) in inches


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=300)
    fig.savefig(FIGURES / f"{name}.tif", dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    fig.savefig(FIGURES / f"{name}.pdf")
    plt.close(fig)


def fig1_workflow():
    fig, ax = plt.subplots(figsize=(W * 0.72, W * 0.86)); ax.set_xlim(0, 10); ax.set_ylim(0, 13); ax.axis("off")

    def box(x, y, w, h, title, sub, fc="#e8f1fb", ec="#1f5fa8"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.15", fc=fc, ec=ec, lw=1.2))
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=7.5, weight="bold", color="#0b3d75")
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=6.2, color="#0b3d75")

    def arrow(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", lw=1.1, color="#333"))

    box(0.3, 11.6, 3.0, 1.1, "Force", "Fx, Fy, Fz"); box(3.5, 11.6, 3.0, 1.1, "Vibration", "VibX, VibY, VibZ")
    box(6.7, 11.6, 3.0, 1.1, "Acoustic emission", "AE_RMS")
    ax.text(5, 12.85, "PHM 2010 milling dataset · tools c1, c4, c6 (315 passes each)", ha="center", fontsize=7, color="#444")
    for x, xt in ((1.8, 3.0), (5.0, 5.0), (8.2, 7.0)): arrow(x, 11.55, xt, 10.85)
    box(1.5, 9.7, 7.0, 1.1, "Feature extraction", "5 statistics × 7 channels = 35 sensor features + pass number")
    arrow(5, 9.65, 5, 9.05)
    box(1.5, 7.9, 7.0, 1.1, "Three-fold leave-one-tool-out validation",
        "outer: test c1 / c4 / c6 · inner LOTO for hyperparameters · 3 seeds")
    arrow(5, 7.85, 5, 7.25)
    box(1.5, 6.1, 7.0, 1.1, "Gradient boosting regressor", "compared with pass-number-only, sensor-only, RF, SVR, Ridge")
    for x in (1.45, 3.85, 6.25, 8.65): arrow(5, 6.05, x, 5.25)
    for x, t, s in [(0.3, "MDI", "impurity"), (2.7, "Permutation", "grouped by channel"),
                    (5.1, "TreeSHAP", "mean |SHAP|"), (7.5, "Ablation", "drop / keep / group")]:
        box(x, 4.1, 2.3, 1.1, t, s, fc="#fdf1e6", ec="#c0661b")
    for x in (1.45, 3.85, 6.25, 8.65): arrow(x, 4.05, 5, 3.25)
    box(1.5, 2.1, 7.0, 1.1, "Agreement and stability analysis",
        "rank correlation between methods · variation across folds · feature correlation")
    arrow(5, 2.05, 5, 1.45)
    box(1.5, 0.3, 7.0, 1.1, "Sensor reduction recommendation",
        "minimum channel set with accuracy equal to the full model", fc="#e6f4e6", ec="#2e7d32")
    fig.tight_layout(); save(fig, "Fig1")


def fig2_predictions():
    t = pd.read_csv(RESULTS / "predictions.csv"); perf = pd.read_csv(RESULTS / "performance_by_fold.csv")
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.35), sharey=True)
    for a, tt in zip(ax, TOOLS):
        d = t[t.test_tool == tt]
        a.plot(d.pass_number, d.measured, "k-", lw=1.7, label="Measured VB$_{max}$")
        a.plot(d.pass_number, d.pred_full, "-", color="#1f77b4", lw=1, label="GBR (pass number + sensors)")
        a.plot(d.pass_number, d.pred_pass, "--", color="#d62728", lw=1, label="Pass-number-only model")
        r = perf[(perf.test_tool == tt) & perf.model.str.contains("pass number \\+")].RMSE.iloc[0]
        a.set_title(f"Test tool {tt} (GBR RMSE = {r:.1f} µm)"); a.set_xlabel("Pass number")
    ax[0].set_ylabel("Flank wear VB$_{max}$ (µm)"); ax[0].legend(frameon=False, loc="upper left")
    fig.tight_layout(); save(fig, "Fig2")


def fig3_methods_stability():
    k = pd.read_csv(RESULTS / "channel_importance_four_methods.csv", index_col=0).loc[CHANNELS]
    s = pd.read_csv(RESULTS / "mdi_weights_by_fold.csv", index_col=0).loc[CHANNELS]
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.6))
    labels = ["MDI", "TreeSHAP", "Grouped permutation", "Leave-one-out ablation"]
    for i, (c, lab) in enumerate(zip(k.columns, labels)):
        ax[0].bar(np.arange(7) + (i - 1.5) * 0.2, k[c], 0.2, label=lab,
                  color=["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"][i])
    ax[0].set_xticks(range(7)); ax[0].set_xticklabels(CHANNELS); ax[0].set_ylabel("Normalized channel importance")
    ax[0].set_title("(a) Importance by method (mean of three folds)"); ax[0].legend(frameon=False)
    for i, tt in enumerate(TOOLS):
        ax[1].bar(np.arange(7) + (i - 1) * 0.27, s[tt], 0.27, label=f"test {tt}",
                  color=["#8c564b", "#e377c2", "#17becf"][i])
    ax[1].set_xticks(range(7)); ax[1].set_xticklabels(CHANNELS); ax[1].set_ylabel("Normalized MDI weight")
    ax[1].set_title("(b) MDI channel weights in each LOTO fold"); ax[1].legend(frameon=False)
    fig.tight_layout(); save(fig, "Fig3")


def fig4_heatmaps():
    mdi = pd.read_csv(RESULTS / "heatmap_mdi.csv", index_col=0).loc[CHANNELS].values
    shp = pd.read_csv(RESULTS / "heatmap_shap.csv", index_col=0).loc[CHANNELS].values
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.9))
    for a, M, ttl, fmt in [(ax[0], mdi, "(a) MDI importance", "{:.3f}"), (ax[1], shp, "(b) Mean |SHAP| value (µm)", "{:.1f}")]:
        im = a.imshow(M, cmap="Blues", aspect="auto")
        a.set_xticks(range(5)); a.set_xticklabels(["mean", "std", "RMS", "kurtosis", "skewness"], rotation=25)
        a.set_yticks(range(7)); a.set_yticklabels(CHANNELS)
        for i in range(7):
            for j in range(5):
                a.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=6,
                       color="white" if M[i, j] > M.max() * 0.6 else "black")
        a.set_title(ttl); fig.colorbar(im, ax=a, shrink=0.85)
    fig.tight_layout(); save(fig, "Fig4")


def fig5_ablation():
    abl = pd.read_csv(RESULTS / "ablation_by_fold.csv")
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.5), gridspec_kw={"width_ratios": [7, 7, 3]})
    for a, scheme, ttl, col in [(ax[0], "leave_one_channel_out", "(a) Leave-one-channel-out", "#1f77b4"),
                                (ax[1], "single_channel_plus_pass", "(b) Single channel + pass number", "#2ca02c")]:
        q = abl[abl.scheme == scheme].groupby("channel").dRMSE.agg(["mean", "std"]).loc[CHANNELS]
        a.bar(CHANNELS, q["mean"], yerr=q["std"], color=col, capsize=2, error_kw={"elinewidth": 0.7})
        a.axhline(0, color="k", lw=0.6); a.set_title(ttl); a.tick_params(axis="x", labelsize=7)
    ax[0].set_ylabel("ΔRMSE vs. full model (µm)")
    g = abl[abl.scheme == "group_removed"].groupby("channel").dRMSE.agg(["mean", "std"]).loc[["Force", "Vibration", "AE"]]
    ax[2].bar(["Force", "Vib.", "AE"], g["mean"], yerr=g["std"], color="#9467bd", capsize=2, error_kw={"elinewidth": 0.7})
    ax[2].axhline(0, color="k", lw=0.6); ax[2].set_title("(c) Group removed"); ax[2].tick_params(axis="x", labelsize=7)
    fig.tight_layout(); save(fig, "Fig5")


def fig6_correlation():
    df = pd.read_csv(DATA)
    C = df[SENSOR_COLS].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(W * 0.6, W * 0.52))
    im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(2, 35, 5)); ax.set_xticklabels(CHANNELS)
    ax.set_yticks(np.arange(2, 35, 5)); ax.set_yticklabels(CHANNELS)
    for q in range(1, 7):
        ax.axhline(q * 5 - 0.5, color="k", lw=0.5); ax.axvline(q * 5 - 0.5, color="k", lw=0.5)
    fig.colorbar(im, shrink=0.85, label="Spearman ρ")
    ax.set_title("Correlation among the 35 sensor features (all tools)")
    fig.tight_layout(); save(fig, "Fig6")


if __name__ == "__main__":
    for f in (fig1_workflow, fig2_predictions, fig3_methods_stability, fig4_heatmaps, fig5_ablation, fig6_correlation):
        f()
    print(f"Figures written to {FIGURES} (font: {FONT})")
