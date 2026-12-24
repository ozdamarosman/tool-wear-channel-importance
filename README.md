# Multi-method sensor channel importance for tool wear prediction (PHM 2010)

Code and data accompanying the manuscript

> Özdamar, O. *Multi-Method Sensor Channel Importance Analysis for Interpretable Tool Wear Prediction and Sensor Reduction in CNC Milling* (submitted).

The scripts reproduce every table and figure in the manuscript: three-fold leave-one-tool-out (LOTO) evaluation of a gradient boosting regressor, reference models, and channel importance estimated with four methods (MDI, channel-grouped permutation, TreeSHAP and channel ablation).

## Repository structure

```
data/phm2010_pass_features.csv   pass-level features (945 passes x 35 sensor features) and flank wear labels
src/common.py                    shared settings (channels, seeds, hyperparameter grid)
src/s1_loto_importance.py        three-fold LOTO, ablation, grouped permutation, MDI, TreeSHAP
src/s2_baselines.py              Random Forest, SVR and Ridge baselines; bias; correlations
src/s3_timing.py                 computation time of the four importance methods
src/s4_figures.py                manuscript figures (PNG, TIFF 600 dpi, PDF)
src/s5_bootstrap.py              moving-block bootstrap CIs of the model comparisons
src/s6_label_budget.py           few-shot (every 20th pass) and nested feature-selection sensitivity
src/s7_protocol_comparison.py    same GBR under LOTO vs random 5-fold splits (Table 6), tool-wise normalization
run_all.py                       runs all steps in order
results/                         output tables (CSV), created by the scripts
figures/                         output figures, created by the scripts
```

## Data

`data/phm2010_pass_features.csv` was derived from the publicly available PHM Society 2010 Data Challenge milling dataset (tools c1, c4 and c6; https://www.phmsociety.org/competition/phm/10). For each cutting pass, five time-domain statistics (mean, standard deviation, RMS, kurtosis, skewness) were computed from each of the seven sensor channels (Fx, Fy, Fz, VibX, VibY, VibZ, AE_RMS). Columns:

| Column | Meaning |
|---|---|
| `tool` | tool identifier (c1, c4, c6) |
| `pass_number` | cutting pass index (1-315) |
| `<channel>_<statistic>` | 35 sensor features, e.g. `vib_z_rms` |
| `VB_max` | maximum flank wear over the three flutes (µm), prediction target |
| `VB_avg` | mean flank wear over the three flutes (µm), not used |

Please cite the PHM Society 2010 Data Challenge when using these data.

## How to run

Python 3.10 or newer is required.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python run_all.py
```

The full run takes about 20-25 minutes on a laptop CPU. Individual steps can be run with, for example, `python src/s1_loto_importance.py` (step 1 must run before the others).

## Outputs and manuscript items

| Manuscript item | File |
|---|---|
| Table 2 (performance) | `results/performance_by_fold.csv`, `results/baselines_by_fold.csv` |
| Table 3 (four methods) | `results/channel_importance_four_methods.csv` |
| Rank agreement (Section 4.2) | `results/method_rank_agreement.csv` |
| Table 4 (MDI by fold) | `results/mdi_weights_by_fold.csv` |
| Table 5 (ablation) | `results/ablation_by_fold.csv` |
| Bias per fold (Section 4.1) | `results/bias_by_fold.csv` |
| Computation time (Section 4.2) | `results/timing.csv` |
| Bootstrap CIs (Sections 4.1, 4.4) | `results/bootstrap_comparisons.csv` |
| Label budget and feature selection (Section 5) | `results/label_budget_selection.csv`, `results/label_budget_selection_log.csv` |
| Fig. 1-6 | `figures/Fig1` ... `figures/Fig6` (.png, .tif, .pdf) |

All random seeds are fixed. Results were produced with Python 3.13, scikit-learn 1.9.1, SHAP 0.54.1, NumPy 2.5.3 and pandas 3.0.5; other library versions may give small numerical differences. Computation times depend on the hardware.

## Notes

Development of the analysis code was assisted by a large language model (Claude, Anthropic); all code and results were checked by the author.

## License

Code: MIT License (see `LICENSE`). Derived data: please also respect the terms of the original PHM Society 2010 dataset.

## Citation

If you use this code, please cite the article above (citation details will be added after publication) and the archived version of this repository (DOI to be added).
