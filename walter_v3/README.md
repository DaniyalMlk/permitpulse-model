# PermitPulse v3

Day-0 model of NYC DOB NOW permit approval time. `days` is calendar days from filing date to the first issued permit. This folder is the shareable bundle: scripts, modeling table, fitted models, and the benchmark write-up.

## Layout

- `modeling_table.csv.gz` — one row per `job_filing_number` (593,316 labeled filings).
- `build_dataset.py` — rebuilds that table from the two DOB NOW CSV exports.
- `train_eval.py` — 70/30 split (seed 42) and a pre-2023 / 2023 holdout. Writes metrics and models.
- `models/random_70_30/` and `models/temporal_pre2023_test2023/` — OLS, LightGBM (MSE, median, 80th percentile, log1p), CatBoost, and the description Ridge model.
- `results/` — test metrics, top-20 importances, year-by-year durations, leakage audit.

The raw DOB exports are not in this folder. `build_dataset.py` expects them in the parent directory:

- `DOB_NOW__Build_–_Job_Application_Filings_*.csv`
- `DOB_NOW__Build_–_Approved_Permits_*.csv`

Retraining from `modeling_table.csv.gz` does not need those files.

## Rerun

```bash
python build_dataset.py
python train_eval.py
```

Dependencies: pandas, numpy, scikit-learn, lightgbm, catboost, joblib.

## Scoring

`models/<split>/features.json` lists the column order. Build `text_pred` with `text_ridge.joblib` (a TF-IDF vectorizer and a Ridge model fit on that split's training rows). `lightgbm_log1p.txt` predicts `log1p(days)`; convert with `expm1`. The other LightGBM files and CatBoost predict days directly.
