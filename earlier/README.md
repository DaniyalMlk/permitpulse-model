# Earlier modeling code

Kept for the record. The v1 model the app uses comes from `select_model.py` in the repo root.

- **11/19 presentation** (Jiayi): `baseline.py`, `regression.py`, `export_coefficients.py`, `filing_run.py`, `charts.py`, with their outputs `regression_coefficients.xlsx`, `filing_run.xlsx` and `charts/`. They read `PermitPulseData2.xlsx`, a local file not in this repo.
- **OLS on all 11 covariates** (Walter): `ols_days_to_permit.py`, with its outputs `ols_coefficients.csv` and `ols_model.json`. It reads `data/dob_now_cleaned.csv.gz`. Community board had 14 coefficients with p ≥ 0.05, which is why v1 was chosen again by trying every combination.
- **All-subsets OLS** (Allan): `all_subsets_search.py`, the same search with the intercept also required to have p < 0.05, on a wider set of candidate covariates. It reads `data/dob_now_regression.parquet`, a local file not in this repo. Moved here from the app repo, which holds no modeling code.
