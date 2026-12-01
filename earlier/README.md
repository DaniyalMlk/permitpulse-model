# PermitPulse v1 linear regression

The website scores `ml/ols_model.json`. `ml/ols_days_to_permit.py` writes that file from `data/dob_now_cleaned.csv`. `backend/main.py` loads it in `linear_forecast()`.

These scripts fit that style of model on the local spreadsheet (`Regression_Data` in the workbook `baseline.py` points at):

- `baseline.py` splits the rows and scores the average-days baseline.
- `regression.py` fits the multiple regression with statsmodels and prints the summary.
- `export_coefficients.py` writes the coefficient table to `ml/regression_coefficients.xlsx`.
- `charts.py` saves the baseline-versus-regression test charts.
- `filing_run.py` scores one example filing from a saved coefficient workbook.

```bash
python -m pip install -r ml/requirements.txt
python ml/regression.py
```

The live coefficients are the rows in `db/seed.sql`. They use raw cost and raw floor area, with Bronx as the reference borough. `regression.py` uses log cost, log floor area, and Manhattan as the reference, so its numbers are a different fit. Copy a new fit into the database only after `term_value()` matches that fit.
