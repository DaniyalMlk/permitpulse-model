# PermitPulse model

TECH-UB 24 Fall 2026 team project: Daniyal Malik, Walter Kusuma, Allan You, Justin Sun, Jiayi "Kalem" Xu.

All of PermitPulse's modeling code: data, fitting and evaluation. The v1 model is a linear regression of **Days to Permit**, the calendar days from filing a NYC Department of Buildings job to its first permit. The app, [permitpulse](https://github.com/DaniyalMlk/permitpulse), uses only the fitted model in `model.json`.

## v1

| | Baseline (training average, 103 days) | v1 regression |
|---|---|---|
| Test R² | 0.00 | 0.229 |
| Test RMSE | 204.7 days | 179.7 days |
| Test MAE (typical miss) | 120.4 days | 97.4 days |

Scored on 160,006 test filings neither model was fit on. Training R² and adjusted R²: 0.229.

v1 uses 10 covariates: filing review type, job type, owner type, building code, log floor area, special inspection count, NYC energy code compliance, curb cut, sprinkler, sidewalk shed. Community board is left out: some of its coefficients have p ≥ 0.05. Coefficients and p-values are in `results/v1_coefficients.csv`.

## How v1 is chosen

1. 70/30 random split of the 533,354 filings (seed 42). Everything is fit on the 70%.
2. Every combination of the 11 candidate covariates is fitted: 2,047 regressions.
3. A combination is kept only if **every coefficient has p < 0.05**. The intercept is not a covariate, so it is not checked.
4. **v1 = the kept combination with the highest R².** 589 combinations passed.
5. v1 and the baseline are scored on the 30% test filings.

A category, for example job type, counts as one covariate. It gets a 0/1 column for every level except its most common one, and every one of those columns must be significant.

So that 2,047 fits on 373,348 rows take seconds, the search computes X'X and X'y once and solves each combination from them. This gives the same coefficients, R² and p-values as statsmodels. The script refits v1 with statsmodels and stops if the two differ.

## Run it

```bash
pip install -r requirements.txt
python select_model.py
```

## Files

| File | What it is |
|---|---|
| `select_model.py` | Split, all-combinations search, v1 fit and test scores |
| `data/dob_now_cleaned.csv.gz` | The cleaned DOB NOW job filings (from NYC Open Data), one row per filing |
| `results/all_combinations.csv` | Every combination: R², adjusted R², largest p-value, whether all coefficients are significant |
| `results/v1_coefficients.csv` | v1's coefficients, standard errors, t and p-values |
| `results/v1_scores.json` | v1 and baseline scores on the test filings |
| `model.json` | The fitted v1: intercept and each input's coefficients. Copied into the app |
| `earlier/` | Earlier modeling code: the 11/19 presentation and the OLS on all 11 covariates |
