# PermitPulse model

TECH-UB 24 Fall 2026 team project: Daniyal Malik, Walter Kusuma, Allan You, Justin Sun, Jiayi "Kalem" Xu.

All of PermitPulse's modeling code: data, fitting and evaluation. Both models predict **Days to Permit**, the calendar days from filing a NYC Department of Buildings job to its first permit. The app, [permitpulse](https://github.com/DaniyalMlk/permitpulse), uses only the fitted files: v2's are in `model_v2/`.

## v2 (live in the app)

v1 and v2 scored on the **same 160,006 test filings** and the same baseline. Neither model saw these filings while fitting.

| | Baseline (always 103 days) | v1 regression | v2 LightGBM |
|---|---|---|---|
| Test R² | 0.000 | 0.229 | **0.388** |
| Test RMSE | 204.7 days | 179.7 days | **160.1 days** |
| Test MAE (typical miss) | 120.4 days | 97.4 days | **80.8 days** |
| Right book-or-wait call, start 90 days after filing | 27% | 70% | **77%** |
| Idle crew days per job, crew booked for the forecast day | 60.1 | 48.9 | **40.4** |

- **Different family:** gradient-boosted trees (LightGBM) instead of a straight line, so effects can combine (a new building checked by a city examiner is slower than the two effects added up). Settings and the job-description model come from Walter's v3 work in `walter_v3/`.
- **More features**, all things a contractor knows when they file: borough, estimated job cost, and the job description (a TF-IDF + ridge score, fit out-of-fold on training filings only). Description and cost come from Walter's modeling table, joined on the job filing number (99.4% of filings match).
- **A likely range:** 10th and 90th percentile models. The range held the real wait for 79.0% of test filings (target 80%). A 50th percentile model gives the chance of approval by a start day.
- **Left out on purpose: filing year and month.** Filings only reach the data once their first permit is issued, so slow recent filings are missing: the longest 2026 wait on record is 336 days, against 1,739 days for 2022 (`walter_v3/results/year_duration_profile.csv`). A model that used the year would promise someone filing today a far shorter wait than they will get.
- **Money:** our market research puts an idle crew at $2,000 to $8,000 a day. 8.5 fewer idle crew days per job than v1 is about **$17,000 to $68,000 per job**.

**Retraining:** monthly. DOB publishes new filings and permits daily on NYC Open Data, and waits shift from year to year (Walter's check: trained on filings to 2022 and tested on 2023, LightGBM's R² fell from 0.475 to 0.308). Each month, rebuild the data, rerun `train_v2.py`, and compare last month's real waits with what the live model said.

```bash
pip install -r requirements.txt
python train_v2.py
```

`train_v2.py` writes `results/v2_scores.json`, `results/v2_metrics.csv` and `model_v2/` (four LightGBM models, the description model as plain numbers, and the input list). It reuses `select_model.py`'s data loading and split, so the test filings are v1's exactly.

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
| `model.json` | The fitted v1: intercept and each input's coefficients |
| `train_v2.py` | v2: LightGBM on v1's split, the range models, and v1 vs v2 vs baseline on the same test filings |
| `results/v2_scores.json`, `results/v2_metrics.csv` | v2, v1 and baseline scores, range coverage, money saved |
| `random_v2.py` | Allan's start-year check: v2 refit on filings from 2019 on, 2020 on, ... 2024 on, each with a random 30% test set. Saves the window with the lowest test MAE into `model_v2/` (with `scores.json`). Moved here from the app repo |
| `results/random_scores.json` | Each start year's train and test counts, R², RMSE and MAE |
| `load_filings.py` | Loads the cleaned filings into the app's Postgres `filings` table (one row per job filing number; the file lists 6 numbers twice). Safe to run again |
| `model_v2/` | The fitted v2 files. Copied into the app |
| `walter_v3/` | Walter's v3 pipeline: rebuilds the data from the two DOB NOW exports with day-0 features, a leakage audit, and benchmarks of OLS, LightGBM and CatBoost on a random and a 2023 holdout. `modeling_table.csv.gz` is the table v2 joins for description and cost |
| `earlier/` | Earlier modeling code: the 11/19 presentation, the OLS on all 11 covariates, and Allan's all-subsets search |
