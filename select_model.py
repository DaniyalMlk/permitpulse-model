"""Pick PermitPulse's v1 model: a linear regression of Days to Permit.

1. Hold out 30% of the filings for testing (seed 42). Fit only on the other 70%.
2. Try every combination of the candidate covariates below.
3. Keep a combination only if every coefficient has p < 0.05 (the intercept is not a covariate).
4. v1 = the kept combination with the highest R².
5. Score v1 and the baseline (always guess the training average) on the test filings.

Reads data/dob_now_cleaned.csv.gz. Writes results/ and model.json (the fitted model the app uses).
Run: python select_model.py
"""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

DATA = Path("data/dob_now_cleaned.csv.gz")
RESULTS = Path("results")
OUTCOME = "Days to Permit"
SEED = 42
TEST_SHARE = 0.30
ALPHA = 0.05

# Candidate covariates, and the label the app shows for each
CATEGORIES = {
    "Filing Review Type": "Review type",
    "Job Type": "Job type",
    "Owner Type": "Owner type",
    "Review Building Code": "Building code",
    "Community Board": "Community board",
}
NUMBERS = {
    "log Floor Area": "Floor area (sq ft)",
    "Special Inspection Count": "Special inspections",
}
FLAGS = {
    "In Compliance with NYCECC": "Complies with the NYC energy code",
    "Curb Cut": "Curb cut work",
    "Sprinkler": "Sprinkler work",
    "Shed": "Sidewalk shed",
}
CANDIDATES = list(CATEGORIES) + list(NUMBERS) + list(FLAGS)


def load():
    df = pd.read_csv(DATA, usecols=[OUTCOME] + CANDIDATES, dtype=str)
    if df.isna().any().any():
        raise SystemExit("The data has blank cells")
    df[OUTCOME] = pd.to_numeric(df[OUTCOME])
    for column in NUMBERS:
        df[column] = pd.to_numeric(df[column])
    for column in FLAGS:
        df[column] = df[column].str.strip().str.upper().map({"YES": 1.0, "NO": 0.0})
        if df[column].isna().any():
            raise SystemExit(f"{column} has a value that is not yes or no")
    df["Community Board"] = pd.to_numeric(df["Community Board"]).astype(int).astype(str)
    return df


def split(df):
    order = np.random.default_rng(SEED).permutation(len(df))
    n_test = int(len(df) * TEST_SHARE)
    return df.iloc[order[n_test:]], df.iloc[order[:n_test]]


def most_common(values):
    counts = values.value_counts()
    return sorted(counts[counts == counts.max()].index)[0]


def encode(train, test):
    """Columns for each covariate. A category becomes 0/1 columns, one per level except the most common one."""
    columns, references = {}, {}
    for name in CANDIDATES:
        if name in CATEGORIES:
            reference = most_common(train[name])
            references[name] = reference
            levels = sorted(set(train[name]) - {reference})
            columns[name] = (
                pd.DataFrame({f"{name}[{level}]": (train[name] == level).astype(float) for level in levels}),
                pd.DataFrame({f"{name}[{level}]": (test[name] == level).astype(float) for level in levels}),
            )
        else:
            columns[name] = (train[[name]], test[[name]])
    return columns, references


def design(columns, combo, part):
    return sm.add_constant(pd.concat([columns[name][part] for name in combo], axis=1))


class CrossProducts:
    """OLS for any set of columns from X'X and X'y, computed once on the training rows.

    Gives the same coefficients, R² and p-values as statsmodels, but each fit takes
    milliseconds instead of seconds, so all 2,047 combinations run in under a minute.
    """

    def __init__(self, X, y):
        self.n = len(y)
        self.XtX = X.T @ X
        self.Xty = X.T @ y
        self.yty = y @ y
        self.sst = self.yty - self.n * y.mean() ** 2

    def fit(self, cols):
        A = self.XtX[np.ix_(cols, cols)]
        b = np.linalg.solve(A, self.Xty[cols])
        sse = self.yty - b @ self.Xty[cols]
        df_resid = self.n - len(cols)
        se = np.sqrt(np.diag(np.linalg.inv(A)) * sse / df_resid)
        p = 2 * stats.t.sf(np.abs(b / se), df_resid)
        r2 = 1 - sse / self.sst
        adj_r2 = 1 - (1 - r2) * (self.n - 1) / df_resid
        return r2, adj_r2, p


def main():
    df = load()
    train, test = split(df)
    columns, references = encode(train, test)
    y_train, y_test = train[OUTCOME], test[OUTCOME]
    print(f"{len(df):,} filings: {len(train):,} to fit, {len(test):,} to test")

    # One matrix with the intercept and every candidate's columns; remember which columns belong to which covariate
    everything = design(columns, CANDIDATES, 0)
    position = {name: [everything.columns.get_loc(c) for c in columns[name][0].columns] for name in CANDIDATES}
    cp = CrossProducts(everything.to_numpy(), y_train.to_numpy(dtype=float))

    combos = [c for size in range(1, len(CANDIDATES) + 1) for c in itertools.combinations(CANDIDATES, size)]
    rows = []
    for combo in combos:
        cols = [0] + [i for name in combo for i in position[name]]  # 0 = the intercept
        try:
            r2, adj_r2, p = cp.fit(cols)
            largest_p = p[1:].max()  # the intercept is not a covariate
        except np.linalg.LinAlgError:  # duplicate columns: no unique fit
            r2 = adj_r2 = largest_p = float("nan")
        rows.append({
            "covariates": " + ".join(combo),
            "n_covariates": len(combo),
            "n_coefficients": len(cols) - 1,
            "r2": r2,
            "adj_r2": adj_r2,
            "largest_p": largest_p,
            "all_significant": bool(largest_p < ALPHA),
        })
    print(f"Fitted all {len(combos):,} combinations")

    RESULTS.mkdir(exist_ok=True)
    table = pd.DataFrame(rows).sort_values("r2", ascending=False)
    table.to_csv(RESULTS / "all_combinations.csv", index=False)
    passed = table[table["all_significant"]]
    if passed.empty:
        raise SystemExit("No combination has every coefficient significant")
    best = passed.iloc[0]["covariates"].split(" + ")
    print(f"{len(passed):,} of {len(combos):,} combinations have every p < {ALPHA}")
    print("v1 covariates:", ", ".join(best))

    # Refit v1 with statsmodels (a check on the quick fits) and score it on the test filings
    v1 = sm.OLS(y_train, design(columns, best, 0)).fit()
    if not np.isclose(v1.rsquared, passed.iloc[0]["r2"]) or v1.pvalues.drop("const").max() >= ALPHA:
        raise SystemExit("statsmodels does not match the quick fit")
    X_test = design(columns, best, 1)
    baseline = y_train.mean()
    scores = {
        "train_r2": v1.rsquared,
        "train_adj_r2": v1.rsquared_adj,
        "test_r2": 1 - ((y_test - v1.predict(X_test)) ** 2).sum() / ((y_test - y_test.mean()) ** 2).sum(),
        "test_rmse": float(np.sqrt(((y_test - v1.predict(X_test)) ** 2).mean())),
        "test_mae": float((y_test - v1.predict(X_test)).abs().mean()),
        "baseline_days": baseline,
        "baseline_test_r2": 1 - ((y_test - baseline) ** 2).sum() / ((y_test - y_test.mean()) ** 2).sum(),
        "baseline_test_rmse": float(np.sqrt(((y_test - baseline) ** 2).mean())),
        "baseline_test_mae": float((y_test - baseline).abs().mean()),
    }
    scores = {key: round(float(value), 4) for key, value in scores.items()}
    for key, value in scores.items():
        print(f"  {key}: {value}")

    coefficients = pd.DataFrame({
        "term": v1.params.index,
        "coefficient": v1.params.values,
        "std_error": v1.bse.values,
        "t": v1.tvalues.values,
        "p_value": v1.pvalues.values,
    })
    coefficients.to_csv(RESULTS / "v1_coefficients.csv", index=False)

    # model.json: everything the app needs to make a forecast
    inputs = []
    for name in best:
        if name in CATEGORIES:
            effects = {term[len(name) + 1:-1]: round(value, 4)
                       for term, value in v1.params.items() if term.startswith(name + "[")}
            inputs.append({"name": name, "label": CATEGORIES[name], "type": "category",
                           "reference": references[name], "effects": effects})
        elif name in NUMBERS:
            spec = {"name": name, "label": NUMBERS[name], "type": "number",
                    "coefficient": round(v1.params[name], 4), "max": round(float(df[name].max()))}
            if name.startswith("log "):
                spec["log"] = True  # the app takes the plain number and uses log(1 + x)
                spec["max"] = round(float(np.expm1(df[name].max())))
            inputs.append(spec)
        else:
            inputs.append({"name": name, "label": FLAGS[name], "type": "yes/no",
                           "coefficient": round(v1.params[name], 4)})
    model = {
        "name": "permitpulse_ols_v1",
        "outcome": "Days to Permit (calendar days)",
        "intercept": round(v1.params["const"], 4),
        "inputs": inputs,
    }
    Path("model.json").write_text(json.dumps(model, indent=2), encoding="utf-8")
    scores["selection"] = f"Highest R² of {len(combos)} combinations where every coefficient has p < {ALPHA}"
    scores["covariates"] = best
    scores["rows"] = {"train": len(train), "test": len(test), "seed": SEED}
    (RESULTS / "v1_scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print("Wrote results/all_combinations.csv, results/v1_coefficients.csv, results/v1_scores.json, model.json")


if __name__ == "__main__":
    main()
