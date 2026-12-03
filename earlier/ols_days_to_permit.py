"""OLS of Days to Permit on the cleaned filing file.

Reads data/dob_now_cleaned.csv.gz. Does not recompute the outcome.
Holds out 30% of the rows (seed 42) and fits on the training rows only.
Writes ml/ols_coefficients.csv and ml/ols_model.json from that training fit.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "dob_now_cleaned.csv.gz"
OUT = Path(__file__).resolve().parent / "ols_coefficients.csv"
MODEL = Path(__file__).resolve().parent / "ols_model.json"
MODEL_NAME = "ols_days_to_permit_v1"

OUTCOME = "Days to Permit"
SEED = 42
TEST_FRACTION = 0.30

CATEGORIES = [
    "Filing Review Type",
    "Job Type",
    "Owner Type",
    "Review Building Code",
]
TITLE_CASE_FLAG = "In Compliance with NYCECC"
UPPER_FLAGS = ["Curb Cut", "Sprinkler", "Shed"]
NUMERIC = ["log Floor Area", "Special Inspection Count"]


def reference_level(series):
    counts = series.value_counts()
    top = counts.max()
    return sorted(counts[counts == top].index)[0]


def flag(series, yes, no, column):
    if not set(series.unique()) <= {yes, no}:
        bad = sorted(set(series.unique()) - {yes, no})
        raise SystemExit(f"{column}: unexpected values {bad}")
    return (series == yes).astype(float)


def split_indices(n, seed=SEED, test_fraction=TEST_FRACTION):
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    n_test = int(np.floor(n * test_fraction))
    return order[n_test:], order[:n_test]


def design_matrix(df, references=None):
    """One-hot encode categories. references=None learns the dropped level from this frame."""
    pieces = []
    learned = {} if references is None else None
    for column in CATEGORIES:
        values = df[column].astype(str)
        if references is None:
            ref = reference_level(values)
            learned[column] = ref
            levels = sorted(level for level in values.unique() if level != ref)
        else:
            ref = references[column]
            levels = sorted(level for level in references["levels"][column] if level != ref)
        for level in levels:
            pieces.append((values == level).astype(float).rename(f"{column}[{level}]"))

    codes = pd.to_numeric(df["Community Board"], errors="coerce")
    if codes.isna().any() or not (codes == codes.round()).all():
        raise SystemExit("Community Board has a value that is not a whole number")
    codes = codes.astype(int).astype(str)
    if references is None:
        ref = reference_level(codes)
        learned["Community Board"] = ref
        learned["levels"] = {column: sorted(df[column].astype(str).unique()) for column in CATEGORIES}
        learned["boards"] = sorted(codes.unique(), key=int)
        levels = sorted((level for level in codes.unique() if level != ref), key=int)
    else:
        ref = references["Community Board"]
        levels = sorted((level for level in references["boards"] if level != ref), key=int)
    for level in levels:
        pieces.append((codes == level).astype(float).rename(f"Community Board[{level}]"))

    for column in NUMERIC:
        pieces.append(pd.to_numeric(df[column], errors="raise").astype(float).rename(column))

    pieces.append(flag(df[TITLE_CASE_FLAG], "Yes", "No", TITLE_CASE_FLAG).rename(TITLE_CASE_FLAG))
    for column in UPPER_FLAGS:
        pieces.append(flag(df[column], "YES", "NO", column).rename(column))

    return pd.concat(pieces, axis=1), learned


def score(y, pred):
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    err = y - pred
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {
        "r2": float(1 - ss_res / ss_tot) if ss_tot else float("nan"),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
    }


def main():
    df = pd.read_csv(DATA, dtype=str)
    if df.isna().any().any():
        raise SystemExit("The file has a blank cell")
    y = pd.to_numeric(df[OUTCOME], errors="raise").astype(float)
    if (y < 0).any():
        raise SystemExit("Days to Permit has a negative value")

    train_idx, test_idx = split_indices(len(df))
    train = df.iloc[train_idx]
    test = df.iloc[test_idx]
    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    X_train, references = design_matrix(train)
    X_test, _ = design_matrix(test, references)
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0.0)
    X_train = sm.add_constant(X_train, has_constant="add").rename(columns={"const": "(Intercept)"})
    X_test = sm.add_constant(X_test, has_constant="add").rename(columns={"const": "(Intercept)"})
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0.0)

    model = sm.OLS(y_train, X_train).fit()
    train_hat = model.predict(X_train)
    test_hat = model.predict(X_test)
    train_score = score(y_train, train_hat)
    test_score = score(y_test, test_hat)

    table = pd.DataFrame(
        {
            "term": model.params.index.astype(str),
            "coefficient": model.params.to_numpy(dtype=float),
            "std_error": model.bse.to_numpy(dtype=float),
            "t": model.tvalues.to_numpy(dtype=float),
            "p_value": model.pvalues.to_numpy(dtype=float),
        }
    )
    table["flag"] = np.where(table["p_value"] >= 0.05, "p >= 0.05", "")
    table.to_csv(OUT, index=False)

    shown_refs = {key: value for key, value in references.items() if key not in ("levels", "boards")}
    bundle = {
        "name": MODEL_NAME,
        "outcome": OUTCOME,
        "seed": SEED,
        "test_fraction": TEST_FRACTION,
        "n_obs": int(model.nobs),
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "r_squared": float(model.rsquared),
        "adj_r_squared": float(model.rsquared_adj),
        "train_r2": train_score["r2"],
        "test_r2": test_score["r2"],
        "test_rmse": test_score["rmse"],
        "residual_std_error": float(model.mse_resid ** 0.5),
        "references": shown_refs,
        "coefficients": {str(name): float(value) for name, value in model.params.items()},
    }
    MODEL.write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    print(f"Rows: {len(df):,}")
    print(f"Train rows: {len(train_idx):,}")
    print(f"Test rows: {len(test_idx):,}")
    print(f"Outcome median: {float(y.median()):.1f}  mean: {float(y.mean()):.3f}")
    print(f"Train R²: {train_score['r2']:.6f}")
    print(f"Train adjusted R²: {model.rsquared_adj:.6f}")
    print(f"Test R²: {test_score['r2']:.6f}")
    print(f"Test RMSE: {test_score['rmse']:.4f} days")
    print(f"Training residual standard error: {model.mse_resid ** 0.5:.4f}")
    print("Reference level dropped from each category (training rows):")
    for column, level in shown_refs.items():
        print(f"  {column}: {level}")
    flagged = table.loc[table["flag"] != "", "term"].tolist()
    print(f"Coefficients with p >= 0.05: {len(flagged)}")
    print(f"Coefficients: {OUT}")
    print(f"Model file the website loads: {MODEL}")
    print()
    print(table.to_string(index=False, float_format=lambda v: f"{v:.6g}"))


if __name__ == "__main__":
    main()
