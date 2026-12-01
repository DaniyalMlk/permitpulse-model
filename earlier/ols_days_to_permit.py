"""OLS of Days to Permit on the 11-predictor specification.

Reads data/dob_now_cleaned.csv. Does not recompute the outcome.
Writes ml/ols_coefficients.csv and prints R², adjusted R², n, and coefficients.
"""

import json
from pathlib import Path

import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "dob_now_cleaned.csv"
OUT = Path(__file__).resolve().parent / "ols_coefficients.csv"
MODEL = Path(__file__).resolve().parent / "ols_model.json"
MODEL_NAME = "ols_days_to_permit_v1"

OUTCOME = "Days to Permit"
UNUSED = [
    "Job Filing Number",
    "Filing Date",
    "First Permit Date",
    "Total Construction Floor Area",
]

CATEGORIES = {
    "Filing Review Type": [
        "Professional Certification",
        "Standard Plan Examination",
    ],
    "Job Type": [
        "Alteration",
        "New Building",
        "Alteration CO",
        "ALT-CO - New Building with Existing Elements to Remain",
        "Full Demolition",
    ],
    "Owner Type": [
        "Corporation",
        "Individual",
        "Partnership",
        "Non-Profit Organization Owned and Operated",
        "Condo Unit Owner or Co-Op Tenant-shareholder",
        "NYCHA/HHC Owned and Operated",
        "School Construction Authority",
        "NYC Agency",
        "Other Government Owned and Operated",
        "HPD",
    ],
    "Review Building Code": [
        "2022",
        "2014",
        "1968",
        "Prior to 1968",
        "2008",
    ],
}
TITLE_CASE_FLAG = "In Compliance with NYCECC"
UPPER_FLAGS = ["Curb Cut", "Sprinkler", "Shed"]
NUMERIC = ["log Floor Area", "Special Inspection Count"]


def reference_level(series):
    counts = series.value_counts()
    top = counts.max()
    return sorted(counts[counts == top].index)[0]


def require_levels(series, expected, column):
    found = set(series.unique())
    if found != set(expected):
        missing = sorted(set(expected) - found)
        extra = sorted(found - set(expected))
        raise SystemExit(f"{column}: missing {missing or 'none'}, extra {extra or 'none'}")


def flag(series, yes, no, column):
    if not set(series.unique()) <= {yes, no}:
        bad = sorted(set(series.unique()) - {yes, no})
        raise SystemExit(f"{column}: unexpected values {bad}")
    return (series == yes).astype(float)


def design_matrix(df):
    pieces = []
    references = {}
    for column, levels in CATEGORIES.items():
        require_levels(df[column], levels, column)
        ref = reference_level(df[column])
        references[column] = ref
        for level in sorted(level for level in levels if level != ref):
            pieces.append((df[column] == level).astype(float).rename(f"{column}[{level}]"))

    codes = pd.to_numeric(df["Community Board"], errors="coerce")
    if codes.isna().any() or not (codes == codes.round()).all():
        raise SystemExit("Community Board has a value that is not a whole number")
    codes = codes.astype(int).astype(str)
    n_codes = codes.nunique()
    if n_codes != 73:
        raise SystemExit(f"Community Board has {n_codes} codes, expected 73")
    ref = reference_level(codes)
    references["Community Board"] = ref
    for level in sorted((level for level in codes.unique() if level != ref), key=int):
        pieces.append((codes == level).astype(float).rename(f"Community Board[{level}]"))

    for column in NUMERIC:
        pieces.append(pd.to_numeric(df[column], errors="raise").astype(float).rename(column))

    pieces.append(flag(df[TITLE_CASE_FLAG], "Yes", "No", TITLE_CASE_FLAG).rename(TITLE_CASE_FLAG))
    for column in UPPER_FLAGS:
        pieces.append(flag(df[column], "YES", "NO", column).rename(column))

    return pd.concat(pieces, axis=1), references


def main():
    df = pd.read_csv(DATA, dtype=str)
    if df.isna().any().any():
        raise SystemExit("The file has a blank cell")
    y = pd.to_numeric(df[OUTCOME], errors="raise").astype(float)
    if y.min() < 0 or y.max() > 2864:
        raise SystemExit(f"Days to Permit is outside 0–2864 ({y.min()} to {y.max()})")

    X, references = design_matrix(df)
    X = sm.add_constant(X, has_constant="add")
    X = X.rename(columns={"const": "(Intercept)"})
    model = sm.OLS(y, X).fit()

    table = pd.DataFrame(
        {
            "term": model.params.index.astype(str),
            "coefficient": model.params.to_numpy(dtype=float),
            "std_error": model.bse.to_numpy(dtype=float),
            "t": model.tvalues.to_numpy(dtype=float),
            "p_value": model.pvalues.to_numpy(dtype=float),
        }
    )
    table.to_csv(OUT, index=False)
    bundle = {
        "name": MODEL_NAME,
        "outcome": OUTCOME,
        "n_obs": int(model.nobs),
        "r_squared": float(model.rsquared),
        "adj_r_squared": float(model.rsquared_adj),
        "residual_std_error": float(model.mse_resid ** 0.5),
        "references": references,
        "coefficients": {str(name): float(value) for name, value in model.params.items()},
    }
    MODEL.write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    print(f"Rows: {int(model.nobs):,}")
    print(f"Predictors in the design matrix, including intercept: {X.shape[1]}")
    print(f"R²: {model.rsquared:.6f}")
    print(f"Adjusted R²: {model.rsquared_adj:.6f}")
    print(f"Residual standard error: {model.mse_resid ** 0.5:.4f}")
    print("Reference level dropped from each category:")
    for column, level in references.items():
        print(f"  {column}: {level}")
    print(f"Coefficients: {OUT}")
    print(f"Model file the website loads: {MODEL}")
    print()
    print(table.to_string(index=False, float_format=lambda v: f"{v:.6f}"))


if __name__ == "__main__":
    main()
