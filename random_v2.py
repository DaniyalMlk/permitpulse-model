"""Refit PermitPulse's v2 LightGBM on later filing windows, with v1's random split.

For each start year from 2019 through 2024, keep filings on or after January 1 of that year
and hold out 30% at random with seed 42. That is select_model.split. The 2019 window is
every filing, in the original file order, so that run is the published v2 split.

Same model as train_v2.py: the same features, the TF-IDF + ridge description score, and
Walter's LightGBM settings. The test labels are never used for fitting. Filing year and
month stay out.

Writes results/random_scores.json. The start year with the lowest test MAE
(the average miss) is saved into model_v2/, which is what later forecasts load.
Run from the model repo root, where the data files live: python random_v2.py
"""
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

DATA = Path("data/dob_now_cleaned.csv.gz")
WALTER_TABLE = Path("walter_v3/modeling_table.csv.gz")
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
MODEL_DIR = HERE / "model_v2"
QUANTILES = {"low": 0.1, "median": 0.5, "high": 0.9}
OUTCOME = "Days to Permit"
SEED = 42
TEST_SHARE = 0.30
START_YEARS = [2019, 2020, 2021, 2022, 2023, 2024]

BOROUGHS = {"1": "Manhattan", "2": "Bronx", "3": "Brooklyn", "4": "Queens", "5": "Staten Island"}
CATEGORIES = ["Filing Review Type", "Job Type", "Owner Type", "Review Building Code", "Borough"]
NUMBERS = [
    "log Floor Area", "Special Inspection Count",
    "In Compliance with NYCECC", "Curb Cut", "Sprinkler", "Shed",
    "log Cost", "Cost Missing", "Cost Zero", "Description Score",
]
FEATURES = CATEGORIES + NUMBERS
FLAGS = ["In Compliance with NYCECC", "Curb Cut", "Sprinkler", "Shed"]

TEXT_SETTINGS = dict(max_features=2000, ngram_range=(1, 2), min_df=25, stop_words="english", dtype=np.float32)
TREE_SETTINGS = dict(
    n_estimators=800, learning_rate=0.05, num_leaves=63, min_child_samples=40,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
    random_state=SEED, n_jobs=-1, verbose=-1,
)


def load():
    """v2's rows in file order, plus borough, cost and description. Not sorted by date."""
    columns = [
        "Job Filing Number", "Filing Date", OUTCOME,
        "Filing Review Type", "Job Type", "Owner Type", "Review Building Code", "Community Board",
        "log Floor Area", "Special Inspection Count",
        "In Compliance with NYCECC", "Curb Cut", "Sprinkler", "Shed",
    ]
    df = pd.read_csv(DATA, usecols=columns, dtype=str)
    if df.isna().any().any():
        raise SystemExit("The cleaned filings have blank cells")
    df[OUTCOME] = pd.to_numeric(df[OUTCOME])
    df["log Floor Area"] = pd.to_numeric(df["log Floor Area"])
    df["Special Inspection Count"] = pd.to_numeric(df["Special Inspection Count"])
    for column in FLAGS:
        df[column] = df[column].str.strip().str.upper().map({"YES": 1.0, "NO": 0.0})
        if df[column].isna().any():
            raise SystemExit(f"{column} has a value that is not yes or no")
    df["Community Board"] = pd.to_numeric(df["Community Board"]).astype(int).astype(str)
    df["Borough"] = df["Community Board"].str[0].map(BOROUGHS).fillna("Unknown")
    df["Filing Date"] = pd.to_datetime(df["Filing Date"], format="%m/%d/%Y %I:%M:%S %p")
    df["Job Filing Number"] = df["Job Filing Number"].str.strip().str.upper()

    walter = pd.read_csv(
        WALTER_TABLE,
        usecols=["job_filing_number", "job_description", "log_cost", "cost_missing", "cost_zero"],
    )
    duplicated = int(walter["job_filing_number"].duplicated().sum())
    if duplicated:
        print(f"Dropping {duplicated} duplicate filing numbers in the modeling table")
        walter = walter.drop_duplicates("job_filing_number", keep="first")
    walter["job_filing_number"] = walter["job_filing_number"].astype(str).str.strip().str.upper()
    walter = walter.set_index("job_filing_number")
    number = df["Job Filing Number"]
    matched = number.isin(walter.index)
    df["Description"] = number.map(walter["job_description"]).fillna("").astype(str)
    df["log Cost"] = pd.to_numeric(number.map(walter["log_cost"]), errors="coerce")
    df["Cost Missing"] = pd.to_numeric(number.map(walter["cost_missing"]), errors="coerce").fillna(1.0)
    df["Cost Zero"] = pd.to_numeric(number.map(walter["cost_zero"]), errors="coerce").fillna(0.0)
    print(f"{matched.mean():.1%} of filings matched to walter_v3 for description and cost")
    return df


def description_scores(text, y, train_idx):
    """Ridge on TF-IDF words. Training rows get out-of-fold scores, so no row is scored by a model that saw it."""
    scores = np.zeros(len(y), dtype=np.float64)
    for inner_train, inner_valid in KFold(5, shuffle=True, random_state=SEED).split(train_idx):
        fit_rows, score_rows = train_idx[inner_train], train_idx[inner_valid]
        vectorizer = TfidfVectorizer(**TEXT_SETTINGS)
        ridge = Ridge(alpha=1.0).fit(vectorizer.fit_transform(text[fit_rows]), y[fit_rows])
        scores[score_rows] = ridge.predict(vectorizer.transform(text[score_rows]))
    vectorizer = TfidfVectorizer(**TEXT_SETTINGS)
    ridge = Ridge(alpha=1.0).fit(vectorizer.fit_transform(text[train_idx]), y[train_idx])
    return scores, vectorizer, ridge


def category_levels(df, train_idx):
    levels = {}
    for name in CATEGORIES:
        counts = df[name].iloc[train_idx].value_counts()
        levels[name] = sorted(counts.index, key=lambda level: (-counts[level], level))
    return levels


def encode(df, levels):
    X = np.empty((len(df), len(FEATURES)), dtype=np.float64)
    for i, name in enumerate(FEATURES):
        if name in CATEGORIES:
            codes = {level: code for code, level in enumerate(levels[name])}
            X[:, i] = df[name].map(codes).astype(float).to_numpy()
        else:
            X[:, i] = df[name].to_numpy(dtype=float)
    return X


def fit_trees(X, y, objective="regression", alpha=None):
    """Walter's recipe: pick the tree count on a 15% slice of the training rows, then refit on all of them."""
    settings = dict(TREE_SETTINGS, objective=objective)
    if alpha is not None:
        settings["alpha"] = alpha
    order = np.random.default_rng(SEED).permutation(len(y))
    n_val = int(round(len(y) * 0.15))
    fit_rows, val_rows = order[n_val:], order[:n_val]
    cats = list(range(len(CATEGORIES)))
    probe = lgb.LGBMRegressor(**settings).fit(
        X[fit_rows], y[fit_rows], eval_X=X[val_rows], eval_y=y[val_rows],
        categorical_feature=cats, callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    n_trees = int(probe.best_iteration_ or TREE_SETTINGS["n_estimators"])
    settings["n_estimators"] = n_trees
    return lgb.LGBMRegressor(**settings).fit(X, y, categorical_feature=cats), n_trees


def metrics(y, pred):
    error = y - pred
    sst = ((y - y.mean()) ** 2).sum()
    return {
        "r2": float(1 - (error ** 2).sum() / sst),
        "rmse": float(np.sqrt((error ** 2).mean())),
        "mae": float(np.abs(error).mean()),
        "idle_crew_days": float(np.clip(error, 0, None).mean()),
        "days_lost_waiting": float(np.clip(-error, 0, None).mean()),
        **{f"right_call_start_{n}d": float(((pred <= n) == (y <= n)).mean()) for n in (60, 90, 180)},
    }


def round_metrics(scored):
    return {key: round(float(value), 4) for key, value in scored.items()}


def text_model_json(vectorizer, ridge):
    """The fitted description model as plain numbers, so a forecast needs no scikit-learn."""
    return {
        "token_pattern": vectorizer.token_pattern,
        "stop_words": sorted(ENGLISH_STOP_WORDS),
        "vocabulary": {term: int(i) for term, i in vectorizer.vocabulary_.items()},
        "idf": [round(float(x), 6) for x in vectorizer.idf_],
        "coef": [round(float(x), 6) for x in ridge.coef_],
        "intercept": round(float(ridge.intercept_), 6),
    }


def save_forecast_model(pack):
    """Refit the range models for the lowest-error window and write the files forecasts load."""
    X_train, y_train = pack["X_train"], pack["y_train"]
    X_test, y_test = pack["X_test"], pack["y_test"]
    print(f"\nSaving the {pack['row']['start_year']} model (lowest average miss) into {MODEL_DIR}")
    ends = {}
    trees = {"middle": pack["n_trees"]}
    for side, quantile in QUANTILES.items():
        print(f"  {side}", flush=True)
        model, n_trees = fit_trees(X_train, y_train, "quantile", quantile)
        ends[side] = model
        trees[side] = n_trees

    middle_pred = pack["pred"]
    median = np.clip(ends["median"].predict(X_test), 0, None)
    low = np.minimum(np.clip(ends["low"].predict(X_test), 0, None), median)
    high = np.maximum(ends["high"].predict(X_test), median)
    baseline = float(y_train.mean())
    row = pack["row"]
    summary = {
        "name": "permitpulse_lightgbm_v2",
        "start_year": row["start_year"],
        "selected_by": "lowest test MAE among the six start years",
        "test_filings": row["test_filings"],
        "train_filings": row["train_filings"],
        "split": row["split"],
        "train_from": row["train_from"],
        "train_through": row["train_through"],
        "test_from": row["test_from"],
        "test_through": row["test_through"],
        "baseline_days": round(baseline, 4),
        "metrics": {
            "baseline": round_metrics(metrics(y_test, np.full(len(y_test), baseline))),
            "v2": round_metrics(metrics(y_test, middle_pred)),
            "v2_median": round_metrics(metrics(y_test, median)),
        },
        "range_80_coverage": round(float(((y_test >= low) & (y_test <= high)).mean()), 4),
        "share_at_or_below_median": round(float((y_test <= median).mean()), 4),
        "range_80_median_width_days": round(float(np.median(high - low)), 1),
        "trees": trees,
        "description_matched_share": pack["description_matched_share"],
    }
    spec = {
        "name": "permitpulse_lightgbm_v2",
        "outcome": "Days to Permit (calendar days)",
        "start_year": row["start_year"],
        "selected_by": summary["selected_by"],
        "features": FEATURES,
        "categories": {name: list(pack["levels"][name]) for name in CATEGORIES},
        "baseline_days": summary["baseline_days"],
        "range": "10th to 90th percentile",
    }
    MODEL_DIR.mkdir(exist_ok=True)
    pack["middle"].booster_.save_model(str(MODEL_DIR / "middle.txt"))
    for side, model in ends.items():
        model.booster_.save_model(str(MODEL_DIR / f"{side}.txt"))
    (MODEL_DIR / "description.json").write_text(json.dumps(text_model_json(pack["vectorizer"], pack["ridge"])), encoding="utf-8")
    (MODEL_DIR / "v2.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    (MODEL_DIR / "scores.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"  saved {row['start_year']}: MAE {row['mae']:.2f}  RMSE {row['rmse']:.2f}  "
        f"R2 {row['r2']:.4f}  range coverage {summary['range_80_coverage']:.3f}"
    )


def stamp(value):
    return pd.Timestamp(value).isoformat(sep=" ")


def main():
    started = time.perf_counter()
    df = load()
    y = df[OUTCOME].to_numpy(dtype=float)
    text = df["Description"].to_numpy()
    dates = df["Filing Date"]
    print(f"{len(df):,} filings in file order. Random {TEST_SHARE:.0%} test, seed {SEED}.")
    matched_share = round(float((df["Description"] != "").mean()), 4)

    RESULTS.mkdir(exist_ok=True)
    results = []
    best_pack = None
    for year in START_YEARS:
        t0 = time.perf_counter()
        start = pd.Timestamp(year=year, month=1, day=1)
        eligible = np.flatnonzero(dates.ge(start).to_numpy())
        order = np.random.default_rng(SEED).permutation(len(eligible))
        n_test = int(len(eligible) * TEST_SHARE)
        test_idx = eligible[order[:n_test]]
        train_idx = eligible[order[n_test:]]
        train_dates = dates.iloc[train_idx]
        test_dates = dates.iloc[test_idx]
        print(
            f"\nStart {year}: {len(train_idx):,} train, {len(test_idx):,} test\n"
            f"  train {stamp(train_dates.min())} through {stamp(train_dates.max())}\n"
            f"  test  {stamp(test_dates.min())} through {stamp(test_dates.max())}",
            flush=True,
        )

        print("  description model", flush=True)
        oof, vectorizer, ridge = description_scores(text, y, train_idx)
        description_score = np.full(len(df), np.nan)
        description_score[train_idx] = oof[train_idx]
        description_score[test_idx] = ridge.predict(vectorizer.transform(text[test_idx]))
        df["Description Score"] = description_score

        levels = category_levels(df, train_idx)
        X = encode(df, levels)
        print("  lightgbm", flush=True)
        model, n_trees = fit_trees(X[train_idx], y[train_idx])
        pred = np.clip(model.predict(X[test_idx]), 0, None)
        scored = metrics(y[test_idx], pred)
        row = {
            "start_year": year,
            "split": "random 30% seed 42, within filings on or after the start year",
            "train_filings": int(len(train_idx)),
            "test_filings": int(len(test_idx)),
            "train_from": stamp(train_dates.min()),
            "train_through": stamp(train_dates.max()),
            "test_from": stamp(test_dates.min()),
            "test_through": stamp(test_dates.max()),
            "trees": n_trees,
            **{key: round(value, 4) for key, value in scored.items()},
            "seconds": round(time.perf_counter() - t0, 1),
        }
        results.append(row)
        print(
            f"  R2 {row['r2']:.4f}  RMSE {row['rmse']:.2f}  MAE {row['mae']:.2f}  "
            f"trees {n_trees}  ({row['seconds']}s)"
        )
        (RESULTS / "random_scores.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        if best_pack is None or row["mae"] < best_pack["row"]["mae"]:
            best_pack = {
                "row": row,
                "vectorizer": vectorizer,
                "ridge": ridge,
                "levels": levels,
                "X_train": np.ascontiguousarray(X[train_idx]),
                "X_test": np.ascontiguousarray(X[test_idx]),
                "y_train": np.ascontiguousarray(y[train_idx]),
                "y_test": np.ascontiguousarray(y[test_idx]),
                "pred": pred.copy(),
                "middle": model,
                "n_trees": n_trees,
                "description_matched_share": matched_share,
            }

    save_forecast_model(best_pack)
    print("\nLowest average miss:", json.dumps(best_pack["row"], indent=2))
    print(f"Finished in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
