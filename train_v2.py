"""Train PermitPulse's v2 model and compare it with v1 on the same held-out filings.

What changed from v1:
- A different model family: gradient-boosted trees (LightGBM), with the settings Walter Kusuma
  tuned in walter_v3/train_eval.py.
- More features that a contractor knows on the day they file: borough, estimated job cost, and the job
  description (a TF-IDF + ridge score, built the same way as in walter_v3).
- Not the filing year or month. Recent filings only appear in the data once their permit is issued, so the
  slow 2025 and 2026 filings are missing (the longest 2026 wait on record is 336 days, against 1,739 for
  2022). A model that used the year would tell someone filing today that the wait is much shorter than it is.
- A likely range: three more LightGBM models predict the 10th, 50th and 90th percentile of the wait.
  The app shows the median and the range, and reads the chance of approval by a start day off them.

Same held-out data as v1: data/dob_now_cleaned.csv.gz split with select_model.split (seed 42), so the
160,006 test filings and the baseline (the training average) are exactly the ones v1 was scored on.
The job description and cost come from Walter's walter_v3/modeling_table.csv.gz, joined on the job
filing number. The test labels are never used for fitting.

Writes results/v2_scores.json, results/v2_metrics.csv, and model_v2/ (the fitted files the app loads).
Run: python train_v2.py
"""
import json
import re
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import select_model as v1

WALTER_TABLE = Path("walter_v3/modeling_table.csv.gz")
MODEL_DIR = Path("model_v2")
RESULTS = Path("results")
SEED = 42

BOROUGHS = {"1": "Manhattan", "2": "Bronx", "3": "Brooklyn", "4": "Queens", "5": "Staten Island"}
CATEGORIES = ["Filing Review Type", "Job Type", "Owner Type", "Review Building Code", "Borough"]
NUMBERS = [
    "log Floor Area", "Special Inspection Count",
    "In Compliance with NYCECC", "Curb Cut", "Sprinkler", "Shed",
    "log Cost", "Cost Missing", "Cost Zero", "Description Score",
]
FEATURES = CATEGORIES + NUMBERS
QUANTILES = {"low": 0.1, "median": 0.5, "high": 0.9}

# The same text settings as walter_v3/train_eval.py
TEXT_SETTINGS = dict(max_features=2000, ngram_range=(1, 2), min_df=25, stop_words="english", dtype=np.float32)
# The same LightGBM settings as walter_v3/train_eval.py
TREE_SETTINGS = dict(
    n_estimators=800, learning_rate=0.05, num_leaves=63, min_child_samples=40,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
    random_state=SEED, n_jobs=-1, verbose=-1,
)
IDLE_DAY_COST = (2000, 8000)  # dollars a contractor loses per idle crew day (our market research)


def load():
    """v1's rows in v1's order, plus borough, cost and description."""
    df = v1.load()
    extra = pd.read_csv(v1.DATA, usecols=["Job Filing Number"], dtype=str)
    if len(extra) != len(df):
        raise SystemExit("The two reads of the data have different lengths")
    df["Borough"] = df["Community Board"].str[0].map(BOROUGHS).fillna("Unknown")

    walter = pd.read_csv(WALTER_TABLE, usecols=["job_filing_number", "job_description", "log_cost", "cost_missing", "cost_zero"])
    walter = walter.set_index("job_filing_number")
    number = extra["Job Filing Number"].str.strip().str.upper()
    matched = number.isin(walter.index)
    df["Description"] = number.map(walter["job_description"]).fillna("").astype(str)
    df["log Cost"] = number.map(walter["log_cost"])
    df["Cost Missing"] = number.map(walter["cost_missing"]).fillna(1.0)
    df["Cost Zero"] = number.map(walter["cost_zero"]).fillna(0.0)
    print(f"{matched.mean():.1%} of filings matched to walter_v3 for description and cost")
    return df


def description_scores(text, y, train_idx, test_idx):
    """Ridge on TF-IDF words. Training rows get out-of-fold scores, so no row is scored by a model that saw it."""
    scores = np.zeros(len(y))
    for inner_train, inner_valid in KFold(5, shuffle=True, random_state=SEED).split(train_idx):
        fit_rows, score_rows = train_idx[inner_train], train_idx[inner_valid]
        vectorizer = TfidfVectorizer(**TEXT_SETTINGS)
        ridge = Ridge(alpha=1.0).fit(vectorizer.fit_transform(text[fit_rows]), y[fit_rows])
        scores[score_rows] = ridge.predict(vectorizer.transform(text[score_rows]))
    vectorizer = TfidfVectorizer(**TEXT_SETTINGS)
    ridge = Ridge(alpha=1.0).fit(vectorizer.fit_transform(text[train_idx]), y[train_idx])
    scores[test_idx] = ridge.predict(vectorizer.transform(text[test_idx]))
    return scores, vectorizer, ridge


def text_model_json(vectorizer, ridge):
    """The fitted text model as plain numbers, so the app needs no scikit-learn."""
    return {
        "token_pattern": vectorizer.token_pattern,
        "stop_words": sorted(ENGLISH_STOP_WORDS),
        "vocabulary": {term: int(i) for term, i in vectorizer.vocabulary_.items()},
        "idf": [round(float(x), 6) for x in vectorizer.idf_],
        "coef": [round(float(x), 6) for x in ridge.coef_],
        "intercept": round(float(ridge.intercept_), 6),
    }


def score_text(text, model):
    """Same steps as TfidfVectorizer + Ridge: lowercase, words of 2+ letters, drop stop words, add word pairs."""
    stop = set(model["stop_words"])
    words = [w for w in re.findall(model["token_pattern"], text.lower()) if w not in stop]
    counts = {}
    for term in words + [f"{a} {b}" for a, b in zip(words, words[1:])]:
        if term in model["vocabulary"]:
            j = model["vocabulary"][term]
            counts[j] = counts.get(j, 0) + 1
    weights = {j: c * model["idf"][j] for j, c in counts.items()}
    norm = sum(w * w for w in weights.values()) ** 0.5
    if norm == 0:
        return model["intercept"]
    return model["intercept"] + sum(model["coef"][j] * w / norm for j, w in weights.items())


def encode(df, levels):
    """Categories as integer codes (unknown = missing), numbers as they are."""
    X = np.empty((len(df), len(FEATURES)))
    for i, name in enumerate(FEATURES):
        if name in CATEGORIES:
            X[:, i] = df[name].map({level: code for code, level in enumerate(levels[name])}).astype(float)
        else:
            X[:, i] = df[name].astype(float)
    return X


def fit_trees(X, y, objective, alpha=None):
    """Walter's recipe: find the number of trees on a 15% slice of the training rows, then refit on all of them."""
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
    settings["n_estimators"] = int(probe.best_iteration_ or TREE_SETTINGS["n_estimators"])
    print(f"  {objective} {alpha or ''}: {settings['n_estimators']} trees")
    return lgb.LGBMRegressor(**settings).fit(X, y, categorical_feature=cats)


def scores(y, pred):
    error = y - pred
    return {
        "r2": 1 - (error ** 2).sum() / ((y - y.mean()) ** 2).sum(),
        "rmse": float(np.sqrt((error ** 2).mean())),
        "mae": float(np.abs(error).mean()),
        # Book the crew for the predicted approval day: days it sits idle when the permit is late,
        # and days of work lost when the permit came earlier than predicted.
        "idle_crew_days": float(np.clip(error, 0, None).mean()),
        "days_lost_waiting": float(np.clip(-error, 0, None).mean()),
        # Plan to start N days after filing: is "book" or "wait" the right call?
        **{f"right_call_start_{n}d": float(((pred <= n) == (y <= n)).mean()) for n in (60, 90, 180)},
    }


def main():
    df = load()
    train, test = v1.split(df)
    order = np.random.default_rng(v1.SEED).permutation(len(df))  # the same rows as v1.split
    n_test = int(len(df) * v1.TEST_SHARE)
    train_idx, test_idx = order[n_test:], order[:n_test]
    y = df[v1.OUTCOME].to_numpy(dtype=float)
    y_train, y_test = y[train_idx], y[test_idx]
    print(f"{len(df):,} filings: {len(train_idx):,} to fit, {len(test_idx):,} to test (v1's split)")

    # Baseline and v1, refit exactly as select_model.py does
    baseline = y_train.mean()
    v1_covariates = json.loads((RESULTS / "v1_scores.json").read_text())["covariates"]
    columns, _ = v1.encode(train, test)
    v1_fit = sm.OLS(train[v1.OUTCOME], v1.design(columns, v1_covariates, 0)).fit()
    v1_pred = v1_fit.predict(v1.design(columns, v1_covariates, 1)).to_numpy()

    # v2: description score, then the trees
    print("Description model (5 folds + final fit)")
    df["Description Score"], vectorizer, ridge = description_scores(df["Description"].to_numpy(), y, train_idx, test_idx)
    text_model = text_model_json(vectorizer, ridge)
    check = df["Description"].iloc[test_idx[:3000]]
    gap = max(abs(score_text(t, text_model) - s) for t, s in zip(check, df["Description Score"].iloc[test_idx[:3000]]))
    if gap > 0.01:
        raise SystemExit(f"The plain-Python description score differs from scikit-learn by {gap:.4f} days")

    levels = {}
    for name in CATEGORIES:
        counts = df[name].iloc[train_idx].value_counts()
        levels[name] = sorted(counts.index, key=lambda level: (-counts[level], level))  # most common first
    X = encode(df, levels)
    print("LightGBM models")
    middle = fit_trees(X[train_idx], y_train, "regression")
    ends = {side: fit_trees(X[train_idx], y_train, "quantile", q) for side, q in QUANTILES.items()}

    v2_pred = np.clip(middle.predict(X[test_idx]), 0, None)
    median = np.clip(ends["median"].predict(X[test_idx]), 0, None)
    low = np.minimum(np.clip(ends["low"].predict(X[test_idx]), 0, None), median)
    high = np.maximum(ends["high"].predict(X[test_idx]), median)

    results = {
        "baseline": scores(y_test, np.full(len(y_test), baseline)),
        "v1": scores(y_test, v1_pred),
        "v2": scores(y_test, v2_pred),
        "v2_median": scores(y_test, median),
    }
    table = pd.DataFrame(results).T
    table.index.name = "model"
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "v2_metrics.csv")
    print(table.round(4).to_string())

    idle_saved = results["v1"]["idle_crew_days"] - results["v2"]["idle_crew_days"]
    summary = {
        "test_filings": int(len(test_idx)),
        "train_filings": int(len(train_idx)),
        "split": "select_model.split: seed 42, 30% test (same rows as v1)",
        "baseline_days": round(float(baseline), 4),
        "metrics": {name: {k: round(float(v), 4) for k, v in m.items()} for name, m in results.items()},
        "range_80_coverage": round(float(((y_test >= low) & (y_test <= high)).mean()), 4),
        "share_at_or_below_median": round(float((y_test <= median).mean()), 4),
        "range_80_median_width_days": round(float(np.median(high - low)), 1),
        "idle_crew_days_saved_per_job_vs_v1": round(float(idle_saved), 2),
        "dollars_saved_per_job_vs_v1": [round(float(idle_saved * c)) for c in IDLE_DAY_COST],
        "trees": {"middle": int(middle.n_estimators), **{k: int(m.n_estimators) for k, m in ends.items()}},
        "description_matched_share": round(float((df["Description"] != "").mean()), 4),
    }
    (RESULTS / "v2_scores.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "metrics"}, indent=2))

    # The fitted files the app loads: three tree models, the text model, and what the inputs mean
    MODEL_DIR.mkdir(exist_ok=True)
    middle.booster_.save_model(MODEL_DIR / "middle.txt")
    for side, model in ends.items():
        model.booster_.save_model(MODEL_DIR / f"{side}.txt")
    (MODEL_DIR / "description.json").write_text(json.dumps(text_model), encoding="utf-8")
    spec = {
        "name": "permitpulse_lightgbm_v2",
        "outcome": "Days to Permit (calendar days)",
        "features": FEATURES,
        "categories": levels,
        "baseline_days": round(float(baseline), 4),
        "range": "10th to 90th percentile",
    }
    (MODEL_DIR / "v2.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    print(f"Wrote {MODEL_DIR}/ and results/v2_*")


if __name__ == "__main__":
    main()
