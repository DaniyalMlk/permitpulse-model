"""Train and evaluate PermitPulse v3 on the Day-0 modeling table.

Two protocols, both with seed 42:
- 70/30 random split (same permutation scheme as the v1 script)
- temporal holdout: train on filing_date < 2023-01-01, test on calendar year 2023

The TF-IDF + Ridge text score is fit only inside the training side of each
protocol. Training rows receive out-of-fold predictions. The 2023 / random
test rows are transformed by a vectorizer fit on the training rows alone.

Headline metrics are always on the full test label, including multi-year
approvals, so they can be compared with v1/v2. Tail metrics are separate.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import OneHotEncoder

OUT_DIR = Path(__file__).resolve().parent
RESULT_DIR = OUT_DIR / "results"
MODEL_DIR = OUT_DIR / "models"
TABLE_PATH = OUT_DIR / "modeling_table.csv.gz"
SEED = 42

CAT_FEATURES = [
    "filing_review_type",
    "job_type",
    "owner_type",
    "review_building_code",
    "community_board",
    "borough",
    "work_type",
    "filing_month",
    "applicant_professional_title",
    "building_type",
]
NUM_FEATURES = [
    "log_floor_area",
    "floor_area_missing",
    "special_inspection_count",
    "nycecc",
    "nycecc_missing",
    "curb_cut",
    "sprinkler",
    "shed",
    "log_cost",
    "cost_missing",
    "cost_zero",
    "n_work_types",
    "request_legalization",
    "kw_legalize",
    "kw_change_of_use",
    "kw_underpinning",
    "kw_bsa",
    "kw_landmarks",
    "applicant_prior_count",
    "applicant_prior_90d",
    "applicant_prior_mean_smooth",
    "applicant_prior_median_smooth",
    "building_prior_filings",
    "building_prior_approved",
    "filing_year",
    "volume_city_30",
    "volume_city_90",
    "volume_borough_30",
    "volume_borough_90",
    "volume_review_30",
    "volume_review_90",
]
# v1 11-variable formula from train_test_split_linreg.py. Borough is a v3 core
# feature but was not in that formula, so the baseline stays comparable.
V1_CATS = [
    "filing_review_type",
    "job_type",
    "owner_type",
    "review_building_code",
    "community_board",
]
V1_NUMS = [
    "log_floor_area",
    "special_inspection_count",
    "nycecc",
    "curb_cut",
    "sprinkler",
    "shed",
]
CITED = [
    {"model": "v1_ols_cited", "split": "random_70_30", "test_r2": 0.2292, "test_rmse": 179.71, "test_mae": 97.39},
    {"model": "v2_ols_cited", "split": "random_70_30", "test_r2": 0.2368, "test_rmse": 178.82, "test_mae": 96.71},
]


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    resid = y_true - y_pred
    sst = float(np.sum((y_true - y_true.mean()) ** 2))
    sse = float(np.sum(resid ** 2))
    return {
        "r2": float(1.0 - sse / sst) if sst > 0 else float("nan"),
        "rmse": float(np.sqrt(np.mean(resid ** 2))),
        "mae": float(np.mean(np.abs(resid))),
    }


def pinball(y_true: np.ndarray, y_pred: np.ndarray, alpha: float) -> float:
    error = np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred, dtype=np.float64)
    loss = np.where(error >= 0, alpha * error, (alpha - 1.0) * error)
    return float(np.mean(loss))


def load_table() -> pd.DataFrame:
    frame = pd.read_csv(TABLE_PATH, low_memory=False)
    frame["filing_date"] = pd.to_datetime(frame["filing_date"], format="mixed")
    frame["job_description"] = frame["job_description"].fillna("").astype(str)
    # The Day-0 label for "no work-type checkbox" was written as None, which CSV reads back as null.
    frame["work_type"] = frame["work_type"].fillna("NoWorkType")
    for col in CAT_FEATURES:
        frame[col] = frame[col].fillna("MISSING").astype(str).replace({"": "MISSING", "nan": "MISSING", "<NA>": "MISSING", "None": "NoWorkType"})
    return frame


def complete_case_mask(frame: pd.DataFrame) -> pd.Series:
    """Rows the v1 11-variable model can score without imputing."""
    ok = frame["log_floor_area"].notna() & frame["nycecc"].notna()
    for col in V1_CATS:
        ok = ok & frame[col].ne("MISSING")
    for col in ("curb_cut", "sprinkler", "shed", "special_inspection_count"):
        ok = ok & frame[col].notna()
    return ok


def work_type_columns(frame: pd.DataFrame) -> list[str]:
    return sorted(col for col in frame.columns if col.startswith("wt_"))


def random_split(n_rows: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    order = rng.permutation(n_rows)
    cut = int(round(n_rows * 0.70))
    return order[:cut], order[cut:]


def temporal_split(dates: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    years = dates.dt.year.to_numpy()
    train = np.flatnonzero(years < 2023)
    test = np.flatnonzero(years == 2023)
    return train, test


def oof_text_scores(text: np.ndarray, y: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray) -> np.ndarray:
    """TF-IDF + Ridge. Training rows are out-of-fold. Test uses a train-only fit."""
    scores = np.full(len(y), np.nan, dtype=np.float64)
    vectorizer_kwargs = dict(
        max_features=2000,
        ngram_range=(1, 2),
        min_df=25,
        stop_words="english",
        dtype=np.float32,
    )
    folder = KFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (inner_train, inner_valid) in enumerate(folder.split(train_idx), start=1):
        tr = train_idx[inner_train]
        va = train_idx[inner_valid]
        vectorizer = TfidfVectorizer(**vectorizer_kwargs)
        x_train = vectorizer.fit_transform(text[tr])
        model = Ridge(alpha=1.0)
        model.fit(x_train, y[tr])
        scores[va] = model.predict(vectorizer.transform(text[va]))
        print(f"  text fold {fold}: train {len(tr):,}  valid {len(va):,}  vocab {len(vectorizer.vocabulary_):,}")
    vectorizer = TfidfVectorizer(**vectorizer_kwargs)
    x_train = vectorizer.fit_transform(text[train_idx])
    model = Ridge(alpha=1.0)
    model.fit(x_train, y[train_idx])
    scores[test_idx] = model.predict(vectorizer.transform(text[test_idx]))
    print(f"  text test transform vocab {len(vectorizer.vocabulary_):,} (fit on train rows only)")
    if not np.isfinite(scores[train_idx]).all() or not np.isfinite(scores[test_idx]).all():
        raise RuntimeError("Text scores are missing for some train or test rows")
    return scores, vectorizer, model


def fit_ols(train: pd.DataFrame, test: pd.DataFrame, y_train: np.ndarray, num_cols: list[str], cat_cols: list[str]) -> tuple[np.ndarray, np.ndarray, dict]:
    encoder = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    x_train_cat = encoder.fit_transform(train[cat_cols].astype(str))
    x_test_cat = encoder.transform(test[cat_cols].astype(str))
    x_train_num = np.empty((len(train), len(num_cols)), dtype=np.float32)
    x_test_num = np.empty((len(test), len(num_cols)), dtype=np.float32)
    medians: dict[str, float] = {}
    for i, col in enumerate(num_cols):
        train_values = train[col].to_numpy(dtype=np.float64)
        test_values = test[col].to_numpy(dtype=np.float64)
        median = np.nanmedian(train_values)
        if not np.isfinite(median):
            median = 0.0
        medians[col] = float(median)
        train_values = np.where(np.isfinite(train_values), train_values, median)
        test_values = np.where(np.isfinite(test_values), test_values, median)
        x_train_num[:, i] = train_values
        x_test_num[:, i] = test_values
    x_train = np.hstack([x_train_num, x_train_cat])
    x_test = np.hstack([x_test_num, x_test_cat])
    model = LinearRegression()
    model.fit(x_train, y_train)
    artifact = {
        "estimator": model,
        "encoder": encoder,
        "medians": medians,
        "num_cols": list(num_cols),
        "cat_cols": list(cat_cols),
    }
    return model.predict(x_train), model.predict(x_test), artifact


def align_categories(train: pd.DataFrame, test: pd.DataFrame, cat_cols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = train.copy()
    test = test.copy()
    for col in cat_cols:
        train_values = train[col].astype(str)
        categories = pd.Index(pd.unique(train_values))
        train[col] = pd.Categorical(train_values, categories=categories)
        test_values = test[col].astype(str)
        test_values = test_values.where(test_values.isin(categories), other=pd.NA)
        test[col] = pd.Categorical(test_values, categories=categories)
    return train, test


def validation_slice(train: pd.DataFrame, temporal: bool) -> tuple[np.ndarray, np.ndarray]:
    n_val = max(int(round(len(train) * 0.15)), 1)
    if temporal:
        order = np.argsort(train["filing_date"].to_numpy(), kind="mergesort")
        return order[:-n_val], order[-n_val:]
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(train))
    return order[n_val:], order[:n_val]


def fit_lightgbm(
    train: pd.DataFrame,
    test: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
    features: list[str],
    cat_cols: list[str],
    temporal: bool,
    objective: str = "regression",
    alpha: float | None = None,
    log_target: bool = False,
) -> tuple[np.ndarray, np.ndarray, lgb.LGBMRegressor]:
    del y_test  # test labels are never passed to fit
    fit_idx, val_idx = validation_slice(train, temporal=temporal)
    y_fit = np.log1p(y_train) if log_target else y_train
    params = dict(
        n_estimators=800,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )
    if objective == "quantile":
        params["objective"] = "quantile"
        params["alpha"] = alpha
        params["metric"] = "quantile"
    else:
        params["objective"] = "regression"
        params["metric"] = "rmse"
    probe = lgb.LGBMRegressor(**params)
    probe.fit(
        train.iloc[fit_idx][features],
        y_fit[fit_idx],
        eval_X=train.iloc[val_idx][features],
        eval_y=y_fit[val_idx],
        eval_metric="rmse" if objective != "quantile" else "quantile",
        categorical_feature=cat_cols,
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    best_iteration = int(probe.best_iteration_ or params["n_estimators"])
    print(f"  lightgbm {objective} alpha={alpha} log={log_target} best_iteration={best_iteration}")
    params["n_estimators"] = max(best_iteration, 1)
    model = lgb.LGBMRegressor(**params)
    model.fit(train[features], y_fit, categorical_feature=cat_cols)
    train_pred = model.predict(train[features])
    test_pred = model.predict(test[features])
    if log_target:
        train_pred = np.expm1(train_pred)
        test_pred = np.expm1(test_pred)
    return train_pred, test_pred, model


def fit_catboost(
    train: pd.DataFrame,
    test: pd.DataFrame,
    y_train: np.ndarray,
    features: list[str],
    cat_cols: list[str],
    temporal: bool,
) -> tuple[np.ndarray, np.ndarray, CatBoostRegressor]:
    fit_idx, val_idx = validation_slice(train, temporal=temporal)
    cat_idx = [features.index(col) for col in cat_cols]
    params = dict(
        learning_rate=0.08,
        depth=6,
        loss_function="RMSE",
        random_seed=SEED,
        allow_writing_files=False,
        thread_count=-1,
        verbose=False,
    )
    probe = CatBoostRegressor(**params, iterations=700, early_stopping_rounds=50)
    probe.fit(
        Pool(train.iloc[fit_idx][features], y_train[fit_idx], cat_features=cat_idx),
        eval_set=Pool(train.iloc[val_idx][features], y_train[val_idx], cat_features=cat_idx),
    )
    # get_best_iteration() is 0-based. Retrain that many rounds, inclusive.
    best_iteration = int(probe.get_best_iteration() or 699) + 1
    print(f"  catboost best_iteration={best_iteration}")
    model = CatBoostRegressor(**params, iterations=max(best_iteration, 1))
    model.fit(Pool(train[features], y_train, cat_features=cat_idx))
    return (
        model.predict(train[features]),
        model.predict(test[features]),
        model,
    )


def metric_row(model: str, split: str, subset: str, y_train, train_pred, y_test, test_pred, extra: dict | None = None) -> dict:
    train_m = regression_metrics(y_train, train_pred)
    test_m = regression_metrics(y_test, test_pred)
    row = {
        "model": model,
        "split": split,
        "subset": subset,
        "train_n": int(len(y_train)),
        "test_n": int(len(y_test)),
        "train_r2": train_m["r2"],
        "test_r2": test_m["r2"],
        "train_rmse": train_m["rmse"],
        "test_rmse": test_m["rmse"],
        "train_mae": train_m["mae"],
        "test_mae": test_m["mae"],
    }
    if extra:
        row.update(extra)
    return row


def importance_frame(names: list[str], values: np.ndarray, source: str, split: str) -> pd.DataFrame:
    frame = pd.DataFrame({"feature": names, "importance": values, "source": source, "split": split})
    frame = frame.sort_values("importance", ascending=False)
    frame["rank"] = np.arange(1, len(frame) + 1)
    return frame.head(20)


def prepare_matrices(frame: pd.DataFrame, train_idx: np.ndarray, test_idx: np.ndarray, num_cols: list[str], cat_cols: list[str]):
    text_scores, text_vectorizer, text_ridge = oof_text_scores(
        frame["job_description"].to_numpy(),
        frame["days"].to_numpy(dtype=np.float64),
        train_idx,
        test_idx,
    )
    work = frame.copy()
    work["text_pred"] = text_scores
    nums = num_cols + ["text_pred"]
    train = work.iloc[train_idx].reset_index(drop=True)
    test = work.iloc[test_idx].reset_index(drop=True)
    train_lgb, test_lgb = align_categories(train, test, cat_cols)
    for col in nums:
        train_lgb[col] = pd.to_numeric(train_lgb[col], errors="coerce")
        test_lgb[col] = pd.to_numeric(test_lgb[col], errors="coerce")
    # CatBoost gets strings; unseen levels stay as strings and are handled natively.
    train_cat = train.copy()
    test_cat = test.copy()
    for col in cat_cols:
        train_cat[col] = train_cat[col].astype(str)
        test_cat[col] = test_cat[col].astype(str)
    for col in nums:
        train_cat[col] = pd.to_numeric(train_cat[col], errors="coerce")
        test_cat[col] = pd.to_numeric(test_cat[col], errors="coerce")
    return train, test, train_lgb, test_lgb, train_cat, test_cat, nums, text_vectorizer, text_ridge


def run_split(frame: pd.DataFrame, split_name: str, train_idx: np.ndarray, test_idx: np.ndarray, num_cols: list[str], cat_cols: list[str]) -> tuple[list[dict], list[pd.DataFrame]]:
    temporal = split_name.startswith("temporal")
    print(f"\n===== {split_name}  train {len(train_idx):,}  test {len(test_idx):,} =====")
    train, test, train_lgb, test_lgb, train_cat, test_cat, nums, text_vectorizer, text_ridge = prepare_matrices(
        frame, train_idx, test_idx, num_cols, cat_cols
    )
    y_train = train["days"].to_numpy(dtype=np.float64)
    y_test = test["days"].to_numpy(dtype=np.float64)
    features = nums + cat_cols
    rows: list[dict] = []
    importances: list[pd.DataFrame] = []

    print("OLS v1 11-variable")
    v1_train_pred, v1_test_pred, ols_v1_artifact = fit_ols(train, test, y_train, V1_NUMS, V1_CATS)
    rows.append(metric_row("ols_v1_11", split_name, "full", y_train, v1_train_pred, y_test, v1_test_pred))

    print("OLS v3 enriched")
    ols_train_pred, ols_test_pred, ols_v3_artifact = fit_ols(train, test, y_train, nums, cat_cols)
    rows.append(metric_row("ols_v3", split_name, "full", y_train, ols_train_pred, y_test, ols_test_pred))

    print("LightGBM MSE")
    lgb_train_pred, lgb_test_pred, lgb_model = fit_lightgbm(
        train_lgb, test_lgb, y_train, y_test, features, cat_cols, temporal=temporal
    )
    rows.append(metric_row("lightgbm_mse", split_name, "full", y_train, lgb_train_pred, y_test, lgb_test_pred))
    gain = lgb_model.booster_.feature_importance(importance_type="gain")
    importances.append(importance_frame(list(lgb_model.booster_.feature_name()), gain.astype(float), "lightgbm_gain", split_name))

    print("LightGBM quantile 0.50")
    q50_train, q50_test, q50_model = fit_lightgbm(
        train_lgb, test_lgb, y_train, y_test, features, cat_cols, temporal=temporal, objective="quantile", alpha=0.5
    )
    rows.append(
        metric_row(
            "lightgbm_q50",
            split_name,
            "full",
            y_train,
            q50_train,
            y_test,
            q50_test,
            {"pinball": pinball(y_test, q50_test, 0.5)},
        )
    )

    print("LightGBM quantile 0.80")
    q80_train, q80_test, q80_model = fit_lightgbm(
        train_lgb, test_lgb, y_train, y_test, features, cat_cols, temporal=temporal, objective="quantile", alpha=0.8
    )
    rows.append(
        metric_row(
            "lightgbm_q80",
            split_name,
            "full",
            y_train,
            q80_train,
            y_test,
            q80_test,
            {"pinball": pinball(y_test, q80_test, 0.8)},
        )
    )

    print("CatBoost RMSE")
    cat_train_pred, cat_test_pred, cat_model = fit_catboost(
        train_cat, test_cat, y_train, features, cat_cols, temporal=temporal
    )
    rows.append(metric_row("catboost_rmse", split_name, "full", y_train, cat_train_pred, y_test, cat_test_pred))
    importances.append(
        importance_frame(
            features,
            np.asarray(cat_model.get_feature_importance(), dtype=float),
            "catboost_prediction_values_change",
            split_name,
        )
    )

    print("LightGBM log1p target")
    log_train, log_test, log_model = fit_lightgbm(
        train_lgb, test_lgb, y_train, y_test, features, cat_cols, temporal=temporal, log_target=True
    )
    log_row = metric_row("lightgbm_log1p", split_name, "full_backtransformed", y_train, log_train, y_test, log_test)
    log_space = regression_metrics(np.log1p(y_test), np.log1p(np.clip(log_test, 0, None)))
    log_row["test_r2_log1p"] = log_space["r2"]
    log_row["test_rmse_log1p"] = log_space["rmse"]
    log_row["test_mae_log1p"] = log_space["mae"]
    rows.append(log_row)

    active = y_test <= 730
    for name, pred in (
        ("ols_v1_11", v1_test_pred),
        ("ols_v3", ols_test_pred),
        ("lightgbm_mse", lgb_test_pred),
        ("lightgbm_q50", q50_test),
        ("catboost_rmse", cat_test_pred),
        ("lightgbm_log1p", log_test),
    ):
        # Train metrics for the subset are not meaningful here; score the test slice only.
        subset_metrics = regression_metrics(y_test[active], np.asarray(pred)[active])
        rows.append(
            {
                "model": name,
                "split": split_name,
                "subset": "days_le_730",
                "train_n": int(len(y_train)),
                "test_n": int(active.sum()),
                "train_r2": np.nan,
                "test_r2": subset_metrics["r2"],
                "train_rmse": np.nan,
                "test_rmse": subset_metrics["rmse"],
                "train_mae": np.nan,
                "test_mae": subset_metrics["mae"],
            }
        )
    save_models(
        split_name,
        features,
        cat_cols,
        train_lgb,
        text_vectorizer,
        text_ridge,
        ols_v1_artifact,
        ols_v3_artifact,
        {
            "lightgbm_mse": lgb_model,
            "lightgbm_q50": q50_model,
            "lightgbm_q80": q80_model,
            "lightgbm_log1p": log_model,
        },
        cat_model,
    )
    return rows, importances


def save_models(
    split_name: str,
    features: list[str],
    cat_cols: list[str],
    train_lgb: pd.DataFrame,
    text_vectorizer,
    text_ridge,
    ols_v1_artifact: dict,
    ols_v3_artifact: dict,
    lightgbm_models: dict,
    cat_model: CatBoostRegressor,
) -> None:
    dest = MODEL_DIR / split_name
    dest.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": text_vectorizer, "ridge": text_ridge}, dest / "text_ridge.joblib")
    joblib.dump(ols_v1_artifact, dest / "ols_v1_11.joblib")
    joblib.dump(ols_v3_artifact, dest / "ols_v3.joblib")
    for name, model in lightgbm_models.items():
        model.booster_.save_model(str(dest / f"{name}.txt"))
    cat_model.save_model(str(dest / "catboost_rmse.cbm"))
    levels = {col: [None if pd.isna(value) else str(value) for value in train_lgb[col].cat.categories] for col in cat_cols}
    meta = {
        "split": split_name,
        "seed": SEED,
        "features": features,
        "categorical_features": cat_cols,
        "category_levels": levels,
        "lightgbm_log1p": "lightgbm_log1p.txt predicts log1p(days). Convert with expm1.",
        "text_pred": "Run text_ridge.joblib on job_description before calling the other models. Training rows in the benchmark used out-of-fold scores; this file is the vectorizer and ridge fit on the full training split.",
    }
    (dest / "features.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved models to {dest}")


def append_text_audit(n_rows: int) -> None:
    path = RESULT_DIR / "LEAKAGE_AUDIT.md"
    section = f"""
## Text model (train_eval.py)

- `TfidfVectorizer` (2,000 unigrams/bigrams, `min_df=25`, English stop words) and `Ridge(alpha=1)` are fit inside each training protocol only.
- The random 70/30 protocol and the pre-2023 / 2023 protocol each get their own vectorizer. Nothing is fit on the combined modeling table of {n_rows:,} rows.
- Each training row's `text_pred` comes from a 5-fold model that did not see that row (`KFold`, shuffle, seed {SEED}).
- Test descriptions are transformed with a vectorizer fit on the training rows of that protocol and scored by a Ridge model fit on those same training rows.
- Keyword flags (`legalize`, `change of use`, `underpinning`, `BSA`, `landmarks`) are string matches on `job_description`. They do not use the label.
- `applicant_id` is not a model input. Applicant signal enters only through the out-of-time history columns.
- `bin` and `bbl` are not model inputs.
"""
    existing = path.read_text(encoding="utf-8") if path.exists() else "# PermitPulse v3 leakage audit\n"
    if "## Text model (train_eval.py)" in existing:
        return
    path.write_text(existing.rstrip() + "\n" + section, encoding="utf-8")


def main() -> None:
    started = time.time()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    frame = load_table()
    print(f"Loaded {TABLE_PATH.name}: {len(frame):,} rows, {frame.shape[1]} columns")
    mask = complete_case_mask(frame)
    print(f"Complete cases on the v1 core fields: {int(mask.sum()):,} / {len(frame):,}")
    frame = frame.loc[mask].reset_index(drop=True)
    num_cols = [col for col in NUM_FEATURES if col in frame.columns]
    num_cols += work_type_columns(frame)
    missing = [col for col in CAT_FEATURES + ["days", "job_description", "filing_date"] if col not in frame.columns]
    if missing:
        raise RuntimeError(f"Modeling table is missing {missing}")
    print(f"Numeric features ({len(num_cols)}): {num_cols}")
    print(f"Categorical features ({len(CAT_FEATURES)}): {CAT_FEATURES}")

    rows: list[dict] = []
    importances: list[pd.DataFrame] = []
    for cited in CITED:
        rows.append(
            {
                "model": cited["model"],
                "split": cited["split"],
                "subset": "cited_baseline",
                "train_n": np.nan,
                "test_n": np.nan,
                "train_r2": np.nan,
                "test_r2": cited["test_r2"],
                "train_rmse": np.nan,
                "test_rmse": cited["test_rmse"],
                "train_mae": np.nan,
                "test_mae": cited["test_mae"],
            }
        )

    def flush() -> None:
        pd.DataFrame(rows).to_csv(RESULT_DIR / "metrics_comparison.csv", index=False)
        if importances:
            pd.concat(importances, ignore_index=True).to_csv(RESULT_DIR / "feature_importance_top20.csv", index=False)

    random_train, random_test = random_split(len(frame))
    split_rows, split_importance = run_split(frame, "random_70_30", random_train, random_test, num_cols, CAT_FEATURES)
    rows.extend(split_rows)
    importances.extend(split_importance)
    flush()
    print("Saved random-split metrics.")

    temporal_train, temporal_test = temporal_split(frame["filing_date"])
    print(
        "Temporal years train",
        sorted(frame.iloc[temporal_train]["filing_date"].dt.year.unique().tolist()),
        "test",
        sorted(frame.iloc[temporal_test]["filing_date"].dt.year.unique().tolist()),
    )
    split_rows, split_importance = run_split(frame, "temporal_pre2023_test2023", temporal_train, temporal_test, num_cols, CAT_FEATURES)
    rows.extend(split_rows)
    importances.extend(split_importance)

    metrics = pd.DataFrame(rows)
    importance = pd.concat(importances, ignore_index=True)
    metrics_path = RESULT_DIR / "metrics_comparison.csv"
    importance_path = RESULT_DIR / "feature_importance_top20.csv"
    metrics.to_csv(metrics_path, index=False)
    importance.to_csv(importance_path, index=False)
    append_text_audit(len(frame))
    print("\nFULL-TARGET TEST METRICS")
    show = metrics.loc[metrics["subset"].isin(["full", "full_backtransformed", "cited_baseline"]), [
        "model", "split", "subset", "test_n", "test_r2", "test_rmse", "test_mae"
    ]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nWrote {metrics_path}")
    print(f"Wrote {importance_path}")
    print(f"Elapsed minutes: {(time.time() - started) / 60:.1f}")


if __name__ == "__main__":
    main()
