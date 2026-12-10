"""All-subsets OLS search on DOB NOW filings.

Finds the linear model with highest R^2 such that every coefficient
(including the intercept) has two-sided p-value < 0.05.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

DATA = Path(__file__).resolve().parents[1] / "data" / "dob_now_regression.parquet"
ALPHA = 0.05
MAX_CANDIDATES = 20

WORK_MAP = {
    "WT_Sprinkler": "sprinkler_work_type",
    "WT_Plumbing": "plumbing_work_type",
    "WT_StandPipe": "standpipe",
    "WT_Antenna": "antenna",
    "WT_Sign": "sign",
    "WT_CurbCut": "curb_cut",
    "WT_Fence": "fence",
    "WT_Scaffold": "scaffold",
    "WT_Shed": "shed",
    "WT_BoilerEquipment": "boiler_equipment_work_type_",
    "WT_EarthWork": "earth_work_work_type_",
    "WT_Foundation": "foundation_work_type_",
    "WT_GeneralConstruction": "general_construction_work_type_",
    "WT_MechanicSystems": "mechanical_systems_work_type_",
    "WT_PlaceOfAssembly": "place_of_assembly_work_type_",
    "WT_ProtMechanicMethods": "protection_mechanical_methods_work_type_",
    "WT_SidewalkShed": "sidewalk_shed_work_type_",
    "WT_Structural": "structural_work_type_",
    "WT_SupportOfExcavation": "support_of_excavation_work_type_",
    "WT_TempPlaceOfAssembly": "temporary_place_of_assembly_work_type_",
    "WT_GreenRoof": "green_roof_work_type_",
    "WT_Solar": "solar_work_type_",
    "WT_FullDemolition": "full_demolition_work_type_",
    "WT_SuspendedScaffold": "suspended_scaffold_work_type_",
}

# Ranked by prior signal / theory; first MAX_CANDIDATES available names are searched.
PREFERRED = [
    "File_Standard",
    "log_Initial_Cost",
    "log_Floor_Area",
    "SubmittedWeekend",
    "Brooklyn_Borough",
    "Queens_Borough",
    "Bronx_Borough",
    "Staten_Borough",
    "Job_New_Building",
    "Job_Alteration_CO",
    "WT_CurbCut",
    "WT_Antenna",
    "WT_StandPipe",
    "WT_Sign",
    "WT_Fence",
    "WT_Sprinkler",
    "WT_Plumbing",
    "WT_Structural",
    "WT_Foundation",
    "WT_Shed",
    "WT_Scaffold",
    "WT_EarthWork",
    "WT_GeneralConstruction",
    "WT_MechanicSystems",
    "Little_E",
    "NYCECC_Exempt",
    "NYCECC_Compliant",
    "Proposed_Dwelling_Units",
    "Job_Full_Demolition",
    "WT_ProtMechanicMethods",
    "WT_GreenRoof",
    "WT_Solar",
]


def money(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype("string").str.replace(r"[$,]", "", regex=True),
        errors="coerce",
    )


def yesno(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .str.strip()
        .str.upper()
        .map({"YES": 1.0, "NO": 0.0})
        .fillna(0.0)
    )


def prepare(raw: pd.DataFrame):
    filing = pd.to_datetime(raw["filing_date"], errors="coerce")
    approved = pd.to_datetime(raw["approved_date"], errors="coerce")
    days = (approved - filing).dt.days.astype("float64")

    X = pd.DataFrame(index=raw.index)
    cost = money(raw["initial_cost"]).clip(lower=0)
    area = money(raw["total_construction_floor_area"]).clip(lower=0)
    X["log_Initial_Cost"] = np.log1p(cost)
    X["log_Floor_Area"] = np.log1p(area)
    X["Proposed_Dwelling_Units"] = pd.to_numeric(
        raw["proposed_dwelling_units"], errors="coerce"
    ).fillna(0.0)
    X["SubmittedWeekend"] = filing.dt.dayofweek.isin([5, 6]).astype(float)
    X["File_Standard"] = (
        raw["filing_review_type"].astype("string").str.strip()
        == "Standard Plan Examination"
    ).astype(float)
    X["Little_E"] = yesno(raw["little_e"])
    X["NYCECC_Compliant"] = yesno(raw["in_compliance_with_nycecc"])
    X["NYCECC_Exempt"] = yesno(raw["exempt_from_nycecc"])

    borough = raw["borough"].astype("string").str.strip()
    for name, label in [
        ("Brooklyn_Borough", "Brooklyn"),
        ("Queens_Borough", "Queens"),
        ("Bronx_Borough", "Bronx"),
        ("Staten_Borough", "Staten Island"),
    ]:
        X[name] = (borough == label).astype(float)

    job = raw["job_type"].astype("string").str.strip()
    for name, label in [
        ("Job_New_Building", "New Building"),
        ("Job_Alteration_CO", "Alteration CO"),
        ("Job_No_Work", "No Work"),
        (
            "Job_ALT_CO_NB_Existing",
            "ALT-CO - New Building with Existing Elements to Remain",
        ),
        ("Job_Full_Demolition", "Full Demolition"),
    ]:
        X[name] = (job == label).astype(float)

    for out_name, col in WORK_MAP.items():
        X[out_name] = yesno(raw[col])

    ok = (
        filing.notna()
        & approved.notna()
        & days.notna()
        & days.ge(0)
        & raw["filing_status"].astype("string").ne("Filing Withdrawn")
        & cost.notna()
        & area.notna()
        & borough.isin(["Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island"])
    )

    usable = X.loc[ok]
    # Only drop near-constant binaries; continuous means can exceed 0.9995.
    rates = usable.mean()
    nunique = usable.nunique(dropna=False)
    rare = []
    for col in usable.columns:
        if nunique[col] <= 1:
            rare.append(col)
        elif nunique[col] == 2 and (rates[col] < 0.0005 or rates[col] > 0.9995):
            rare.append(col)
    X = X.drop(columns=rare, errors="ignore")

    y = days.loc[ok]
    X = X.loc[ok]
    mask = X.notna().all(axis=1)
    X = X.loc[mask]
    y = y.loc[mask].to_numpy(dtype=float)
    return X, y, rare


def choose_candidates(X: pd.DataFrame) -> list[str]:
    names = [name for name in PREFERRED if name in X.columns]
    return names[:MAX_CANDIDATES]


def search(X: pd.DataFrame, y: np.ndarray, candidate_names: list[str]):
    A = np.column_stack([np.ones(len(X)), X[candidate_names].to_numpy(dtype=float)])
    feat = ["Intercept"] + candidate_names
    n, p = A.shape
    cand = list(range(1, p))

    print(f"n={n:,}  candidates={len(cand)}  models={1 << len(cand):,}", flush=True)

    t0 = time.time()
    G = A.T @ A
    b = A.T @ y
    yty = float(y @ y)
    sst = float(((y - y.mean()) ** 2).sum())
    print(f"Gram matrix in {time.time() - t0:.1f}s", flush=True)

    best = None
    eligible = 0
    n_models = 1 << len(cand)
    # With n ~ 1e5+, t critical at alpha=0.05 is ~1.96; use that in the hot loop.
    t_crit = float(stats.t.ppf(1 - ALPHA / 2, max(n - 2, 1)))
    t0 = time.time()

    for mask_bits in range(1, n_models):
        idx = [0] + [cand[i] for i in range(len(cand)) if (mask_bits >> i) & 1]
        k = len(idx)
        Gs = G[np.ix_(idx, idx)]
        bs = b[idx]
        try:
            beta = np.linalg.solve(Gs, bs)
            inv = np.linalg.inv(Gs)
        except np.linalg.LinAlgError:
            continue
        sse = yty - float(beta @ bs)
        if not np.isfinite(sse) or sse <= 0:
            continue
        df_resid = n - k
        if df_resid <= 0:
            continue
        sigma2 = sse / df_resid
        se = np.sqrt(np.maximum(np.diag(inv), 0.0) * sigma2)
        with np.errstate(divide="ignore", invalid="ignore"):
            tstat = beta / se
        if not np.all(np.isfinite(tstat)) or not np.all(np.abs(tstat) > t_crit):
            if mask_bits % 250000 == 0:
                best_r2 = None if best is None else best["r2"]
                print(
                    f"progress {mask_bits:,}/{n_models:,} eligible={eligible} best_r2={best_r2}",
                    flush=True,
                )
            continue
        eligible += 1
        r2 = 1.0 - sse / sst
        if best is None or r2 > best["r2"]:
            pvals = 2 * stats.t.sf(np.abs(tstat), df_resid)
            best = {
                "r2": r2,
                "k": k,
                "idx": tuple(idx),
                "beta": beta.copy(),
                "se": se.copy(),
                "tstat": tstat.copy(),
                "pvals": pvals.copy(),
                "sse": sse,
                "sigma2": sigma2,
                "feat": feat,
                "n": n,
                "sst": sst,
            }
        if mask_bits % 250000 == 0:
            print(
                f"progress {mask_bits:,}/{n_models:,} eligible={eligible} best_r2={best['r2']:.6f}",
                flush=True,
            )

    print(
        f"search done in {time.time() - t0:.1f}s; eligible models={eligible:,}",
        flush=True,
    )
    return best


def main():
    raw = pd.read_parquet(DATA)
    X_all, y, rare = prepare(raw)
    print("dropped near-constant:", rare)
    print("prepared rows:", len(y), "available columns:", X_all.shape[1])

    candidate_names = choose_candidates(X_all)
    print("search candidates:", candidate_names)

    X = X_all[candidate_names]
    best = search(X, y, candidate_names)
    if best is None:
        raise SystemExit("No model had all coefficients significant at alpha=0.05")

    n = best["n"]
    k = best["k"]
    r2 = best["r2"]
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - k)
    names = [best["feat"][i] for i in best["idx"]]
    print("\n=== BEST MODEL (Gram search) ===")
    print(f"n={n:,}")
    print(f"R^2={r2:.6f}")
    print(f"Adj R^2={adj_r2:.6f}")
    print(f"parameters={k} (including intercept)")
    print(f"RMSE={np.sqrt(best['sigma2']):.4f} days")
    print("variables:", names)
    print("\nterm,coef,se,t,p")
    for j, name in enumerate(names):
        print(
            f"{name},{best['beta'][j]:.6g},{best['se'][j]:.6g},"
            f"{best['tstat'][j]:.4f},{best['pvals'][j]:.4g}"
        )

    cols = [name for name in names if name != "Intercept"]
    Xm = sm.add_constant(X[cols].astype(float), has_constant="add")
    model = sm.OLS(np.asarray(y, dtype=float), Xm).fit()
    print("\n=== statsmodels verification ===")
    print(f"R^2={model.rsquared:.6f}")
    print(f"Adj R^2={model.rsquared_adj:.6f}")
    print(model.summary().as_text())


if __name__ == "__main__":
    main()
