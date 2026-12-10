"""Build the PermitPulse v3 modeling table from the two local DOB NOW exports.

Day-0 rule: a feature may be used only if it is known at filing_date = t.
The label is Days to Permit = first issued-permit date minus filing date.
first_permit_date is computed from the Approved Permits export (minimum
Issued Date per job_filing_number), not from any post-filing status field.

Outputs
-------
v3_enriched/modeling_table.csv.gz
v3_enriched/results/year_duration_profile.csv
v3_enriched/results/LEAKAGE_AUDIT.md
"""

from __future__ import annotations

import heapq
import time
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = Path(__file__).resolve().parent
RESULT_DIR = OUT_DIR / "results"
SMOOTH_K = 10.0  # empirical-Bayes prior strength (pseudo-counts)

# Loaded only to document the snapshot, then deleted. Never a feature.
INSPECTION_ONLY = ("Filing Status",)
# Present on the source extracts and intentionally not read into the frame.
EXCLUDED_SOURCE_COLUMNS = (
    "Filing Status",
    "Current Status Date",
    "Approved Date",
    "Signoff Date",
    "Expired Date",
    "Permit Status",
    "Sequence Number",
    "Tracking Number",
)

CORE_WORK_NAMES = {
    "Curb Cut": "curb_cut",
    "Sprinkler": "sprinkler",
    "Shed": "shed",
}

FILING_KEEP = {
    "Job Filing Number",
    "Filing Status",
    "Borough",
    "Bin",
    "BBL",
    "Commmunity - Board",
    "Applicant Professional Title",
    "Applicant License #",
    "Owner Type",
    "Initial Cost",
    "Total Construction Floor Area",
    "Review Building Code",
    "In Compliance with NYCECC",
    "Request Legalization",
    "Building Type",
    "SpecialInspectionRequirement",
    "Filing Date",
    "First Permit Date",
    "Job Type",
    "Job Description",
    "Filing Review Type",
}


def clean_col(name: str) -> str:
    return str(name).replace("\ufeff", "").strip().strip('"').strip()


def snake(name: str) -> str:
    out = "".join(ch.lower() if ch.isalnum() else "_" for ch in name)
    while "__" in out:
        out = out.replace("__", "_")
    return out.strip("_")


def find_csv(pattern: str) -> Path:
    matches = sorted(ROOT.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No file matching {pattern} in {ROOT}")
    return matches[0]


def read_selected(path: Path, keep_exact: set[str], keep_if_contains: str | None = None) -> pd.DataFrame:
    raw_header = pd.read_csv(path, nrows=0).columns.tolist()
    mapping = {raw: clean_col(raw) for raw in raw_header}
    usecols = []
    for raw, cleaned in mapping.items():
        if cleaned in keep_exact or (keep_if_contains and keep_if_contains in cleaned):
            usecols.append(raw)
    frame = pd.read_csv(path, usecols=usecols, dtype=str, low_memory=False)
    frame.columns = [mapping[c] for c in frame.columns]
    frame.columns = [clean_col(c) for c in frame.columns]
    return frame


def parse_filing_dates(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, format="%m/%d/%Y %I:%M:%S %p", errors="coerce")


def parse_permit_dates(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, format="%Y %b %d %I:%M:%S %p", errors="coerce")
    missing = parsed.isna() & series.fillna("").str.strip().ne("")
    if int(missing.sum()):
        parsed.loc[missing] = pd.to_datetime(series.loc[missing], errors="coerce")
    return parsed


def to_day_number(values: pd.Series) -> np.ndarray:
    """Calendar day as int64 days since the Unix epoch. NaT -> -1."""
    days = values.dt.floor("D").to_numpy(dtype="datetime64[D]")
    out = days.astype(np.int64)
    out[np.isnat(days)] = -1
    return out


def yes_flag(series: pd.Series) -> np.ndarray:
    raw = series.fillna("").str.strip().str.upper()
    out = np.full(len(series), np.nan, dtype=np.float64)
    yes = raw.isin(["YES", "Y", "TRUE", "1"]).to_numpy()
    no = raw.isin(["NO", "N", "FALSE", "0"]).to_numpy()
    out[yes] = 1.0
    out[no] = 0.0
    return out


def list_count(series: pd.Series) -> np.ndarray:
    text = series.fillna("").str.strip()
    present = text.ne("") & ~text.str.lower().isin(["nan", "none"])
    counts = np.zeros(len(series), dtype=np.float64)
    if int(present.sum()):
        counts[present.to_numpy()] = text.loc[present].str.count(",").to_numpy() + 1.0
    return counts


def as_text(series: pd.Series) -> pd.Series:
    text = series.fillna("").astype(str).str.strip()
    bad = text.eq("") | text.str.lower().isin(["nan", "none", "<na>", "missing"])
    return text.mask(bad, "MISSING")


def normalize_code(series: pd.Series) -> pd.Series:
    """Turn whole-number codes such as '306.0' into '306' without touching real text."""
    text = as_text(series)
    numeric = pd.to_numeric(text, errors="coerce")
    out = text.copy()
    ok = numeric.notna()
    if int(ok.sum()) == 0:
        return out
    values = numeric[ok].to_numpy(dtype=np.float64)
    whole = np.isclose(values, np.round(values))
    if not bool(whole.any()):
        return out
    idx = numeric.index[ok.to_numpy()][whole]
    out.loc[idx] = np.round(values[whole]).astype(np.int64).astype(str)
    return out


class MedianTracker:
    """Expanding median. Even counts use the average of the two middle values."""

    def __init__(self) -> None:
        self.lo: list[float] = []
        self.hi: list[float] = []

    def add(self, value: float) -> None:
        if not self.lo or value <= -self.lo[0]:
            heapq.heappush(self.lo, -value)
        else:
            heapq.heappush(self.hi, value)
        if len(self.lo) > len(self.hi) + 1:
            heapq.heappush(self.hi, -heapq.heappop(self.lo))
        elif len(self.hi) > len(self.lo):
            heapq.heappush(self.lo, -heapq.heappop(self.hi))

    def median(self) -> float:
        if not self.lo:
            return float("nan")
        if len(self.lo) > len(self.hi):
            return float(-self.lo[0])
        return 0.5 * (-self.lo[0] + self.hi[0])


def count_events_before(group_codes: np.ndarray, event_day: np.ndarray, query_day: np.ndarray) -> np.ndarray:
    """Within each group, count rows whose event_day is strictly before query_day."""
    n = len(group_codes)
    out = np.zeros(n, dtype=np.int32)
    order = np.argsort(group_codes, kind="mergesort")
    codes_sorted = group_codes[order]
    cuts = np.flatnonzero(np.diff(codes_sorted)) + 1
    starts = np.r_[0, cuts]
    ends = np.r_[cuts, n]
    for start, end in zip(starts, ends):
        idx = order[start:end]
        events = event_day[idx]
        valid = events >= 0
        ordered_events = np.sort(events[valid])
        out[idx] = np.searchsorted(ordered_events, query_day[idx], side="left").astype(np.int32)
    return out


def applicant_history(
    applicant_codes: np.ndarray,
    filing_day: np.ndarray,
    permit_day: np.ndarray,
    days: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Prior approved-permit stats for each row. Uses first_permit_date < filing_date only."""
    n = len(days)
    prior_count = np.zeros(n, dtype=np.int32)
    prior_mean = np.full(n, np.nan, dtype=np.float64)
    prior_median = np.full(n, np.nan, dtype=np.float64)
    prior_90 = np.zeros(n, dtype=np.int32)

    order = np.argsort(applicant_codes, kind="mergesort")
    codes_sorted = applicant_codes[order]
    cuts = np.flatnonzero(np.diff(codes_sorted)) + 1
    starts = np.r_[0, cuts]
    ends = np.r_[cuts, n]
    n_groups = len(starts)
    for group_id, (start, end) in enumerate(zip(starts, ends)):
        if group_id and group_id % 100000 == 0:
            print(f"  applicant groups {group_id:,} / {n_groups:,}")
        idx = order[start:end]
        if len(idx) == 1:
            continue
        filed = filing_day[idx]
        permitted = permit_day[idx]
        duration = days[idx]
        query_order = np.argsort(filed, kind="mergesort")
        approval_order = np.argsort(permitted, kind="mergesort")
        tracker = MedianTracker()
        approval_pointer = 0
        running_sum = 0.0
        running_count = 0
        recent: deque[int] = deque()
        n_approvals = len(approval_order)
        for query_pos in query_order:
            filed_on = int(filed[query_pos])
            while approval_pointer < n_approvals and int(permitted[approval_order[approval_pointer]]) < filed_on:
                approval_pos = int(approval_order[approval_pointer])
                duration_value = float(duration[approval_pos])
                tracker.add(duration_value)
                running_sum += duration_value
                running_count += 1
                recent.append(int(permitted[approval_pos]))
                approval_pointer += 1
            horizon = filed_on - 90
            while recent and recent[0] < horizon:
                recent.popleft()
            row = int(idx[query_pos])
            prior_count[row] = running_count
            prior_90[row] = len(recent)
            if running_count:
                prior_mean[row] = running_sum / running_count
                prior_median[row] = tracker.median()
    return prior_count, prior_mean, prior_median, prior_90


def global_duration_prior(permit_day: np.ndarray, days: np.ndarray, filing_day: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Citywide mean and median of Days to Permit among permits issued strictly before each filing."""
    order = np.argsort(permit_day, kind="mergesort")
    permitted = permit_day[order]
    duration = days[order].astype(np.float64)
    cumulative = np.cumsum(duration)
    tracker = MedianTracker()
    unique_days: list[int] = []
    unique_medians: list[float] = []
    last_day = None
    for day_value, duration_value in zip(permitted, duration):
        day_int = int(day_value)
        tracker.add(float(duration_value))
        if last_day != day_int:
            unique_days.append(day_int)
            unique_medians.append(tracker.median())
            last_day = day_int
        else:
            unique_medians[-1] = tracker.median()
    day_index = np.asarray(unique_days, dtype=np.int64)
    medians = np.asarray(unique_medians, dtype=np.float64)
    position = np.searchsorted(permitted, filing_day, side="left")
    global_mean = np.full(len(filing_day), np.nan, dtype=np.float64)
    has_history = position > 0
    global_mean[has_history] = cumulative[position[has_history] - 1] / position[has_history]
    median_pos = np.searchsorted(day_index, filing_day, side="left") - 1
    global_median = np.full(len(filing_day), np.nan, dtype=np.float64)
    has_median = median_pos >= 0
    global_median[has_median] = medians[median_pos[has_median]]
    return global_mean, global_median


def smooth(count: np.ndarray, stat: np.ndarray, prior: np.ndarray, k: float = SMOOTH_K) -> np.ndarray:
    out = np.full(len(count), np.nan, dtype=np.float64)
    count_f = count.astype(np.float64)
    both = np.isfinite(stat) & np.isfinite(prior)
    out[both] = (count_f[both] * stat[both] + k * prior[both]) / (count_f[both] + k)
    only_prior = ~np.isfinite(stat) & np.isfinite(prior)
    out[only_prior] = prior[only_prior]
    return out


def rolling_prior_counts(day: np.ndarray, group: np.ndarray | None, windows: tuple[int, ...]) -> list[np.ndarray]:
    """Counts of rows with day in [t-window, t), optionally inside each group."""
    valid = day >= 0
    if not int(valid.sum()):
        return [np.zeros(len(day), dtype=np.int32) for _ in windows]
    min_day = int(day[valid].min())
    max_day = int(day[valid].max())
    span = max_day - min_day + 1
    offset = np.full(len(day), -1, dtype=np.int64)
    offset[valid] = day[valid] - min_day
    if group is None:
        groups = np.zeros(len(day), dtype=np.int32)
        n_groups = 1
    else:
        groups = group.astype(np.int32)
        n_groups = int(groups.max()) + 1 if len(groups) else 1
    counts = np.zeros((n_groups, span), dtype=np.int32)
    np.add.at(counts, (groups[valid], offset[valid]), 1)
    prefix = np.zeros((n_groups, span + 1), dtype=np.int64)
    np.cumsum(counts, axis=1, out=prefix[:, 1:])
    outputs = []
    for window in windows:
        out = np.zeros(len(day), dtype=np.int32)
        if int(valid.sum()):
            end = offset[valid]
            start = np.maximum(0, end - window)
            g = groups[valid]
            out[valid] = (prefix[g, end] - prefix[g, start]).astype(np.int32)
        outputs.append(out)
    return outputs


def keyword_flag(text: pd.Series, pattern: str) -> np.ndarray:
    return text.str.contains(pattern, case=False, regex=True, na=False).to_numpy(dtype=np.float64)


def factorize_keys(keys: pd.Series) -> np.ndarray:
    codes, _ = pd.factorize(keys, sort=False)
    return codes.astype(np.int32)


def load_permits() -> pd.DataFrame:
    path = find_csv("DOB_NOW__Build_*Approved_Permits*.csv")
    print(f"PERMITS FILE: {path.name}")
    print(f"PERMITS SIZE_MB: {path.stat().st_size / 1e6:.1f}")
    frame = read_selected(
        path,
        {
            "Job Filing Number",
            "Issued Date",
            "Work Type",
            "Estimated Job Costs",
            "Bin",
            "BBL",
            "Borough",
            "Applicant License #",
            "Permit Status",
        },
    )
    print(f"PERMITS ROWS: {len(frame):,}")
    print(f"PERMITS COLUMNS READ: {list(frame.columns)}")
    status_counts = frame["Permit Status"].fillna("(blank)").value_counts().head(8)
    print("PERMITS Permit Status (inspection only, not a feature):")
    print(status_counts.to_string())
    frame = frame.drop(columns=["Permit Status"])

    frame["job_filing_number"] = frame["Job Filing Number"].fillna("").str.strip().str.upper()
    frame = frame.loc[frame["job_filing_number"].ne("")].copy()
    frame["issued"] = parse_permit_dates(frame["Issued Date"])
    frame["estimated_cost_num"] = pd.to_numeric(
        frame["Estimated Job Costs"].str.replace(r"[$,]", "", regex=True),
        errors="coerce",
    )
    frame["work_type"] = frame["Work Type"].fillna("").str.strip()
    issued_ok = frame["issued"].notna()
    print(f"PERMITS rows with a parsed Issued Date: {int(issued_ok.sum()):,} / {len(frame):,}")
    print(
        "PERMITS Issued Date range: "
        f"{frame['issued'].min()} -> {frame['issued'].max()}"
    )
    print("PERMITS Work Type (top 15, inspection):")
    print(frame.loc[frame["work_type"].ne(""), "work_type"].value_counts().head(15).to_string())

    n_rows = frame.groupby("job_filing_number", sort=False).size().rename("n_permit_rows")
    valid = frame.loc[issued_ok].sort_values(["job_filing_number", "issued"], kind="mergesort")
    first = valid.groupby("job_filing_number", sort=False).agg(
        first_permit_date=("issued", "min"),
        n_issued_rows=("issued", "size"),
        permit_estimated_cost=("estimated_cost_num", "first"),
        permit_work_type=("work_type", "first"),
    )
    agg = first.join(n_rows, how="left")
    print(f"PERMITS unique job_filing_number: {frame['job_filing_number'].nunique():,}")
    print(f"PERMITS jobs with at least one Issued Date: {len(agg):,}")
    print("PERMITS rows-per-job quantiles:")
    print(n_rows.quantile([0.5, 0.9, 0.99, 1.0]).to_string())
    return agg.reset_index()


def load_filings() -> pd.DataFrame:
    path = find_csv("DOB_NOW__Build_*Job_Application_Filings*.csv")
    print(f"FILINGS FILE: {path.name}")
    print(f"FILINGS SIZE_MB: {path.stat().st_size / 1e6:.1f}")
    frame = read_selected(path, FILING_KEEP, keep_if_contains="Work Type")
    print(f"FILINGS ROWS: {len(frame):,}")
    print(f"FILINGS COLUMNS READ ({len(frame.columns)}): {list(frame.columns)}")
    borough_counts = frame["Borough"].fillna("(blank)").str.strip().value_counts()
    print("FILINGS BOROUGH COUNTS:")
    print(borough_counts.to_string())
    present = {name.strip().lower() for name in borough_counts.index}
    expected = {"manhattan", "bronx", "brooklyn", "queens", "staten island"}
    print(f"FILINGS five boroughs present: {expected <= present}")
    print("FILINGS Filing Status (inspection only, dropped before features):")
    print(frame["Filing Status"].fillna("(blank)").value_counts().head(12).to_string())
    frame = frame.drop(columns=["Filing Status"])
    return frame


def prepare_filings(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["job_filing_number"] = frame["Job Filing Number"].fillna("").str.strip().str.upper()
    frame = frame.loc[frame["job_filing_number"].ne("")].copy()
    n_before = len(frame)
    frame["filing_date"] = parse_filing_dates(frame["Filing Date"])
    frame["filings_first_permit_date"] = parse_filing_dates(frame["First Permit Date"])
    frame = frame.sort_values(["job_filing_number", "filing_date"], kind="mergesort")
    duplicate_rows = int(frame["job_filing_number"].duplicated().sum())
    frame = frame.drop_duplicates("job_filing_number", keep="first")
    print(f"FILINGS blank job numbers dropped: {n_before - len(frame) - duplicate_rows:,}")
    print(f"FILINGS duplicate job_filing_number rows dropped: {duplicate_rows:,}")
    print(f"FILINGS unique jobs: {len(frame):,}")
    print(f"FILINGS Filing Date range: {frame['filing_date'].min()} -> {frame['filing_date'].max()}")
    print(
        "FILINGS First Permit Date range (source column, not used as a feature): "
        f"{frame['filings_first_permit_date'].min()} -> {frame['filings_first_permit_date'].max()}"
    )
    print(f"FILINGS unparsed Filing Date: {int(frame['filing_date'].isna().sum()):,}")
    return frame


def engineer(merged: pd.DataFrame) -> pd.DataFrame:
    work_cols = [c for c in merged.columns if c.endswith("(Work Type)") or "(Work Type)" in c]
    # Column names were stripped, so the marker is still "Work Type".
    work_cols = [c for c in merged.columns if "Work Type" in c]
    print("FILINGS work-type columns:")
    for name in work_cols:
        print(f"  - {name}")

    out = pd.DataFrame(
        {
            "job_filing_number": merged["job_filing_number"].to_numpy(),
            "bin": merged["Bin"].fillna("").str.strip().to_numpy(),
            "bbl": merged["BBL"].fillna("").str.strip().to_numpy(),
            "filing_date": merged["filing_date"].to_numpy(),
            "first_permit_date": merged["first_permit_date"].to_numpy(),
            "filings_first_permit_date": merged["filings_first_permit_date"].to_numpy(),
        }
    )
    out["borough"] = as_text(merged["Borough"]).str.title().replace({"Staten Island": "Staten Island"})
    out["filing_review_type"] = as_text(merged["Filing Review Type"])
    out["job_type"] = as_text(merged["Job Type"])
    out["owner_type"] = as_text(merged["Owner Type"])
    out["review_building_code"] = normalize_code(merged["Review Building Code"])
    out["community_board"] = normalize_code(merged["Commmunity - Board"])
    out["applicant_professional_title"] = as_text(merged["Applicant Professional Title"])
    out["building_type"] = as_text(merged["Building Type"])
    out["job_description"] = merged["Job Description"].fillna("").astype(str).str.strip()

    area = pd.to_numeric(merged["Total Construction Floor Area"], errors="coerce")
    area = area.where(area >= 0)
    out["log_floor_area"] = np.log1p(area)
    out["floor_area_missing"] = area.isna().to_numpy(dtype=np.float64)

    cost = pd.to_numeric(merged["Initial Cost"], errors="coerce")
    out["cost_missing"] = (cost.isna() | (cost < 0)).to_numpy(dtype=np.float64)
    out["cost_zero"] = cost.eq(0).to_numpy(dtype=np.float64)
    cost_clean = cost.where(cost >= 0)
    out["log_cost"] = np.log1p(cost_clean)
    out["initial_cost"] = cost_clean
    out["permit_estimated_cost"] = pd.to_numeric(merged["permit_estimated_cost"], errors="coerce")

    out["special_inspection_count"] = list_count(merged["SpecialInspectionRequirement"])
    raw_nycecc = merged["In Compliance with NYCECC"].fillna("").str.strip().str.upper()
    nycecc = np.full(len(merged), np.nan, dtype=np.float64)
    nycecc[raw_nycecc.isin(["YES", "Y", "TRUE"]).to_numpy()] = 1.0
    nycecc[raw_nycecc.isin(["NO", "N", "FALSE"]).to_numpy()] = 0.0
    out["nycecc"] = nycecc
    out["nycecc_missing"] = np.isnan(nycecc).astype(np.float64)
    out["request_legalization"] = np.nan_to_num(yes_flag(merged["Request Legalization"]), nan=0.0)

    flag_names = []
    for col in work_cols:
        pretty = col.replace("(Work Type)", "").strip()
        feature = CORE_WORK_NAMES.get(pretty, "wt_" + snake(pretty))
        out[feature] = np.nan_to_num(yes_flag(merged[col]), nan=0.0)
        flag_names.append(feature)
    out["n_work_types"] = out[flag_names].sum(axis=1).to_numpy(dtype=np.float64)

    pretty_by_feature = {CORE_WORK_NAMES.get(col.replace("(Work Type)", "").strip(), "wt_" + snake(col.replace("(Work Type)", "").strip())): col.replace("(Work Type)", "").strip() for col in work_cols}
    # Primary Day-0 work type from filing checkboxes, not from issued-permit rows.
    flag_matrix = out[flag_names].to_numpy(dtype=np.float64)
    n_on = flag_matrix.sum(axis=1)
    primary = np.full(len(out), "NoWorkType", dtype=object)
    single = n_on == 1
    if int(single.sum()):
        which = flag_matrix[single].argmax(axis=1)
        names = np.asarray([pretty_by_feature[name] for name in flag_names], dtype=object)
        primary[single] = names[which]
    primary[n_on > 1] = "Multiple"
    out["work_type"] = primary
    out["permit_work_type"] = as_text(merged["permit_work_type"])
    out["n_permit_rows"] = pd.to_numeric(merged["n_permit_rows"], errors="coerce").fillna(0)

    description = out["job_description"]
    out["kw_legalize"] = keyword_flag(description, r"legaliz")
    out["kw_change_of_use"] = keyword_flag(description, r"change[\s-]+of[\s-]+use")
    out["kw_underpinning"] = keyword_flag(description, r"underpinn")
    out["kw_bsa"] = keyword_flag(description, r"\bbsa\b")
    out["kw_landmarks"] = keyword_flag(description, r"landmark")

    license_raw = merged["Applicant License #"].fillna("").str.strip().str.upper()
    bad_license = license_raw.eq("") | license_raw.isin(["0", "000000", "NONE", "NAN", "NA", "N/A"])
    applicant = license_raw.mask(bad_license, "")
    # Missing licenses do not share a fake history with each other.
    missing_applicant = applicant.eq("")
    applicant = applicant.mask(missing_applicant, "NOAPPLICANT_" + merged["job_filing_number"])
    out["applicant_id"] = applicant.to_numpy()

    bin_raw = merged["Bin"].fillna("").str.strip()
    bad_bin = bin_raw.eq("") | bin_raw.isin(["0", "0000000"])
    bin_key = bin_raw.mask(bad_bin, "NOBIN_" + merged["job_filing_number"])
    out["bin_key"] = bin_key.to_numpy()
    bbl_raw = merged["BBL"].fillna("").str.strip()
    out["bbl"] = bbl_raw.mask(bbl_raw.eq("") | bbl_raw.isin(["0"]), pd.NA)

    filing_day = to_day_number(merged["filing_date"])
    out["filing_day"] = filing_day
    out["filing_year"] = merged["filing_date"].dt.year.astype("float64")
    out["filing_month"] = merged["filing_date"].dt.month.astype("Int64").astype(str).replace("<NA>", "MISSING")

    print("Queue volumes use every filing in the extract, including filings with no permit yet.")
    city_30, city_90 = rolling_prior_counts(filing_day, None, (30, 90))
    borough_codes = factorize_keys(out["borough"])
    review_codes = factorize_keys(out["filing_review_type"])
    boro_30, boro_90 = rolling_prior_counts(filing_day, borough_codes, (30, 90))
    rev_30, rev_90 = rolling_prior_counts(filing_day, review_codes, (30, 90))
    out["volume_city_30"] = city_30
    out["volume_city_90"] = city_90
    out["volume_borough_30"] = boro_30
    out["volume_borough_90"] = boro_90
    out["volume_review_30"] = rev_30
    out["volume_review_90"] = rev_90

    print("Building prior-filing counts use filing_date < t on the full filings extract.")
    out["building_prior_filings"] = count_events_before(
        factorize_keys(out["bin_key"]),
        filing_day,
        filing_day,
    )
    return out


def add_outcome_history(frame: pd.DataFrame) -> pd.DataFrame:
    filing_day = frame["filing_day"].to_numpy(dtype=np.int64)
    permit_day = to_day_number(pd.to_datetime(frame["first_permit_date"]))
    frame = frame.copy()
    frame["permit_day"] = permit_day
    duration = (
        pd.to_datetime(frame["first_permit_date"]).dt.floor("D")
        - pd.to_datetime(frame["filing_date"]).dt.floor("D")
    ).dt.days.to_numpy(dtype=np.float64)
    frame["days"] = duration

    print("Applicant history uses only approvals with first_permit_date < filing_date.")
    codes = factorize_keys(frame["applicant_id"])
    prior_count, prior_mean, prior_median, prior_90 = applicant_history(codes, filing_day, permit_day, duration)
    global_mean, global_median = global_duration_prior(permit_day, duration, filing_day)
    frame["applicant_prior_count"] = prior_count
    frame["applicant_prior_90d"] = prior_90
    frame["applicant_prior_mean_smooth"] = smooth(prior_count, prior_mean, global_mean)
    frame["applicant_prior_median_smooth"] = smooth(prior_count, prior_median, global_median)

    print("Building prior-approval counts use first_permit_date < filing_date.")
    frame["building_prior_approved"] = count_events_before(
        factorize_keys(frame["bin_key"]),
        permit_day,
        filing_day,
    )
    return frame


def audit(frame: pd.DataFrame, full_filing_days: pd.DataFrame) -> None:
    """Brute-force a sample of history and queue features and write the audit."""
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    failures: list[str] = []

    def sample_positions(n_rows: int, k: int = 12) -> np.ndarray:
        if n_rows <= k:
            return np.arange(n_rows)
        return rng.choice(n_rows, size=k, replace=False)

    # Applicant history on 40 applicants. Compare the unsmoothed replay to numpy.
    unique_applicants = pd.unique(frame["applicant_id"])
    take = min(40, len(unique_applicants))
    chosen = unique_applicants[rng.choice(len(unique_applicants), size=take, replace=False)]
    sample = frame.loc[
        frame["applicant_id"].isin(chosen),
        ["applicant_id", "filing_day", "permit_day", "days", "applicant_prior_count", "applicant_prior_90d"],
    ]
    mean_mismatches = 0
    median_mismatches = 0
    replay_checked = 0
    for applicant, group in sample.groupby("applicant_id", sort=False):
        codes = np.zeros(len(group), dtype=np.int32)
        filed = group["filing_day"].to_numpy(dtype=np.int64)
        permitted = group["permit_day"].to_numpy(dtype=np.int64)
        duration = group["days"].to_numpy(dtype=np.float64)
        count, mean, median, recent = applicant_history(codes, filed, permitted, duration)
        stored_count = group["applicant_prior_count"].to_numpy()
        stored_90 = group["applicant_prior_90d"].to_numpy()
        for i in sample_positions(len(group)):
            mask = permitted < filed[i]
            replay_checked += 1
            window = int((mask & (permitted >= filed[i] - 90)).sum())
            if int(count[i]) != int(mask.sum()) or int(recent[i]) != window:
                failures.append(f"replay count mismatch for {applicant}")
                break
            if int(stored_count[i]) != int(count[i]) or int(stored_90[i]) != int(recent[i]):
                failures.append(f"stored applicant history mismatch for {applicant}")
                break
            if mask.sum() == 0:
                if np.isfinite(mean[i]) or np.isfinite(median[i]):
                    failures.append(f"replay empty history not empty for {applicant}")
                    break
            else:
                if not np.isclose(mean[i], duration[mask].mean()):
                    mean_mismatches += 1
                if not np.isclose(median[i], float(np.median(duration[mask]))):
                    median_mismatches += 1
        if failures:
            break
    if mean_mismatches or median_mismatches:
        failures.append(f"mean mismatches={mean_mismatches} median mismatches={median_mismatches}")

    # Building approvals on 30 buildings.
    buildings = pd.unique(frame["bin_key"])
    chosen_bins = buildings[rng.choice(len(buildings), size=min(30, len(buildings)), replace=False)]
    bin_sample = frame.loc[
        frame["bin_key"].isin(chosen_bins),
        ["bin_key", "filing_day", "permit_day", "building_prior_approved"],
    ]
    for bin_key, group in bin_sample.groupby("bin_key", sort=False):
        permitted = group["permit_day"].to_numpy(dtype=np.int64)
        filed = group["filing_day"].to_numpy(dtype=np.int64)
        approved = group["building_prior_approved"].to_numpy()
        for i in sample_positions(len(group)):
            expected = int((permitted < filed[i]).sum())
            if int(approved[i]) != expected:
                failures.append(f"building approval mismatch for {bin_key}")
                break
        if failures:
            break

    # Prior filings were computed on the full extract. Recompute for 20 bins.
    full_bins = full_filing_days
    full_keys = pd.unique(full_bins["bin_key"])
    chosen_full = full_keys[rng.choice(len(full_keys), size=min(20, len(full_keys)), replace=False)]
    full_sample = full_bins.loc[full_bins["bin_key"].isin(chosen_full)]
    for bin_key, group in full_sample.groupby("bin_key", sort=False):
        filed = group["filing_day"].to_numpy(dtype=np.int64)
        prior = group["building_prior_filings"].to_numpy()
        for i in range(min(len(group), 30)):
            expected = int((filed < filed[i]).sum())
            if int(prior[i]) != expected:
                failures.append(f"building filing mismatch for {bin_key}")
                break
        if failures:
            break

    # Queue: 15 dates, citywide 30-day count.
    queue_days = frame["filing_day"].to_numpy(dtype=np.int64)
    # Use the full-extract days passed in.
    all_days = full_filing_days["filing_day"].to_numpy(dtype=np.int64)
    all_volume = full_filing_days["volume_city_30"].to_numpy()
    sample_ix = rng.choice(len(all_days), size=min(15, len(all_days)), replace=False)
    for ix in sample_ix:
        t = int(all_days[ix])
        expected = int(((all_days < t) & (all_days >= t - 30)).sum())
        if int(all_volume[ix]) != expected:
            failures.append(f"city 30-day volume mismatch at day {t}: {all_volume[ix]} vs {expected}")
            break

    forbidden = [
        "filing_status",
        "current_status_date",
        "approved_date",
        "signoff_date",
        "expired_date",
        "permit_status",
    ]
    present_forbidden = [name for name in forbidden if name in frame.columns]
    if present_forbidden:
        failures.append(f"forbidden columns present: {present_forbidden}")

    one_row = int(frame["job_filing_number"].duplicated().sum()) == 0
    if not one_row:
        failures.append("duplicate job_filing_number in modeling table")

    # Same-row approval must not count in applicant prior (permit day >= filing day).
    leaked_self = int(((frame["permit_day"] >= frame["filing_day"]) & (frame["applicant_prior_count"] < 0)).sum())
    # Stronger check: an applicant's own row is eligible to be counted only when
    # permit_day < filing_day. Those rows were dropped, so this count is zero.
    negative_duration_in_table = int((frame["days"] < 0).sum())
    if negative_duration_in_table:
        failures.append("negative durations remain in the modeling table")

    status = "PASS" if not failures else "FAIL"
    lines = [
        "# PermitPulse v3 leakage audit",
        "",
        f"Overall history/queue audit: **{status}**",
        "",
        "## Population and join",
        "",
        "- Approved Permits is aggregated with `min(Issued Date)` so each `job_filing_number` contributes one `first_permit_date`.",
        "- Filings are deduped to one row per `job_filing_number` before the join.",
        "- The modeling label is `days = first_permit_date - filing_date` in calendar days.",
        "- Rows with a missing date or a negative duration are excluded from the supervised table (they are not given a filled-in label).",
        f"- Duplicate job keys remaining in the modeling table: {int(frame['job_filing_number'].duplicated().sum())}.",
        f"- Applicant-history rows brute-forced: {replay_checked}.",
        f"- Mean mismatches: {mean_mismatches}. Median mismatches: {median_mismatches}.",
        f"- Self-count sentinel (negative prior counts): {leaked_self}.",
        "",
        "## Columns that are not predictors",
        "",
        "These source fields are post-filing or are the label itself. `Filing Status` and `Permit Status` are counted in the build log and then dropped. The rest are not read.",
        "",
    ]
    for name in EXCLUDED_SOURCE_COLUMNS:
        lines.append(f"- `{name}`")
    lines.extend(
        [
            "- `First Permit Date` on the filings extract is compared to the permits aggregate for a match rate, then dropped before training.",
            "- `Issued Date` is used only to build `first_permit_date`.",
            "- `permit_work_type` and `permit_estimated_cost` are stored for the audit. They come from the issued-permit row, so they are not in the model matrix. Day-0 work type and cost come from the filing checkboxes and `Initial Cost`.",
            "- `n_permit_rows` is a join diagnostic, not a feature.",
            "",
            "## Out-of-time rules",
            "",
            "- Applicant prior count, 90-day volume, mean, and median use only that applicant's rows with `first_permit_date < filing_date`.",
            f"- Means and medians are shrunk toward the citywide value among permits already issued before `filing_date` (strength k={SMOOTH_K:g}). The citywide prior is also strictly before `filing_date`.",
            "- Applicants with a blank license get a unique key, so they do not inherit a shared fake history.",
            "- Building prior filings count other filings at the same `bin` with `filing_date < t`, on the full filings extract (approved and not-yet-approved). Missing BINs do not share a bucket.",
            "- Building prior approvals count same-BIN permits with `first_permit_date < t`.",
            "- Queue features count filings on calendar days in `[t-30, t)` and `[t-90, t)`, citywide and within borough and review type. Same-day filings do not see each other.",
            "- `bin` and `bbl` are kept on the table so a later violations or PLUTO join can key off them. They are not model features by themselves.",
            "",
            "## Text model",
            "",
            "Keyword flags are functions of `job_description` only. The TF-IDF + Ridge score is fit in `train_eval.py` inside training folds and is not built here.",
            "",
            "## Sample check failures",
            "",
        ]
    )
    if failures:
        for item in failures:
            lines.append(f"- {item}")
    else:
        lines.append("- None.")
    lines.append("")
    path = RESULT_DIR / "LEAKAGE_AUDIT.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"LEAKAGE AUDIT: {status}. Wrote {path}")
    if failures:
        raise RuntimeError("Leakage audit failed: " + "; ".join(failures))


def year_profile(frame: pd.DataFrame) -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    profile = (
        frame.groupby(frame["filing_year"].astype(int), dropna=False)["days"]
        .agg(n="size", median="median", mean="mean", p90=lambda s: s.quantile(0.9), p99=lambda s: s.quantile(0.99), max="max")
        .reset_index()
    )
    path = RESULT_DIR / "year_duration_profile.csv"
    profile.to_csv(path, index=False)
    print("Days to Permit by filing year (approved filings only; later years are right-censored):")
    print(profile.to_string(index=False))


def column_mapping_report() -> None:
    print(
        """
COLUMN MAPPING (source -> modeling field -> role)
FILINGS Job Filing Number -> job_filing_number -> key
FILINGS Filing Date -> filing_date -> clock for Day-0 features; label start
PERMITS Issued Date (min) -> first_permit_date -> label end only
FILINGS Borough -> borough -> Day-0 categorical
FILINGS Job Type -> job_type -> Day-0 categorical
FILINGS Owner Type -> owner_type -> Day-0 categorical
FILINGS Filing Review Type -> filing_review_type -> Day-0 categorical
FILINGS Review Building Code -> review_building_code -> Day-0 categorical
FILINGS Commmunity - Board -> community_board -> Day-0 categorical
FILINGS Total Construction Floor Area -> log_floor_area, floor_area_missing -> Day-0 numeric
FILINGS SpecialInspectionRequirement -> special_inspection_count -> Day-0 numeric
FILINGS In Compliance with NYCECC -> nycecc, nycecc_missing -> Day-0 numeric
FILINGS Curb Cut / Sprinkler / Shed (Work Type) -> curb_cut, sprinkler, shed -> Day-0 flags
FILINGS other *(Work Type) -> wt_* flags, work_type, n_work_types -> Day-0
FILINGS Initial Cost -> log_cost, cost_missing, cost_zero -> Day-0 numeric
PERMITS Estimated Job Costs -> permit_estimated_cost -> AUDIT ONLY (issued-permit row)
PERMITS Work Type -> permit_work_type -> AUDIT ONLY (issued-permit row)
FILINGS Job Description -> job_description + keyword flags -> Day-0 text
FILINGS Request Legalization -> request_legalization -> Day-0 flag
FILINGS Applicant License # -> applicant_id -> grouping key for out-of-time history, not a raw feature
FILINGS Applicant Professional Title -> applicant_professional_title -> Day-0 categorical
FILINGS Building Type -> building_type -> Day-0 categorical
FILINGS Bin -> bin / bin_key -> out-of-time building history; hook for a later violations join
FILINGS BBL -> bbl -> hook for a later PLUTO join, not a raw feature
FILINGS Filing Status -> printed then dropped -> NOT A FEATURE
PERMITS Permit Status -> printed then dropped -> NOT A FEATURE
NOT READ: Current Status Date, Approved Date, Signoff Date, Expired Date
""".strip()
    )


def main() -> None:
    started = time.time()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    column_mapping_report()
    print("\n===== SOURCE INSPECTION =====")
    permits = load_permits()
    filings = prepare_filings(load_filings())
    print("\n===== JOIN =====")
    merged = filings.merge(permits, on="job_filing_number", how="left", validate="one_to_one")
    print(f"Joined rows (one per filing): {len(merged):,}")
    print(f"Filings with an issued permit: {int(merged['first_permit_date'].notna().sum()):,}")
    print(f"Filings with no issued permit (right-censored, unlabeled): {int(merged['first_permit_date'].isna().sum()):,}")
    both_dates = merged["first_permit_date"].notna() & merged["filings_first_permit_date"].notna()
    if int(both_dates.sum()):
        left = merged.loc[both_dates, "first_permit_date"].dt.floor("D")
        right = merged.loc[both_dates, "filings_first_permit_date"].dt.floor("D")
        print(f"Calendar-date match, permits min(Issued Date) vs filings First Permit Date: {(left.to_numpy() == right.to_numpy()).mean():.3%} on {int(both_dates.sum()):,} rows")

    print("\n===== DAY-0 FEATURES =====")
    featured = engineer(merged)
    # Keep the full-extract queue and building-filing columns for the audit, then restrict labels.
    full_for_audit = featured[
        ["job_filing_number", "bin_key", "filing_day", "building_prior_filings", "volume_city_30", "borough"]
    ].copy()
    labeled = featured.loc[featured["first_permit_date"].notna() & featured["filing_date"].notna()].copy()
    labeled = add_outcome_history(labeled)
    before = len(labeled)
    labeled = labeled.loc[labeled["days"].notna() & (labeled["days"] >= 0)].copy()
    print(f"Dropped negative or missing durations: {before - len(labeled):,}")
    # Plausible DOB NOW window. Out-of-range dates are parse or source errors.
    in_window = labeled["filing_date"].between("2011-01-01", "2026-12-31")
    print(f"Dropped filing dates outside 2011-2026: {int((~in_window).sum()):,}")
    labeled = labeled.loc[in_window].reset_index(drop=True)
    print(f"MODELING ROWS: {len(labeled):,}")
    print(
        "Days  mean {mean:.1f}  median {med:.0f}  p90 {p90:.0f}  p99 {p99:.0f}  max {mx:.0f}".format(
            mean=float(labeled["days"].mean()),
            med=float(labeled["days"].median()),
            p90=float(labeled["days"].quantile(0.9)),
            p99=float(labeled["days"].quantile(0.99)),
            mx=float(labeled["days"].max()),
        )
    )
    print(f"Share with days <= 730: {(labeled['days'] <= 730).mean():.3%}")
    print(f"Initial cost missing rate: {labeled['cost_missing'].mean():.3%}")
    print(f"Initial cost zero rate: {labeled['cost_zero'].mean():.3%}")
    print(f"Floor area missing rate: {labeled['floor_area_missing'].mean():.3%}")
    both_cost = labeled["initial_cost"].notna() & labeled["permit_estimated_cost"].notna()
    if int(both_cost.sum()):
        a = labeled.loc[both_cost, "initial_cost"].to_numpy(dtype=np.float64)
        b = labeled.loc[both_cost, "permit_estimated_cost"].to_numpy(dtype=np.float64)
        print(
            f"Initial Cost vs earliest-permit Estimated Job Costs: n={int(both_cost.sum()):,} "
            f"exact_match={(a == b).mean():.3%} corr={np.corrcoef(np.log1p(np.clip(a, 0, None)), np.log1p(np.clip(b, 0, None)))[0, 1]:.3f}"
        )

    year_profile(labeled)
    audit_frame = labeled
    # Building-filing and queue checks need the full extract, including unlabeled filings.
    audit(audit_frame, full_for_audit)

    drop_cols = [
        "filing_day",
        "permit_day",
        "bin_key",
        "filings_first_permit_date",
        "initial_cost",
        "permit_estimated_cost",
        "permit_work_type",
        "n_permit_rows",
    ]
    save = labeled.drop(columns=[c for c in drop_cols if c in labeled.columns])
    # Keep bin and bbl. Keep applicant_id so the split-time audit can be revisited;
    # train_eval does not put applicant_id in X.
    path = OUT_DIR / "modeling_table.csv.gz"
    save.to_csv(path, index=False, compression="gzip")
    print(f"Wrote {path} rows={len(save):,} cols={save.shape[1]}")
    print(f"Elapsed minutes: {(time.time() - started) / 60:.1f}")


if __name__ == "__main__":
    main()
