# PermitPulse v3 leakage audit

Overall history/queue audit: **PASS**

## Population and join

- Approved Permits is aggregated with `min(Issued Date)` so each `job_filing_number` contributes one `first_permit_date`.
- Filings are deduped to one row per `job_filing_number` before the join.
- The modeling label is `days = first_permit_date - filing_date` in calendar days.
- Rows with a missing date or a negative duration are excluded from the supervised table (they are not given a filled-in label).
- Duplicate job keys remaining in the modeling table: 0.
- Applicant-history rows brute-forced: 257.
- Mean mismatches: 0. Median mismatches: 0.
- Self-count sentinel (negative prior counts): 0.

## Columns that are not predictors

These source fields are post-filing or are the label itself. `Filing Status` and `Permit Status` are counted in the build log and then dropped. The rest are not read.

- `Filing Status`
- `Current Status Date`
- `Approved Date`
- `Signoff Date`
- `Expired Date`
- `Permit Status`
- `Sequence Number`
- `Tracking Number`
- `First Permit Date` on the filings extract is compared to the permits aggregate for a match rate, then dropped before training.
- `Issued Date` is used only to build `first_permit_date`.
- Permit `Work Type`, `Estimated Job Costs`, and the permit-row count were aggregated for the build log only. On the issued-permit rows, estimated cost matched filing `Initial Cost` on 99.9% of jobs, but those permit-side fields are not written into `modeling_table.csv.gz` and are not in the model matrix. Day-0 work type and cost come from the filing checkboxes and `Initial Cost`.

## Out-of-time rules

- Applicant prior count, 90-day volume, mean, and median use only that applicant's rows with `first_permit_date < filing_date`.
- Means and medians are shrunk toward the citywide value among permits already issued before `filing_date` (strength k=10). The citywide prior is also strictly before `filing_date`.
- Applicants with a blank license get a unique key, so they do not inherit a shared fake history.
- Building prior filings count other filings at the same `bin` with `filing_date < t`, on the full filings extract (approved and not-yet-approved). Missing BINs do not share a bucket.
- Building prior approvals count same-BIN permits with `first_permit_date < t`.
- Queue features count filings on calendar days in `[t-30, t)` and `[t-90, t)`, citywide and within borough and review type. Same-day filings do not see each other.
- `bin` and `bbl` are kept on the table so a later violations or PLUTO join can key off them. They are not model features by themselves.

## Text model

Keyword flags are functions of `job_description` only. The TF-IDF + Ridge score is fit in `train_eval.py` inside training folds and is not built here.

## Sample check failures

- None.

## Text model (train_eval.py)

- `TfidfVectorizer` (2,000 unigrams/bigrams, `min_df=25`, English stop words) and `Ridge(alpha=1)` are fit inside each training protocol only.
- The random 70/30 protocol and the pre-2023 / 2023 protocol each get their own vectorizer. Nothing is fit on the combined modeling table of 556,808 rows.
- Each training row's `text_pred` comes from a 5-fold model that did not see that row (`KFold`, shuffle, seed 42).
- Test descriptions are transformed with a vectorizer fit on the training rows of that protocol and scored by a Ridge model fit on those same training rows.
- Keyword flags (`legalize`, `change of use`, `underpinning`, `BSA`, `landmarks`) are string matches on `job_description`. They do not use the label.
- `applicant_id` is not a model input. Applicant signal enters only through the out-of-time history columns.
- `bin` and `bbl` are not model inputs.
