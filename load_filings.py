"""Load the cleaned DOB NOW filings into the app's Postgres database.

The app keeps a filings table (db/schema.sql in the app repo). This fills it with every filing in
data/dob_now_cleaned.csv.gz, so the database holds the data the model was trained on.
Safe to run again: rows are matched on the job filing number and updated.

The cleaned file lists 6 job filing numbers twice; the table keeps one row for each.

Run with the database's public URL (Railway: the Postgres service's DATABASE_PUBLIC_URL):
    pip install "psycopg[binary]"
    DATABASE_URL="postgresql://..." python load_filings.py
"""
import csv
import gzip
import os
import sys
from datetime import datetime

import psycopg

DATA = "data/dob_now_cleaned.csv.gz"

# The app's schema makes this table; the extra columns are added here too, so the order of runs doesn't matter
TABLE = """
create table if not exists filings (
    job_filing_number text primary key,
    filing_date date not null,
    first_permit_date date not null,
    job_type text not null,
    days_to_permit integer not null
);
alter table filings add column if not exists filing_review_type text;
alter table filings add column if not exists owner_type text;
alter table filings add column if not exists building_code text;
alter table filings add column if not exists community_board text;
alter table filings add column if not exists floor_area numeric;
alter table filings add column if not exists special_inspections integer;
alter table filings add column if not exists energy_code boolean;
alter table filings add column if not exists curb_cut boolean;
alter table filings add column if not exists sprinkler boolean;
alter table filings add column if not exists sidewalk_shed boolean;
"""

COLUMNS = [
    "job_filing_number", "filing_date", "first_permit_date", "job_type", "days_to_permit",
    "filing_review_type", "owner_type", "building_code", "community_board", "floor_area",
    "special_inspections", "energy_code", "curb_cut", "sprinkler", "sidewalk_shed",
]


def day(text):
    return datetime.strptime(text, "%m/%d/%Y %I:%M:%S %p").date()


def yes(text):
    return text.strip().upper() == "YES"


def rows():
    with gzip.open(DATA, "rt", newline="") as file:
        for r in csv.DictReader(file):
            yield (
                r["Job Filing Number"],
                day(r["Filing Date"]),
                day(r["First Permit Date"]),
                r["Job Type"],
                round(float(r["Days to Permit"])),
                r["Filing Review Type"],
                r["Owner Type"],
                r["Review Building Code"],
                str(int(float(r["Community Board"]))),
                float(r["Total Construction Floor Area"]),
                int(float(r["Special Inspection Count"])),
                yes(r["In Compliance with NYCECC"]),
                yes(r["Curb Cut"]),
                yes(r["Sprinkler"]),
                yes(r["Shed"]),
            )


def main():
    url = os.environ.get("DATABASE_URL", "").strip()
    if not url:
        sys.exit("Set DATABASE_URL to the database's public URL first.")
    names = ", ".join(COLUMNS)
    updates = ", ".join(f"{c} = excluded.{c}" for c in COLUMNS[1:])
    with psycopg.connect(url) as conn:
        conn.execute(TABLE)
        conn.execute("create temp table staging (like filings) on commit drop")
        count = 0
        with conn.cursor().copy(f"copy staging ({names}) from stdin") as copy:
            for row in rows():
                copy.write_row(row)
                count += 1
        conn.execute(f"""
            insert into filings ({names})
            select distinct on (job_filing_number) {names} from staging order by job_filing_number
            on conflict (job_filing_number) do update set {updates}
        """)
        total = conn.execute("select count(*) from filings").fetchone()[0]
    print(f"Read {count:,} rows from {DATA}. The filings table now has {total:,} filings.")


if __name__ == "__main__":
    main()
