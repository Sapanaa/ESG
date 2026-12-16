"""01 - Fetch and normalise the World Bank Sovereign ESG Data Portal workbook.

Steps
-----
1. Discover the current workbook URL on the official download page.
2. Download it (skipped if already present unless --force) and validate it.
3. Normalise the wide ``Data`` sheet into long format.
4. Write Parquet files + a provenance log.

Outputs (data/raw/)
-------------------
esg_portal.xlsx, indicators.parquet, countries.parquet,
observations.parquet, framework.parquet, fetch_log.json

Run:  uv run python src/scripts/01-fetch-data.py [--force]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
DOWNLOAD_PAGE = "https://esgdata.worldbank.org/data/download"
WORKBOOK = RAW / "esg_portal.xlsx"
REQUIRED_SHEETS = {"Framework", "Metadata", "Data"}


def discover_workbook_url() -> str:
    html = requests.get(DOWNLOAD_PAGE, timeout=30).text
    hits = re.findall(r'(?:https://esgdata\.worldbank\.org)?(/dist/content/data/download/[^"\']+\.xlsx)', html)
    if not hits:
        sys.exit(f"Could not find a .xlsx link on {DOWNLOAD_PAGE}; the page layout may have changed.")
    return "https://esgdata.worldbank.org" + hits[0]


def download(url: str) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, timeout=300)
    resp.raise_for_status()
    WORKBOOK.write_bytes(resp.content)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download even if workbook exists")
    args = ap.parse_args()

    url = None
    if args.force or not WORKBOOK.exists():
        url = discover_workbook_url()
        print(f"Downloading {url}")
        download(url)
    else:
        print(f"Using existing {WORKBOOK.relative_to(ROOT)} (use --force to re-download)")

    sheets = pd.read_excel(WORKBOOK, sheet_name=None)
    missing = REQUIRED_SHEETS - set(sheets)
    if missing:
        sys.exit(f"Workbook is missing sheets: {sorted(missing)}")
    framework, meta, data = sheets["Framework"], sheets["Metadata"], sheets["Data"]

    # ---- wide -> long -------------------------------------------------
    id_cols = ["ISO3 code", "Economy", "Indicator code", "Indicator name"]
    year_cols = [c for c in data.columns if str(c).isdigit()]
    if not year_cols:
        sys.exit("No year columns found in Data sheet.")

    # The source workbook repeats some country rows verbatim (observed for
    # EN.GHG.CO2.PC.CE.AR5 and NY.GDP.MKTP.KD.ZG). Drop exact copies only;
    # any remaining key collision means conflicting values and must fail loudly.
    n_exact_dup_rows = int(data.duplicated().sum())
    data = data.drop_duplicates().reset_index(drop=True)
    conflicts = int(data.duplicated(["ISO3 code", "Indicator code"]).sum())
    assert conflicts == 0, f"{conflicts} country-indicator rows with conflicting values"
    long = data.melt(id_vars=id_cols, value_vars=year_cols, var_name="year", value_name="value")
    long["year"] = long["year"].astype(int)
    long["value"] = pd.to_numeric(long["value"], errors="coerce")
    long = long.rename(columns={"ISO3 code": "iso3", "Economy": "country", "Indicator code": "indicator_code"})
    obs = long[["iso3", "country", "indicator_code", "year", "value"]].sort_values(
        ["indicator_code", "iso3", "year"]
    ).reset_index(drop=True)

    # ---- catalogues ---------------------------------------------------
    indicators = (
        data[["Indicator code", "Indicator name"]]
        .drop_duplicates()
        .rename(columns={"Indicator code": "indicator_code", "Indicator name": "indicator_name"})
        .reset_index(drop=True)
    )
    countries = meta.rename(
        columns={
            "ISO3 code": "iso3",
            "Economy": "country",
            "Geographic region": "region",
            "Geographic region (abbreviation)": "region_abbr",
            "Income group": "income_group",
            "Income group (abbreviation)": "income_group_abbr",
            "Climate classification": "climate",
        }
    )
    fw = framework.rename(
        columns={
            "ESG Pillar": "esg_pillar",
            "Group": "esg_group",
            "Indicator code": "indicator_code",
            "Indicator name": "indicator_name",
        }
    )

    # ---- validation ---------------------------------------------------
    dup = int(obs.duplicated(["iso3", "indicator_code", "year"]).sum())
    unknown_ind = set(obs["indicator_code"]) - set(indicators["indicator_code"])
    unknown_ctry = set(obs["iso3"]) - set(countries["iso3"])
    fw_not_in_data = set(fw["indicator_code"]) - set(indicators["indicator_code"])
    assert dup == 0, f"{dup} duplicate country-indicator-year rows"
    assert not unknown_ind and not unknown_ctry, (unknown_ind, unknown_ctry)
    assert not fw_not_in_data, f"Framework indicators absent from Data: {fw_not_in_data}"

    obs.to_parquet(RAW / "observations.parquet", index=False)
    indicators.to_parquet(RAW / "indicators.parquet", index=False)
    countries.to_parquet(RAW / "countries.parquet", index=False)
    fw.to_parquet(RAW / "framework.parquet", index=False)

    log = {
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_page": DOWNLOAD_PAGE,
        "workbook_url": url,
        "workbook_sha256": sha256(WORKBOOK),
        "workbook_bytes": WORKBOOK.stat().st_size,
        "n_indicators": len(indicators),
        "n_economies": len(countries),
        "n_years": len(year_cols),
        "year_min": int(obs["year"].min()),
        "year_max": int(obs["year"].max()),
        "n_observation_rows": len(obs),
        "n_non_null": int(obs["value"].notna().sum()),
        "n_framework_rows": len(fw),
        "n_framework_classified": int(fw["esg_pillar"].notna().sum()),
        "framework_pillar_counts": fw["esg_pillar"].value_counts().to_dict(),
        "source_exact_duplicate_rows_dropped": n_exact_dup_rows,
        "duplicate_keys": dup,
    }
    (RAW / "fetch_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
