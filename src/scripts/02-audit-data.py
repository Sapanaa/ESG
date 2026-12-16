"""02 - Audit coverage, missingness and key integrity of the ESG observations.

Outputs (data/processed/)
-------------------------
indicator_audit.{parquet,csv}, country_audit.{parquet,csv},
portugal_indicator_coverage.csv, candidate_indicators.csv, audit_summary.json

Run:  uv run python src/scripts/02-audit-data.py
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"
FOCUS = "PRT"  


def coverage(obs: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Per-group counts of non-null observations, plus first/last observed year."""
    nn = obs[obs["value"].notna()]
    g = nn.groupby(by)
    out = g.agg(n_observed=("value", "size"), first_year=("year", "min"), last_year=("year", "max"))
    return out.reset_index()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    obs = pd.read_parquet(RAW / "observations.parquet")
    ind = pd.read_parquet(RAW / "indicators.parquet")
    cty = pd.read_parquet(RAW / "countries.parquet")
    n_years = obs["year"].nunique()

    dup = int(obs.duplicated(["iso3", "indicator_code", "year"]).sum())
    unknown_ind = sorted(set(obs["indicator_code"]) - set(ind["indicator_code"]))
    unknown_cty = sorted(set(obs["iso3"]) - set(cty["iso3"]))

    # ---- per indicator ------------------------------------------------
    ia = coverage(obs, ["indicator_code"])
    ia["n_countries"] = obs[obs["value"].notna()].groupby("indicator_code")["iso3"].nunique().reindex(ia["indicator_code"]).values
    ia = ind.merge(ia, on="indicator_code", how="left")
    ia["n_countries"] = ia["n_countries"].fillna(0).astype(int)
    ia["n_observed"] = ia["n_observed"].fillna(0).astype(int)
    ia["possible_cells"] = len(cty) * n_years
    ia["missing_rate"] = 1 - ia["n_observed"] / ia["possible_cells"]
    ia["median_years_per_country"] = (
        obs[obs["value"].notna()].groupby(["indicator_code", "iso3"]).size()
        .groupby("indicator_code").median().reindex(ia["indicator_code"]).values
    )

    # ---- per country --------------------------------------------------
    ca = coverage(obs, ["iso3"])
    ca["n_indicators"] = obs[obs["value"].notna()].groupby("iso3")["indicator_code"].nunique().reindex(ca["iso3"]).values
    ca = cty[["iso3", "country", "region", "income_group"]].merge(ca, on="iso3", how="left")
    ca[["n_observed", "n_indicators"]] = ca[["n_observed", "n_indicators"]].fillna(0).astype(int)

    # ---- focus country ------------------------------------------------
    pc = coverage(obs[obs["iso3"] == FOCUS], ["indicator_code"])
    pc = ind.merge(pc, on="indicator_code", how="left")
    pc["n_observed"] = pc["n_observed"].fillna(0).astype(int)
    pc["has_data"] = pc["n_observed"] > 0

    # ---- prototype candidates ----------------------------------------
    # Rule: Portugal has >= 15 observed years, indicator observed for >= 150
    # economies, and the indicator reaches 2015 or later.
    cand = ia.merge(
        pc[["indicator_code", "n_observed", "last_year"]].rename(
            columns={"n_observed": "prt_n_observed", "last_year": "prt_last_year"}
        ),
        on="indicator_code",
    )
    cand = cand[(cand["prt_n_observed"] >= 15) & (cand["n_countries"] >= 150) & (cand["prt_last_year"] >= 2015)]
    cand = cand.sort_values(["prt_n_observed", "n_countries"], ascending=False)

    for name, df in [("indicator_audit", ia), ("country_audit", ca)]:
        df.to_parquet(OUT / f"{name}.parquet", index=False)
        df.to_csv(OUT / f"{name}.csv", index=False)
    pc.to_csv(OUT / "portugal_indicator_coverage.csv", index=False)
    cand.to_csv(OUT / "candidate_indicators.csv", index=False)

    summary = {
        "n_rows": len(obs),
        "n_non_null": int(obs["value"].notna().sum()),
        "overall_missing_rate": round(float(obs["value"].isna().mean()), 4),
        "duplicate_country_indicator_year_rows": dup,
        "unknown_indicator_codes": unknown_ind,
        "unknown_country_codes": unknown_cty,
        "portugal_indicators_with_data": int(pc["has_data"].sum()),
        "portugal_indicators_total": len(pc),
        "portugal_median_observed_years": float(pc.loc[pc["has_data"], "n_observed"].median()),
        "indicators_with_no_data_at_all": ia.loc[ia["n_observed"] == 0, "indicator_code"].tolist(),
        "n_prototype_candidates": len(cand),
    }
    (OUT / "audit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
