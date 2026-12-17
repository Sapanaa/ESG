"""03 - Build the indicator catalogue and select the prototype indicator set.

* Left-joins the audit table to the official ESG Framework. Indicators the
  Framework does not classify keep NULL pillar/group (never invented).
* Extracts the unit from the trailing parenthesis of the indicator name.
* Selects ~30 prototype indicators (10 per pillar) from the *classified*
  Framework indicators only: best coverage first, spread across groups, with
  mandatory inclusions for the thesis's running examples.

Outputs (data/processed/)
-------------------------
indicator_catalog.{parquet,csv}  - all 195 indicators
prototype_indicators.csv         - the prototype subset

Run:  uv run python src/scripts/03-build-indicator-catalog.py
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed"

PER_PILLAR = 10
# Running examples from the thesis brief; must be in the prototype set.
MANDATORY = {
    "GOV_WGI_GE_EST",      # Government Effectiveness
    "EG.FEC.RNEW.ZS",      # Renewable energy consumption
    "SP.DYN.LE00.IN",      # Life expectancy at birth
    "EN.GHG.CO2.MT.CE.AR5",  # CO2 emissions (Mt) - Portugal vs Spain example
}
MIN_PRT_YEARS, MIN_COUNTRIES = 15, 150

_UNIT_RE = re.compile(r"\(([^()]*)\)\s*$")


def extract_unit(name: str) -> str | None:
    """Unit = last parenthesised chunk, ignoring '(modeled ILO estimate)' style notes."""
    s = re.sub(r"\s*\((?:modeled|modelled|estimated)[^()]*\)\s*$", "", name, flags=re.I)
    m = _UNIT_RE.search(s)
    return m.group(1).strip() if m else None


def main() -> None:
    audit = pd.read_parquet(OUT / "indicator_audit.parquet")
    fw = pd.read_parquet(RAW / "framework.parquet")[["indicator_code", "esg_pillar", "esg_group"]]
    prt = pd.read_csv(OUT / "portugal_indicator_coverage.csv")[["indicator_code", "n_observed", "last_year"]]
    prt = prt.rename(columns={"n_observed": "prt_n_observed", "last_year": "prt_last_year"})

    cat = audit.merge(fw, on="indicator_code", how="left").merge(prt, on="indicator_code", how="left")
    cat["unit"] = cat["indicator_name"].map(extract_unit)
    cat["in_framework"] = cat["esg_pillar"].notna()
    cat["definition"] = pd.NA  # not in the workbook; to be sourced from WB metadata later
    cat = cat.sort_values(["in_framework", "esg_pillar", "esg_group", "indicator_code"], ascending=[False, True, True, True])

    # ---- prototype selection -----------------------------------------
    elig = cat[
        cat["in_framework"]
        & (cat["prt_n_observed"].fillna(0) >= MIN_PRT_YEARS)
        & (cat["n_countries"] >= MIN_COUNTRIES)
    ].copy()
    missing_mand = MANDATORY - set(elig["indicator_code"])
    assert not missing_mand, f"Mandatory indicators fail coverage filter: {missing_mand}"

    chosen: list[str] = []
    for pillar, g in elig.groupby("esg_pillar"):
        g = g.sort_values(["prt_n_observed", "n_countries"], ascending=False)
        picks = g[g["indicator_code"].isin(MANDATORY)]["indicator_code"].tolist()
        # round-robin across groups so the set spans themes, best coverage first
        by_group = {k: list(v["indicator_code"]) for k, v in g.groupby("esg_group", sort=False)}
        order = sorted(by_group, key=lambda k: -g[g["esg_group"] == k]["prt_n_observed"].max())
        while len(picks) < PER_PILLAR and any(by_group.values()):
            for k in order:
                while by_group[k] and by_group[k][0] in picks:
                    by_group[k].pop(0)
                if by_group[k] and len(picks) < PER_PILLAR:
                    picks.append(by_group[k].pop(0))
        chosen += picks

    cat["prototype"] = cat["indicator_code"].isin(chosen)
    proto = cat[cat["prototype"]].sort_values(["esg_pillar", "esg_group", "indicator_code"])

    cat.to_parquet(OUT / "indicator_catalog.parquet", index=False)
    cat.to_csv(OUT / "indicator_catalog.csv", index=False)
    cols = ["indicator_code", "indicator_name", "esg_pillar", "esg_group", "unit", "n_countries", "prt_n_observed", "prt_last_year"]
    proto[cols].to_csv(OUT / "prototype_indicators.csv", index=False)

    print(f"catalogue: {len(cat)} indicators, {int(cat['in_framework'].sum())} classified, "
          f"{int((~cat['in_framework']).sum())} unclassified")
    print(f"units extracted: {int(cat['unit'].notna().sum())}/{len(cat)}")
    print(f"prototype: {len(proto)} -> {proto['esg_pillar'].value_counts().to_dict()}")
    with pd.option_context("display.width", 200, "display.max_colwidth", 70):
        print(proto[["indicator_code", "indicator_name", "esg_group"]].to_string(index=False))


if __name__ == "__main__":
    main()
