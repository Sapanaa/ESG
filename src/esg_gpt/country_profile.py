"""Country profiles and map data: plain pandas, no Streamlit, so they can be tested without a browser.

Everything here is a lookup or a subtraction on observed values. Nothing is interpolated or estimated, and a missing
value stays missing. The profile page and the world map page only display what these functions return.

Reference rule for "change": the reference observation is the earliest observation inside the window
[latest_year - window, latest_year); if there is none, no change is reported (never a guess).
"""
from __future__ import annotations

import pandas as pd

from esg_gpt import config
from esg_gpt.evidence.formatting import fmt

PILLARS = ["Environment", "Social", "Governance"]
OTHER = "Other indicators"
TREND_POINTS = 25


def load_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(observations, countries, catalog). Observations keep only non-missing values."""
    obs = pd.read_parquet(config.OBSERVATIONS, columns=["iso3", "indicator_code", "year", "value"])
    obs = obs[obs["value"].notna()].copy()
    obs["year"] = obs["year"].astype(int)
    countries = pd.read_parquet(config.COUNTRIES)
    catalog = pd.read_parquet(config.INDICATOR_CATALOG)
    return obs, countries.sort_values("country").reset_index(drop=True), catalog


def _pillar(catalog: pd.DataFrame) -> pd.Series:
    return catalog["esg_pillar"].where(catalog["esg_pillar"].isin(PILLARS), OTHER)


def _label(value: float | None, unit: str | None) -> str:
    s = fmt(None if pd.isna(value) else float(value))
    if s is None:
        return "n/a"
    return f"{s} {unit}".strip() if unit and unit != "nan" else s


def profile(obs: pd.DataFrame, catalog: pd.DataFrame, iso3: str, window: int = 10) -> pd.DataFrame:
    """One row per indicator that has at least one observation for the country."""
    cat = catalog.assign(pillar=_pillar(catalog)).set_index("indicator_code")
    mine = obs[obs["iso3"] == iso3].sort_values(["indicator_code", "year"])
    cols = ["indicator_code", "indicator", "pillar", "group", "unit", "latest_year", "latest_value", "latest",
            "ref_year", "change", "change_label", "n_obs", "first_year", "rank", "n_ranked", "trend"]
    if mine.empty:
        return pd.DataFrame(columns=cols)

    latest = mine.groupby("indicator_code").tail(1).set_index("indicator_code")
    # rank among all economies in the country's own latest year of that indicator (1 = highest value)
    pairs = latest.reset_index()[["indicator_code", "year"]]
    peers = obs.merge(pairs, on=["indicator_code", "year"])
    peers["rank"] = peers.groupby("indicator_code")["value"].rank(ascending=False, method="min")
    n_ranked = peers.groupby("indicator_code").size()
    my_rank = peers[peers["iso3"] == iso3].set_index("indicator_code")["rank"]

    rows = []
    for code, g in mine.groupby("indicator_code"):
        c = cat.loc[code] if code in cat.index else None
        unit = None if c is None or pd.isna(c.get("unit")) or c.get("unit") == "" else str(c["unit"])
        ly, lv = int(g["year"].iloc[-1]), float(g["value"].iloc[-1])
        win = g[(g["year"] >= ly - window) & (g["year"] < ly)]
        if win.empty:
            ref_year, change, change_label = None, None, "n/a"
        else:
            ref_year, ref_val = int(win["year"].iloc[0]), float(win["value"].iloc[0])
            change = lv - ref_val
            sign = "+" if change > 0 else ""
            shown = fmt(change)
            suffix = " pp" if unit and "%" in unit else ""
            change_label = f"{sign}{shown}{suffix}"
        rows.append({
            "indicator_code": code,
            "indicator": str(c["indicator_name"]) if c is not None else code,
            "pillar": str(c["pillar"]) if c is not None else OTHER,
            "group": "" if c is None or pd.isna(c.get("esg_group")) else str(c["esg_group"]),
            "unit": unit or "",
            "latest_year": ly, "latest_value": lv, "latest": _label(lv, unit),
            "ref_year": ref_year, "change": change, "change_label": change_label,
            "n_obs": len(g), "first_year": int(g["year"].iloc[0]),
            "rank": int(my_rank.get(code)) if code in my_rank.index else None,
            "n_ranked": int(n_ranked.get(code, 0)),
            "trend": [float(v) for v in g["value"].tolist()[-TREND_POINTS:]],
        })
    out = pd.DataFrame(rows, columns=cols)
    order = {p: i for i, p in enumerate(PILLARS + [OTHER])}
    return out.sort_values(["pillar", "group", "indicator"], key=lambda s: s.map(order) if s.name == "pillar" else s
                           ).reset_index(drop=True)


def coverage(obs: pd.DataFrame, catalog: pd.DataFrame, iso3: str) -> dict:
    """How much of the dataset exists for one country."""
    pil = _pillar(catalog)
    total = pil.value_counts().to_dict()
    mine = obs[obs["iso3"] == iso3]
    codes = set(mine["indicator_code"].unique())
    have = pil[catalog["indicator_code"].isin(codes)].value_counts().to_dict()
    return {
        "indicators_total": int(len(catalog)),
        "indicators_with_data": int(len(codes)),
        "framework_total": int(sum(total.get(p, 0) for p in PILLARS)),
        "framework_with_data": int(sum(have.get(p, 0) for p in PILLARS)),
        "by_pillar": {p: (int(have.get(p, 0)), int(total.get(p, 0))) for p in PILLARS + [OTHER]},
        "first_year": int(mine["year"].min()) if len(mine) else None,
        "last_year": int(mine["year"].max()) if len(mine) else None,
        "n_observations": int(len(mine)),
    }


def series(obs: pd.DataFrame, code: str, isos: list[str]) -> pd.DataFrame:
    """Observed values only, sorted: columns iso3, year, value."""
    d = obs[(obs["indicator_code"] == code) & (obs["iso3"].isin(isos))]
    return d[["iso3", "year", "value"]].sort_values(["iso3", "year"]).reset_index(drop=True)


def map_year_options(obs: pd.DataFrame, code: str, n_economies: int, broad_share: float = config.BROAD_COVERAGE_SHARE):
    """(years with any data, default year). Default = latest year with at least `broad_share` of economies, else latest."""
    counts = obs[obs["indicator_code"] == code].groupby("year").size()
    if counts.empty:
        return [], None
    broad = counts[counts >= broad_share * n_economies]
    default = int(broad.index.max()) if len(broad) else int(counts.index.max())
    return [int(y) for y in counts.index], default


def map_frame(obs: pd.DataFrame, countries: pd.DataFrame, code: str, year: int) -> pd.DataFrame:
    """One row per economy with a value in that year: iso3, country, region, income_group, value."""
    d = obs[(obs["indicator_code"] == code) & (obs["year"] == year)][["iso3", "value"]]
    cols = [c for c in ("iso3", "country", "region", "income_group") if c in countries.columns]
    return d.merge(countries[cols], on="iso3", how="left").sort_values("value", ascending=False).reset_index(drop=True)
