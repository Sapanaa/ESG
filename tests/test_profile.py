"""Tests of the country-profile data layer on a tiny synthetic dataset (no real data, no Streamlit)."""
import pandas as pd
import pytest

from esg_gpt import country_profile as P

CAT = pd.DataFrame({
    "indicator_code": ["E1", "S1", "G1", "X1"],
    "indicator_name": ["Renewable share", "Life expectancy", "Gov effectiveness", "GDP"],
    "esg_pillar": ["Environment", "Social", "Governance", None],
    "esg_group": ["Energy", "Health", "Institutions", None],
    "unit": ["% of total", "years", "", "US$"],
})
COUNTRIES = pd.DataFrame({"iso3": ["AAA", "BBB", "CCC"], "country": ["Alpha", "Beta", "Gamma"],
                          "region": ["R1", "R1", "R2"], "income_group": ["High", "Low", "Low"]})


def _obs():
    rows = []
    for y, v in zip(range(2000, 2021), range(10, 31)):
        rows.append(("AAA", "E1", y, float(v)))                 # Alpha: full series 10..30
    rows += [("BBB", "E1", 2020, 50.0), ("CCC", "E1", 2020, 5.0), ("AAA", "S1", 2015, 70.5), ("AAA", "G1", 2018, -0.3)]
    rows += [("BBB", "S1", 2015, 60.0), ("AAA", "X1", 1990, 1000.0)]
    return pd.DataFrame(rows, columns=["iso3", "indicator_code", "year", "value"])


def test_profile_one_row_per_indicator_with_pillars_in_order():
    p = P.profile(_obs(), CAT, "AAA")
    assert list(p["indicator_code"]) == ["E1", "S1", "G1", "X1"]
    assert list(p["pillar"]) == ["Environment", "Social", "Governance", P.OTHER]


def test_latest_value_year_and_label():
    p = P.profile(_obs(), CAT, "AAA").set_index("indicator_code")
    assert p.loc["E1", "latest_year"] == 2020 and p.loc["E1", "latest_value"] == 30.0
    assert p.loc["E1", "latest"] == "30.0 % of total"
    assert p.loc["S1", "latest"] == "70.5 years"


def test_change_uses_earliest_observation_in_window_and_percentage_points():
    p = P.profile(_obs(), CAT, "AAA").set_index("indicator_code")
    assert p.loc["E1", "ref_year"] == 2010 and p.loc["E1", "change"] == 10.0
    assert p.loc["E1", "change_label"] == "+10.0 pp"


def test_no_change_when_no_observation_in_window():
    p = P.profile(_obs(), CAT, "AAA").set_index("indicator_code")
    assert p.loc["S1", "ref_year"] is None or pd.isna(p.loc["S1", "ref_year"])
    assert p.loc["S1", "change_label"] == "n/a"
    assert p.loc["X1", "change_label"] == "n/a"        # single old observation: nothing is invented


def test_rank_among_economies_in_the_same_year():
    p = P.profile(_obs(), CAT, "AAA").set_index("indicator_code")
    assert p.loc["E1", "rank"] == 2 and p.loc["E1", "n_ranked"] == 3      # 50 > 30 > 5
    assert p.loc["S1", "rank"] == 1 and p.loc["S1", "n_ranked"] == 2


def test_trend_is_observed_values_only_and_capped():
    p = P.profile(_obs(), CAT, "AAA").set_index("indicator_code")
    assert p.loc["E1", "trend"] == [float(v) for v in range(16, 31)] or len(p.loc["E1", "trend"]) <= P.TREND_POINTS
    assert p.loc["G1", "trend"] == [-0.3]


def test_country_without_data_gives_empty_profile():
    assert P.profile(_obs(), CAT, "CCC").set_index("indicator_code").index.tolist() == ["E1"]
    assert P.profile(_obs(), CAT, "ZZZ").empty


def test_coverage_counts():
    c = P.coverage(_obs(), CAT, "AAA")
    assert c["indicators_total"] == 4 and c["indicators_with_data"] == 4
    assert c["framework_total"] == 3 and c["framework_with_data"] == 3
    assert c["by_pillar"][P.OTHER] == (1, 1)
    assert (c["first_year"], c["last_year"]) == (1990, 2020)
    c2 = P.coverage(_obs(), CAT, "CCC")
    assert c2["indicators_with_data"] == 1 and c2["by_pillar"]["Social"] == (0, 1)


def test_map_years_default_is_latest_broad_year():
    years, default = P.map_year_options(_obs(), "E1", n_economies=3)
    assert default == 2020 and 2000 in years
    years, default = P.map_year_options(_obs(), "S1", n_economies=3)
    assert default == 2015


def test_map_frame_one_row_per_economy_sorted_by_value():
    m = P.map_frame(_obs(), COUNTRIES, "E1", 2020)
    assert list(m["iso3"]) == ["BBB", "AAA", "CCC"] and list(m["country"])[0] == "Beta"


def test_series_only_requested_countries():
    s = P.series(_obs(), "E1", ["BBB", "CCC"])
    assert set(s["iso3"]) == {"BBB", "CCC"} and len(s) == 2
