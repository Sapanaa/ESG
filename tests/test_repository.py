import pytest

from esg_gpt.analytics.compare import compare
from esg_gpt.data.repository import ObservationRepository, UnknownIndicatorError

RNEW, GE, LIFE = "EG.FEC.RNEW.ZS", "GOV_WGI_GE_EST", "SP.DYN.LE00.IN"


@pytest.fixture(scope="module")
def repo():
    return ObservationRepository()


def test_exact_value(repo):
    s = repo.get_series(RNEW, ["PRT"], 2020, 2020)
    assert s.observations[0].value == pytest.approx(31.3)
    assert s.coverage[0].status == "ok" and s.warnings == []


def test_partial_period_reports_missing_years_not_trimmed(repo):
    s = repo.get_series(RNEW, ["PRT", "ESP"], 2010, 2023)
    assert s.resolved_start == 2010 and s.resolved_end == 2023
    assert len(s.observations) == 2 * 14                       # all requested years kept
    nulls = [o for o in s.observations if o.value is None]
    assert {o.year for o in nulls} == {2022, 2023} and len(nulls) == 4
    assert all(c.status == "partial" and c.missing_years == [2022, 2023] for c in s.coverage)
    assert "2022-2023" in s.warnings[0]


def test_no_data_for_period_reports_earliest_year(repo):
    s = repo.get_series(GE, ["PRT"], 1970, 1970)
    c = s.coverage[0]
    assert c.status == "no_data_for_period" and c.first_year == 1996
    assert "1996" in s.warnings[0]


def test_no_data_for_indicator(repo):
    s = repo.get_series("AG.LND.PFLS.HA", ["PRT"], 2015, 2015)
    assert s.coverage[0].status == "no_data_for_indicator" and s.observations == []


def test_unknown_country_and_indicator(repo):
    s = repo.get_series(GE, ["PRT", "XXX"], 2000, 2000)
    assert [c.status for c in s.coverage] == ["ok", "unknown_country"]
    with pytest.raises(UnknownIndicatorError):
        repo.get_series("NOPE", ["PRT"])
    with pytest.raises(ValueError):
        repo.get_series(GE, ["PRT"], 2020, 2010)
    with pytest.raises(ValueError):
        repo.get_series(GE, [])


def test_open_range_resolution_is_reported(repo):
    s = repo.get_series(LIFE, ["PRT"])
    assert (s.resolved_start, s.resolved_end) == (1960, 2024)
    assert s.requested_start is None and s.requested_end is None
    g = repo.get_series("SH.DYN.MORT", ["DEU", "PRT"])        # DEU starts 1968, PRT 1960
    assert g.resolved_start == 1960
    deu = next(c for c in g.coverage if c.iso3 == "DEU")
    assert deu.status == "partial" and deu.missing_years == list(range(1960, 1968))


def test_frame_sorted_by_year(repo):
    df = repo.get_series(LIFE, ["ESP", "PRT"], 2000, 2005).frame()
    assert list(df.columns) == ["iso3", "country", "indicator_code", "year", "value"]
    for _, g in df.groupby("iso3"):
        assert g.year.is_monotonic_increasing


def test_duplicate_countries_deduplicated_and_case_insensitive(repo):
    s = repo.get_series(LIFE, ["prt", "PRT"], 2000, 2000)
    assert len(s.observations) == 1


def test_indicator_info(repo):
    i = repo.indicator_info(RNEW)
    assert i.pillar == "Environment" and i.is_percent and i.unit
    assert repo.indicator_info("EN.GHG.CO2.MT.CE.AR5").is_percent is False
    assert repo.indicator_info("EG.ELC.ACCS.RU.ZS").pillar is None   # unclassified stays unclassified


def test_cross_section_default_year_has_broad_coverage(repo):
    c = repo.get_cross_section(RNEW)
    assert c.year == 2021 and not c.year_was_requested and c.n_countries_with_data >= 107
    c2 = repo.get_cross_section(LIFE, 2022)
    assert c2.year_was_requested and c2.year == 2022 and len(c2.rows) == c2.n_countries_with_data


def test_compare_uses_common_year_and_pp(repo):
    c = compare(repo.get_series(RNEW, ["PRT", "ESP"], 2010, 2023))
    assert c.common_year == 2021 and c.leader_iso3 == "PRT"
    assert c.difference_first_minus_second == pytest.approx(13.3) and c.difference_is_percentage_points
    prt = c.entries[0].change
    assert prt.start.value == pytest.approx(27.8) and prt.end.year == 2021 and not prt.used_requested_years


def test_compare_with_missing_country_notes_it(repo):
    c = compare(repo.get_series("AG.LND.PFLS.HA", ["PRT", "ESP"], 2015, 2015))
    assert any("Not every requested country" in n for n in c.notes)
