import pytest

from esg_gpt.analytics import stats
from esg_gpt.data.repository import ObservationRepository
from esg_gpt.visualization.charts import (choose_chart_type, figure_points, ranking_chart_spec,
                                          render, series_chart_spec)

RNEW = "EG.FEC.RNEW.ZS"


@pytest.fixture(scope="module")
def repo():
    return ObservationRepository()


@pytest.mark.parametrize("intent,n,single,want", [
    ("value_lookup", 1, True, "none"), ("latest_value", 1, False, "none"), ("definition", 0, False, "none"),
    ("unanswerable", 0, False, "none"), ("ranking", 0, True, "hbar"), ("change", 1, False, "bar"),
    ("country_comparison", 2, True, "bar"), ("country_comparison", 2, False, "multi_line"),
    ("country_comparison", 1, False, "line"), ("trend", 1, False, "line"), ("trend", 3, False, "multi_line"),
    ("average", 1, False, "line"), ("summary", 1, False, "line"),
])
def test_chart_policy(intent, n, single, want):
    assert choose_chart_type(intent, n, single) == want


def test_unknown_intent_fails():
    with pytest.raises(ValueError):
        choose_chart_type("vibes")


def test_line_chart_matches_retrieved_data_and_keeps_gaps(repo):
    s = repo.get_series(RNEW, ["PRT", "ESP"], 2010, 2023)
    spec = series_chart_spec(s, "country_comparison")
    fig = render(spec)
    assert spec.chart_type == "multi_line" and spec.period == "2010-2023"
    got = {(n, x): y for n, x, y in figure_points(fig)}
    for o in s.observations:                                  # every plotted value equals the retrieved value
        want = o.value
        g = got[(o.country, o.year)]
        assert (g is None and want is None) or g == pytest.approx(want)
    assert got[("Portugal", 2023)] is None                    # gap, not filled
    for t in fig.data:                                        # explicitly sorted by year
        assert list(t.x) == sorted(t.x)
    assert any("not filled" in n for n in spec.notes)


def test_titles_state_indicator_countries_period(repo):
    spec = series_chart_spec(repo.get_series(RNEW, ["PRT"], 2000, 2020), "trend")
    assert "Renewable energy consumption" in spec.title and "Portugal" in spec.title and "2000-2020" in spec.title
    assert spec.y_label and spec.x_label == "Year"


def test_single_year_comparison_is_bar(repo):
    spec = series_chart_spec(repo.get_series(RNEW, ["PRT", "ESP", "FRA", "DEU"], 2020, 2020), "country_comparison")
    assert spec.chart_type == "bar" and len(spec.points) == 4


def test_change_bar_uses_first_and_last_observation(repo):
    spec = series_chart_spec(repo.get_series(RNEW, ["PRT"], 2010, 2023), "change")
    assert [(p.x, p.value) for p in spec.points] == [("2010", pytest.approx(27.8)), ("2021", pytest.approx(32.3))]


def test_no_chart_when_no_data(repo):
    spec = series_chart_spec(repo.get_series("AG.LND.PFLS.HA", ["PRT"], 2015, 2015), "trend")
    assert spec.chart_type == "none" and render(spec) is None


def test_lookup_has_no_chart(repo):
    assert render(series_chart_spec(repo.get_series(RNEW, ["PRT"], 2020, 2020), "value_lookup")) is None


def test_ranking_chart_matches_ranking_and_reports_ties(repo):
    cs = repo.get_cross_section("SH.DYN.MORT", 2020)
    r = stats.rank([(x.iso3, x.country, x.value) for x in cs.rows], 2020, "asc", 5)
    spec = ranking_chart_spec(r, cs.indicator)
    pts = figure_points(render(spec))
    assert spec.chart_type == "hbar" and len(pts) == 5
    assert {p[1] for p in pts} == {x.country for x in r.rows}
    assert any("Tie at the cut-off" in n for n in spec.notes)


# ---- explicit chart-type requests ---------------------------------------------------------------------------------
def test_requested_bar_over_a_period_gives_grouped_bars_by_year():
    from esg_gpt.data.repository import ObservationRepository
    from esg_gpt.visualization.charts import figure_points, render, series_chart_spec
    res = ObservationRepository().get_series("EG.FEC.RNEW.ZS", ["PRT", "ESP"], 2018, 2021)
    spec = series_chart_spec(res, "country_comparison", 2018, 2021, requested="bar")
    assert spec.chart_type == "bar" and spec.x_label == "Year" and len(spec.points) == 8
    fig = render(spec)
    assert fig.data[0].type == "bar" and len(figure_points(fig)) == 8


def test_default_unchanged_without_request():
    from esg_gpt.visualization.charts import choose_chart_type
    assert choose_chart_type("country_comparison", 2, False) == "multi_line"
    assert choose_chart_type("country_comparison", 2, True) == "bar"


def test_request_rules():
    from esg_gpt.visualization.charts import resolve_chart_type
    assert resolve_chart_type("trend", 2, False, "bar") == ("bar", None)
    assert resolve_chart_type("change", 1, False, "line")[0] == "line"
    t, note = resolve_chart_type("country_comparison", 2, True, "line")           # one year cannot be a line
    assert t == "bar" and "at least two years" in note
    t, note = resolve_chart_type("value_lookup", 1, True, "bar")                  # one number is not a chart
    assert t == "none" and "single value" in note
    assert resolve_chart_type("ranking", 1, False, "bar") == ("hbar", None)
    assert resolve_chart_type("ranking", 1, False, "line")[0] == "hbar"
