import math

import pandas as pd
import pytest

from esg_gpt.analytics import stats


def S(d):
    return pd.Series(d, dtype=float)


def test_latest_and_start_end_ignore_nulls():
    s = S({2000: 1, 2001: float("nan"), 2002: 3, 2003: float("nan")})
    assert stats.latest(s).year == 2002
    a, b = stats.start_end(s)
    assert (a.year, b.year) == (2000, 2002)
    assert stats.latest(S({})) is None


def test_change_percent_unit_gives_pp_and_pct():
    c = stats.change(S({2010: 27.8, 2020: 31.3}), 2010, 2020, is_percent=True)
    assert c.abs_change == pytest.approx(3.5) and c.pp_change == pytest.approx(3.5)
    assert c.pct_change == pytest.approx(3.5 / 27.8 * 100)
    assert c.used_requested_years and c.notes == []


def test_change_non_percent_unit_has_no_pp():
    c = stats.change(S({2000: 100, 2020: 60}), 2000, 2020, is_percent=False)
    assert c.pp_change is None and c.pct_change == pytest.approx(-40) and c.abs_change == -40


def test_change_uses_actual_years_and_reports_them():
    c = stats.change(S({2011: 10, 2019: 20}), 2010, 2020)
    assert (c.start.year, c.end.year) == (2011, 2019) and not c.used_requested_years
    assert "actual years 2011-2019" in c.notes[0]


def test_change_open_window():
    c = stats.change(S({1990: 5, 2021: 8}))
    assert c.used_requested_years and c.years_apart == 31


def test_change_single_observation_and_empty():
    one = stats.change(S({2000: 5}), 1990, 2010)
    assert one.abs_change is None and any("one observation" in n for n in one.notes)
    none = stats.change(S({2000: 5}), 2010, 2020)
    assert none.start is None and none.notes


@pytest.mark.parametrize("a", [0, -0.5])
def test_pct_change_not_meaningful_for_nonpositive_base(a):
    c = stats.change(S({2000: a, 2010: 1.0}), 2000, 2010)
    assert c.pct_change is None and c.abs_change == pytest.approx(1.0 - a)
    assert any("not meaningful" in n for n in c.notes)


def test_summary_stats():
    s = stats.summary_stats(S({2000: 1, 2001: 5, 2002: 3, 2003: 5}), 2000, 2003)
    assert s.n_obs == 4 and s.mean == 3.5 and s.median == 4
    assert s.minimum.year == 2000 and s.maximum.year == 2001  # first occurrence on ties
    assert stats.summary_stats(S({2000: 1}), 2010, 2020).n_obs == 0


def test_summary_window_is_inclusive():
    s = stats.summary_stats(S({1999: 100, 2000: 1, 2002: 3, 2003: 100}), 2000, 2002)
    assert s.mean == 2 and s.n_obs == 2


def test_cagr():
    assert stats.cagr(100, 121, 2).cagr_pct == pytest.approx(10.0)
    assert stats.cagr(0, 5, 3).cagr_pct is None
    assert stats.cagr(5, -1, 3).cagr_pct is None
    assert stats.cagr(5, 6, 0).cagr_pct is None
    assert math.isfinite(stats.cagr(1, 2, 10).cagr_pct)


def test_rank_competition_ties_and_order():
    rows = [("AAA", "a", 3.0), ("BBB", "b", 5.0), ("CCC", "c", 5.0), ("DDD", "d", 1.0)]
    r = stats.rank(rows, 2020, "desc")
    assert [(x.iso3, x.rank) for x in r.rows] == [("BBB", 1), ("CCC", 1), ("AAA", 3), ("DDD", 4)]
    asc = stats.rank(rows, 2020, "asc", top_n=2)
    assert [x.iso3 for x in asc.rows] == ["DDD", "AAA"] and asc.n_ranked == 4 and asc.notes == []


def test_rank_tie_at_cutoff_is_reported():
    rows = [("AAA", "a", 5.0), ("BBB", "b", 5.0), ("CCC", "c", 1.0)]
    r = stats.rank(rows, 2020, "desc", top_n=1)
    assert len(r.rows) == 1 and r.notes and "Tie at the cut-off" in r.notes[0]


def test_rank_bad_order():
    with pytest.raises(ValueError):
        stats.rank([], 2020, "up")
