"""Multi-country comparison built on the series statistics."""
from __future__ import annotations

import pandas as pd

from esg_gpt.analytics import stats
from esg_gpt.analytics.models import Comparison, ComparisonEntry
from esg_gpt.data.models import SeriesResult


def compare(result: SeriesResult, start: int | None = None, end: int | None = None) -> Comparison:
    """Per-country change/stats plus a like-for-like comparison at the latest COMMON year.

    The window defaults to the resolved range of the SeriesResult. The common year is the latest
    year in the window in which every country with data has a value; it is reported explicitly
    so a difference is never computed across different years.
    """
    df = result.frame() if result.observations else pd.DataFrame(columns=["iso3", "year", "value"])
    lo = start if start is not None else result.resolved_start
    hi = end if end is not None else result.resolved_end
    is_pct = result.indicator.is_percent

    entries: list[ComparisonEntry] = []
    series_by_iso: dict[str, pd.Series] = {}
    for cov in result.coverage:
        e = ComparisonEntry(iso3=cov.iso3, country=cov.country or cov.iso3, status=cov.status)
        d = df[df.iso3 == cov.iso3]
        if len(d):
            s = pd.Series(d.value.values, index=d.year.values, dtype=float)
            series_by_iso[cov.iso3] = stats.clean(s, lo, hi)
            e.change = stats.change(s, lo, hi, is_pct)
            e.latest = stats.latest(stats.clean(s, lo, hi))
            e.stats = stats.summary_stats(s, lo, hi)
        entries.append(e)

    comp = Comparison(entries=entries, difference_is_percentage_points=is_pct)
    with_data = {k: v for k, v in series_by_iso.items() if len(v)}
    if len(with_data) < len(result.coverage):
        comp.notes.append("Not every requested country has data in the window; "
                          "comparison covers only countries with data.")
    if len(with_data) >= 2:
        common = set.intersection(*[set(map(int, v.index)) for v in with_data.values()])
        if common:
            y = max(common)
            comp.common_year = y
            comp.values_at_common_year = {k: float(v.loc[y]) for k, v in with_data.items()}
            comp.leader_iso3 = max(sorted(comp.values_at_common_year), key=lambda k: comp.values_at_common_year[k])
            if len(with_data) == 2:
                a, b = list(with_data)
                comp.difference_first_minus_second = comp.values_at_common_year[a] - comp.values_at_common_year[b]
        else:
            comp.notes.append("No year in the window has data for all countries; no like-for-like comparison.")
    return comp
