"""Pure, I/O-free statistics over a series.

A "series" is a pandas Series indexed by integer year; NaN means "no observation" and is
ignored. Window policy (one rule, used everywhere): statistics use the observations that exist
inside [start, end]; the ACTUAL years used are always reported next to the requested years.
Nothing is interpolated.
"""
from __future__ import annotations

import math

import pandas as pd

from esg_gpt.analytics.models import (CagrResult, ChangeResult, Point, RankedRow,
                                      RankingResult, SummaryStats)


def clean(series: pd.Series, start: int | None = None, end: int | None = None) -> pd.Series:
    """Non-null observations inside the window, sorted by year."""
    s = series.dropna().sort_index()
    if start is not None:
        s = s[s.index >= start]
    if end is not None:
        s = s[s.index <= end]
    return s


def _pt(s: pd.Series, i: int) -> Point:
    return Point(year=int(s.index[i]), value=float(s.iloc[i]))


def latest(series: pd.Series) -> Point | None:
    s = clean(series)
    return _pt(s, -1) if len(s) else None


def start_end(series: pd.Series, start: int | None = None, end: int | None = None):
    s = clean(series, start, end)
    return (_pt(s, 0), _pt(s, -1)) if len(s) else (None, None)


def change(series: pd.Series, start: int | None = None, end: int | None = None,
           is_percent: bool = False) -> ChangeResult:
    s = clean(series, start, end)
    res = ChangeResult(requested_start=start, requested_end=end, start=None, end=None,
                       years_apart=None, used_requested_years=False)
    if len(s) == 0:
        res.notes.append("No observations in the requested window.")
        return res
    a, b = _pt(s, 0), _pt(s, -1)
    res.start, res.end = a, b
    res.years_apart = b.year - a.year
    res.used_requested_years = (start in (None, a.year)) and (end in (None, b.year))
    if not res.used_requested_years:
        res.notes.append(f"Used actual years {a.year}-{b.year} (requested "
                         f"{start if start is not None else 'earliest'}-{end if end is not None else 'latest'}).")
    if len(s) < 2:
        res.notes.append("Only one observation in the window; change cannot be computed.")
        return res
    res.abs_change = b.value - a.value
    if is_percent:
        res.pp_change = res.abs_change
    if a.value > 0:
        res.pct_change = (b.value - a.value) / a.value * 100
    else:
        res.notes.append("Percent change not meaningful: starting value is zero or negative.")
    return res


def summary_stats(series: pd.Series, start: int | None = None, end: int | None = None) -> SummaryStats:
    s = clean(series, start, end)
    if len(s) == 0:
        return SummaryStats(n_obs=0)
    imin, imax = int(s.values.argmin()), int(s.values.argmax())  # first occurrence on ties
    return SummaryStats(n_obs=len(s), start_year=int(s.index[0]), end_year=int(s.index[-1]),
                        mean=float(s.mean()), median=float(s.median()),
                        minimum=_pt(s, imin), maximum=_pt(s, imax))


def cagr(start_value: float, end_value: float, years: int) -> CagrResult:
    """Compound annual growth rate in percent; only for positive level-type values."""
    notes: list[str] = []
    if years is None or years <= 0:
        notes.append("CAGR needs a positive number of years.")
    if start_value is None or end_value is None or start_value <= 0 or end_value <= 0:
        notes.append("CAGR undefined: values must be strictly positive.")
    if notes:
        return CagrResult(cagr_pct=None, years=years, notes=notes)
    return CagrResult(cagr_pct=(math.pow(end_value / start_value, 1 / years) - 1) * 100, years=years)


def rank(rows: list[tuple[str, str, float]], year: int, order: str = "desc",
         top_n: int | None = None) -> RankingResult:
    """Competition ranking (1,2,2,4). Ties share a rank and are ordered by ISO3 for determinism."""
    if order not in ("asc", "desc"):
        raise ValueError("order must be 'asc' or 'desc'")
    sign = 1 if order == "asc" else -1
    ordered = sorted(rows, key=lambda r: (sign * r[2], r[0]))
    ranked: list[RankedRow] = []
    for idx, (iso, name, val) in enumerate(ordered):
        r = ranked[-1].rank if ranked and ranked[-1].value == val else idx + 1
        ranked.append(RankedRow(rank=r, iso3=iso, country=name, value=float(val)))
    notes: list[str] = []
    out = ranked
    if top_n is not None and top_n < len(ranked):
        out = ranked[:top_n]
        if ranked[top_n].value == ranked[top_n - 1].value:
            tied = [r.country for r in ranked if r.value == ranked[top_n - 1].value]
            notes.append(f"Tie at the cut-off: {len(tied)} economies share the value "
                         f"{ranked[top_n - 1].value}; only {top_n} are listed.")
    return RankingResult(year=year, order=order, n_ranked=len(ranked), top_n=top_n, rows=out, notes=notes)
