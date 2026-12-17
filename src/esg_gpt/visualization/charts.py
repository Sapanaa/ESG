"""Chart layer: a ChartSpec (pure data, JSON-serialisable) and a Plotly renderer.

Rules (from the project brief)
------------------------------
* Charts are built from the SAME retrieved data as the written answer; no LLM ever supplies values.
* Chart type is chosen by a deterministic function of (intent, #countries, single year).
* Missing observations are never filled: line charts show a gap, bar charts omit the bar.
* Time series are explicitly sorted by year before plotting.
* Every chart states indicator name, unit, countries and period.
"""
from __future__ import annotations

from typing import Literal

import pandas as pd
import plotly.graph_objects as go
from pydantic import BaseModel, Field

from esg_gpt.analytics.models import RankingResult
from esg_gpt.data.models import IndicatorInfo, SeriesResult

ChartType = Literal["none", "line", "multi_line", "bar", "hbar"]


class ChartPoint(BaseModel):
    iso3: str
    country: str
    x: int | str          # year (lines) or label (bars)
    value: float | None   # None = no observation; rendered as a gap


class ChartSpec(BaseModel):
    chart_type: ChartType
    title: str = ""
    x_label: str = ""
    y_label: str = ""
    indicator_code: str | None = None
    indicator_name: str | None = None
    unit: str | None = None
    countries: list[str] = Field(default_factory=list)
    period: str = ""
    points: list[ChartPoint] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
def resolve_chart_type(intent: str, n_countries: int = 1, single_year: bool = False,
                       requested: str | None = None) -> tuple[ChartType, str | None]:
    """Chart type plus an optional note explaining why a request was not (fully) honoured.

    Default policy (no request):
      value_lookup / latest_value / definition / unanswerable -> none
      ranking                                                -> hbar
      change                                                 -> bar   (start vs end)
      country_comparison, single year                        -> bar
      country_comparison, period, >=2 countries              -> multi_line
      trend / average / summary                              -> line (multi_line if >=2 countries)
    An explicit request ("bar" | "line") overrides the default only where the chart is meaningful:
      bar  : any series intent over a period -> grouped bars by year; single year -> bars by country; ranking stays hbar
      line : needs at least two years; a single-year comparison falls back to bars; a ranking stays hbar
      single values and definitions never get a chart (one number is not a chart).
    """
    if intent not in ("value_lookup", "latest_value", "definition", "unanswerable", "ranking", "change",
                      "country_comparison", "trend", "average", "summary"):
        raise ValueError(f"Unknown intent for charting: {intent!r}")
    if intent in ("value_lookup", "latest_value", "definition", "unanswerable"):
        return "none", (f"A {requested} chart was requested, but a single value is not charted." if requested else None)
    if intent == "ranking":
        note = "A ranking is shown as a horizontal bar chart; a line chart would not be meaningful." if requested == "line" else None
        return "hbar", note
    default: ChartType
    if intent == "change":
        default = "bar"
    elif intent == "country_comparison":
        default = "bar" if single_year else ("multi_line" if n_countries >= 2 else "line")
    else:
        default = "multi_line" if n_countries >= 2 else "line"
    if requested == "bar":
        return "bar", None
    if requested == "line":
        if single_year:
            return "bar", "A line chart needs at least two years; a single year is shown as bars."
        return ("multi_line" if n_countries >= 2 else "line"), None
    return default, None


def choose_chart_type(intent: str, n_countries: int = 1, single_year: bool = False,
                      requested: str | None = None) -> ChartType:
    return resolve_chart_type(intent, n_countries, single_year, requested)[0]


# ---------------------------------------------------------------------------
def _labels(info: IndicatorInfo) -> tuple[str, str]:
    unit = info.unit or ""
    return info.name, (f"{unit}" if unit else "value")


def _period_text(lo: int, hi: int) -> str:
    return str(lo) if lo == hi else f"{lo}-{hi}"


def series_chart_spec(result: SeriesResult, intent: str,
                      start: int | None = None, end: int | None = None, requested: str | None = None) -> ChartSpec:
    """Chart from a SeriesResult. `start`/`end` optionally narrow the plotted window."""
    df = result.frame() if result.observations else pd.DataFrame(columns=["iso3", "country", "year", "value"])
    lo = start if start is not None else result.resolved_start
    hi = end if end is not None else result.resolved_end
    df = df[(df.year >= lo) & (df.year <= hi)]
    plotted = [c for c in result.coverage if c.status in ("ok", "partial")]
    ctype, req_note = resolve_chart_type(intent, len(plotted), single_year=(lo == hi), requested=requested)
    name, ylab = _labels(result.indicator)

    spec = ChartSpec(chart_type=ctype, indicator_code=result.indicator.code, indicator_name=name,
                     unit=result.indicator.unit, countries=[c.iso3 for c in plotted],
                     period=_period_text(lo, hi), y_label=ylab)
    if req_note:
        spec.notes.append(req_note)
    if ctype == "none":
        return spec
    if not len(df) or df.value.notna().sum() == 0:
        spec.chart_type = "none"
        spec.notes.append("No observations available to plot.")
        return spec

    names = ", ".join(c.country for c in plotted)
    spec.title = f"{name} - {names} ({spec.period})"

    if ctype in ("line", "multi_line"):
        spec.x_label = "Year"
        df = df.sort_values(["iso3", "year"])                      # explicit sort by year
        spec.points = [ChartPoint(iso3=r.iso3, country=r.country, x=int(r.year),
                                  value=None if pd.isna(r.value) else float(r.value))
                       for r in df.itertuples()]
    elif ctype == "bar":
        if intent == "change":                                     # first vs last observation in window
            spec.x_label = "Year"
            for iso, g in df.dropna(subset=["value"]).groupby("iso3", sort=False):
                g = g.sort_values("year")
                if len(g) < 2:
                    spec.notes.append(f"{g.country.iloc[0]}: fewer than two observations; not charted.")
                    continue
                for r in (g.iloc[0], g.iloc[-1]):
                    spec.points.append(ChartPoint(iso3=iso, country=r.country, x=str(int(r.year)),
                                                  value=float(r.value)))
        elif lo != hi:                                             # bar requested over a period: bars by year
            spec.x_label = "Year"
            df = df.sort_values(["iso3", "year"])
            spec.points = [ChartPoint(iso3=r.iso3, country=r.country, x=str(int(r.year)),
                                      value=None if pd.isna(r.value) else float(r.value))
                           for r in df.itertuples()]
        else:                                                      # one year, several countries
            spec.x_label = "Country"
            d = df.dropna(subset=["value"]).sort_values("year").groupby("iso3", sort=False).tail(1)
            spec.points = [ChartPoint(iso3=r.iso3, country=r.country, x=r.country, value=float(r.value))
                           for r in d.itertuples()]
            years = sorted({int(y) for y in d.year})
            if len(years) > 1:
                spec.notes.append("Countries are shown for different years: "
                                  + ", ".join(f"{r.country} {int(r.year)}" for r in d.itertuples()))
    missing = [c.country for c in plotted if c.missing_years]
    if missing:
        spec.notes.append("Missing observations are not filled in: " + ", ".join(missing))
    return spec


def ranking_chart_spec(ranking: RankingResult, info: IndicatorInfo) -> ChartSpec:
    name, ylab = _labels(info)
    kind = "Highest" if ranking.order == "desc" else "Lowest"
    spec = ChartSpec(chart_type="hbar", indicator_code=info.code, indicator_name=name, unit=info.unit,
                     countries=[r.iso3 for r in ranking.rows], period=str(ranking.year),
                     title=f"{name} - {kind} {len(ranking.rows)} economies ({ranking.year})",
                     x_label=ylab, y_label="Country",
                     points=[ChartPoint(iso3=r.iso3, country=r.country, x=r.country, value=r.value)
                             for r in ranking.rows],
                     notes=list(ranking.notes))
    if not ranking.rows:
        spec.chart_type = "none"
    return spec


# ---------------------------------------------------------------------------
def render(spec: ChartSpec) -> go.Figure | None:
    """Plotly figure from a ChartSpec (None for chart_type 'none')."""
    if spec.chart_type == "none":
        return None
    fig = go.Figure()
    by_country: dict[str, list[ChartPoint]] = {}
    for p in spec.points:
        by_country.setdefault(p.country, []).append(p)

    if spec.chart_type in ("line", "multi_line"):
        for c, pts in by_country.items():
            pts = sorted(pts, key=lambda p: p.x)
            fig.add_scatter(x=[p.x for p in pts], y=[p.value for p in pts], name=c, mode="lines+markers",
                            connectgaps=False)
        fig.update_layout(showlegend=spec.chart_type == "multi_line")
    elif spec.chart_type == "bar":
        if spec.x_label == "Year":                                 # change: start vs end per country
            for c, pts in by_country.items():
                fig.add_bar(x=[p.x for p in pts], y=[p.value for p in pts], name=c)
            fig.update_layout(barmode="group")
        else:
            fig.add_bar(x=[p.x for p in spec.points], y=[p.value for p in spec.points])
            fig.update_layout(showlegend=False)
    elif spec.chart_type == "hbar":
        pts = list(reversed(spec.points))                          # rank 1 at the top
        fig.add_bar(x=[p.value for p in pts], y=[p.x for p in pts], orientation="h")
        fig.update_layout(showlegend=False)

    fig.update_layout(title=spec.title, xaxis_title=spec.x_label, yaxis_title=spec.y_label,
                      template="plotly_white")
    if spec.chart_type in ("line", "multi_line"):
        fig.update_xaxes(type="linear", dtick=None)
    if spec.chart_type == "bar" and spec.x_label == "Year":
        fig.update_xaxes(type="category")
    if spec.notes:
        fig.add_annotation(text="; ".join(spec.notes), xref="paper", yref="paper", x=0, y=-0.25,
                           showarrow=False, align="left", font=dict(size=10))
    return fig


def figure_points(fig: go.Figure) -> list[tuple]:
    """(series, x, y) triples actually present in a figure; used to verify chart/data consistency."""
    out = []
    for t in fig.data:
        name = t.name
        if t.orientation == "h":
            out += [(name, yy, xx) for xx, yy in zip(t.x, t.y)]
        else:
            out += [(name, xx, yy) for xx, yy in zip(t.x, t.y)]
    return out
