"""Typed analytics results. Values are stored at full precision; round only for display."""
from __future__ import annotations

from pydantic import BaseModel, Field


class Point(BaseModel):
    year: int
    value: float


class ChangeResult(BaseModel):
    """Change between the first and last observation INSIDE the requested window.

    `abs_change` is always b - a. `pp_change` is only set for percent-unit indicators and is
    numerically equal to abs_change (named separately so wording cannot confuse the two).
    `pct_change` is relative change; it is None (with a reason) when not meaningful.
    """
    requested_start: int | None
    requested_end: int | None
    start: Point | None
    end: Point | None
    years_apart: int | None
    used_requested_years: bool
    abs_change: float | None = None
    pp_change: float | None = None
    pct_change: float | None = None
    notes: list[str] = Field(default_factory=list)


class SummaryStats(BaseModel):
    n_obs: int
    start_year: int | None = None
    end_year: int | None = None
    mean: float | None = None
    median: float | None = None
    minimum: Point | None = None
    maximum: Point | None = None


class CagrResult(BaseModel):
    cagr_pct: float | None
    years: int | None
    notes: list[str] = Field(default_factory=list)


class RankedRow(BaseModel):
    rank: int
    iso3: str
    country: str
    value: float


class RankingResult(BaseModel):
    year: int
    order: str
    n_ranked: int
    top_n: int | None
    rows: list[RankedRow]
    notes: list[str] = Field(default_factory=list)


class ComparisonEntry(BaseModel):
    iso3: str
    country: str
    status: str
    change: ChangeResult | None = None
    latest: Point | None = None
    stats: SummaryStats | None = None


class Comparison(BaseModel):
    entries: list[ComparisonEntry]
    common_year: int | None = None
    values_at_common_year: dict[str, float] = Field(default_factory=dict)
    leader_iso3: str | None = None
    # first country minus second, only for exactly two countries
    difference_first_minus_second: float | None = None
    difference_is_percentage_points: bool = False
    notes: list[str] = Field(default_factory=list)
