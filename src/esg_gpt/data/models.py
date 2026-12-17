"""Typed results returned by the data layer (consumed later by the Evidence Package)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Status = Literal["ok", "partial", "no_data_for_period", "no_data_for_indicator", "unknown_country"]


class ResolvedCountry(BaseModel):
    iso3: str
    canonical_name: str
    matched_text: str
    method: Literal["iso3", "name", "alias", "fuzzy"]
    confidence: float = 1.0


class Resolution(BaseModel):
    """Outcome of resolving one piece of text. Exactly one of the three states."""
    text: str
    state: Literal["resolved", "ambiguous", "unavailable", "unresolved"]
    country: ResolvedCountry | None = None
    candidates: list[ResolvedCountry] = Field(default_factory=list)
    reason: str | None = None


class IndicatorInfo(BaseModel):
    code: str
    name: str
    pillar: str | None
    group: str | None
    unit: str | None
    definition: str | None
    is_percent: bool


class CountryCoverage(BaseModel):
    iso3: str
    country: str | None
    status: Status
    first_year: int | None = None
    last_year: int | None = None
    n_observed: int = 0
    missing_years: list[int] = Field(default_factory=list)


class Observation(BaseModel):
    iso3: str
    country: str
    year: int
    value: float | None


class SeriesResult(BaseModel):
    indicator: IndicatorInfo
    requested_start: int | None
    requested_end: int | None
    resolved_start: int
    resolved_end: int
    observations: list[Observation]
    coverage: list[CountryCoverage]
    warnings: list[str] = Field(default_factory=list)

    def frame(self):
        import pandas as pd
        df = pd.DataFrame([o.model_dump() for o in self.observations])
        df.insert(2, "indicator_code", self.indicator.code)
        return df.sort_values(["iso3", "year"]).reset_index(drop=True)


class CrossSectionRow(BaseModel):
    iso3: str
    country: str
    value: float


class CrossSectionResult(BaseModel):
    """All non-null values for one indicator in one year (unranked; see analytics.rank)."""
    indicator: IndicatorInfo
    year: int
    year_was_requested: bool
    n_countries_with_data: int
    n_economies: int
    rows: list[CrossSectionRow]
    warnings: list[str] = Field(default_factory=list)
