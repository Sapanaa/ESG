"""Typed output of the query parser."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, computed_field

from esg_gpt import config
from esg_gpt.visualization.charts import choose_chart_type

# Controlled taxonomy: the parser can never emit a free-form intent string.
# ("unanswerable" is decided later, by retrieval, when no indicator matches.)
Intent = Literal["value_lookup", "latest_value", "definition", "trend", "change",
                 "country_comparison", "ranking", "average", "summary"]


class CountryMention(BaseModel):
    text: str
    state: Literal["resolved", "ambiguous", "unavailable"]
    iso3: str | None = None
    canonical_name: str | None = None
    candidates: list[str] = Field(default_factory=list)   # ISO3 codes when ambiguous
    reason: str | None = None


class ParsedQuery(BaseModel):
    question: str
    intent: Intent
    indicator_phrase: str | None = None
    countries: list[CountryMention] = Field(default_factory=list)
    start_year: int | None = None
    end_year: int | None = None
    top_n: int | None = None            # explicit N only; see effective_top_n
    order: Literal["asc", "desc"] | None = None
    low_confidence: bool = False
    requested_chart: Literal["bar", "line"] | None = None   # explicit chart-type request in the question
    warnings: list[str] = Field(default_factory=list)

    @property
    def country_codes(self) -> list[str]:
        return [c.iso3 for c in self.countries if c.state == "resolved" and c.iso3]

    @property
    def effective_top_n(self) -> int | None:
        if self.intent != "ranking":
            return None
        return self.top_n if self.top_n is not None else config.DEFAULT_TOP_N

    @property
    def single_year(self) -> bool:
        return self.start_year is not None and self.start_year == self.end_year

    @computed_field  # type: ignore[prop-decorator]
    @property
    def needs_chart(self) -> bool:
        return choose_chart_type(self.intent, max(len(self.country_codes), 1), self.single_year, self.requested_chart) != "none"
