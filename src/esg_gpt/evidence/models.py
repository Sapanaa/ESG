"""The Evidence Package: the typed contract between deterministic Python code and the LLM.

Rules
-----
* Every number in the package comes from the repository, the analytics functions or the chart layer; the
  builder never calculates anything new and never calls an LLM.
* Each number is stored raw AND as a display string produced by one formatting function, so the LLM, the
  chart and the later grounding checker agree on exactly how a value is written.
* `answerability` tells the generator whether it may answer, must say that data is missing, must ask for
  clarification, or must decline because no indicator matches.
* `internal` (retrieval details) and the chart points are NOT shown to the LLM (`llm_view`).
"""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Answerability = Literal["answerable", "partial", "no_data", "needs_clarification", "no_matching_indicator"]


class EvIndicator(BaseModel):
    code: str
    name: str
    pillar: str | None
    group: str | None
    unit: str | None
    definition: str | None            # None means: NO definition text exists; the LLM must not invent one
    is_percent: bool
    change_unit_label: str | None     # "percentage points" for percent units, else the unit itself
    in_framework: bool


class EvCountry(BaseModel):
    name: str
    iso3: str
    status: str                       # ok | partial | no_data_for_period | no_data_for_indicator | unknown_country


class EvPeriod(BaseModel):
    requested_start: int | None
    requested_end: int | None
    resolved_start: int | None
    resolved_end: int | None
    actual: dict[str, dict[str, int | None]] = Field(default_factory=dict)   # iso3 -> first/last observed year in window


class EvObs(BaseModel):
    iso3: str
    country: str
    year: int
    value: float
    display: str


class EvPoint(BaseModel):
    year: int
    value: float
    display: str


class EvChange(BaseModel):
    start: EvPoint | None
    end: EvPoint | None
    years_apart: int | None
    used_requested_years: bool
    abs_change: float | None
    abs_change_display: str | None
    pp_change_display: str | None     # only for percent-unit indicators; same number as abs_change
    pct_change: float | None
    pct_change_display: str | None
    notes: list[str] = Field(default_factory=list)


class EvSummary(BaseModel):
    n_obs: int
    start_year: int | None
    end_year: int | None
    mean_display: str | None
    median_display: str | None
    minimum: EvPoint | None
    maximum: EvPoint | None
    mean: float | None = None
    median: float | None = None


class EvCountryStats(BaseModel):
    iso3: str
    country: str
    latest: EvPoint | None = None
    change: EvChange | None = None
    summary: EvSummary | None = None


class EvRankRow(BaseModel):
    rank: int
    iso3: str
    country: str
    value: float
    display: str


class EvComparison(BaseModel):
    common_year: int | None
    values_at_common_year: dict[str, str] = Field(default_factory=dict)       # iso3 -> display
    leader_iso3: str | None
    difference_first_minus_second_display: str | None
    difference_unit_label: str | None
    notes: list[str] = Field(default_factory=list)


class EvRanking(BaseModel):
    year: int
    year_was_requested: bool
    order: str
    top_n: int | None
    n_ranked: int
    n_economies: int
    rows: list[EvRankRow]
    focus_rows: list[EvRankRow] = Field(default_factory=list)   # countries named in the question
    notes: list[str] = Field(default_factory=list)


class EvStatistics(BaseModel):
    per_country: list[EvCountryStats] = Field(default_factory=list)
    comparison: EvComparison | None = None
    ranking: EvRanking | None = None


class EvCountryQuality(BaseModel):
    iso3: str
    country: str
    status: str
    first_year: int | None
    last_year: int | None
    n_observed: int
    missing_years: list[int] = Field(default_factory=list)


class EvDataQuality(BaseModel):
    missing_values: bool
    per_country: list[EvCountryQuality] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    ambiguous_countries: list[dict] = Field(default_factory=list)
    unavailable_countries: list[dict] = Field(default_factory=list)
    known_gaps: list[str] = Field(default_factory=list)


class EvVisualization(BaseModel):
    required: bool
    chart_type: str
    title: str = ""
    x_label: str = ""
    y_label: str = ""
    requested_type: str | None = None                     # chart type the user asked for, if any
    notes: list[str] = Field(default_factory=list)
    points: list[dict] = Field(default_factory=list)      # kept for rendering; never shown to the LLM

    def to_spec(self):
        """Rebuild the ChartSpec for rendering (the UI draws exactly the points the evidence holds)."""
        from esg_gpt.visualization.charts import ChartPoint, ChartSpec
        return ChartSpec(chart_type=self.chart_type, title=self.title, x_label=self.x_label, y_label=self.y_label,
                         notes=list(self.notes), points=[ChartPoint(**p) for p in self.points])


class EvSource(BaseModel):
    provider: str = "World Bank Sovereign ESG Data Portal"
    workbook_sha256: str | None = None
    fetched_at_utc: str | None = None


class EvInternal(BaseModel):
    """Retrieval details: kept for evaluation and debugging, never shown to the LLM or the user."""
    retrieval_candidates: list[dict] = Field(default_factory=list)
    parser_low_confidence: bool = False
    indicator_phrase: str | None = None


class EvidencePackage(BaseModel):
    question: str
    intent: str
    answerability: Answerability
    answerability_reason: str | None = None
    indicator: EvIndicator | None = None
    alternative_indicators: list[dict] = Field(default_factory=list)   # code + name only, for ambiguous queries
    indicator_match: str | None = None      # 'confident' | 'ambiguous' (several indicators match about equally well)
    countries: list[EvCountry] = Field(default_factory=list)
    period: EvPeriod | None = None
    observations: list[EvObs] = Field(default_factory=list)
    statistics: EvStatistics = Field(default_factory=EvStatistics)
    data_quality: EvDataQuality = Field(default_factory=lambda: EvDataQuality(missing_values=False))
    visualization: EvVisualization = Field(default_factory=lambda: EvVisualization(required=False, chart_type="none"))
    source: EvSource = Field(default_factory=EvSource)
    internal: EvInternal = Field(default_factory=EvInternal)

    # ------------------------------------------------------------------
    def llm_view(self, max_observations: int = 40) -> dict[str, Any]:
        """Compact, LLM-safe view: no internal details, no chart points, bounded observation list.

        If there are more than `max_observations` observations, only the per-country statistics
        (start, end, latest, min, max) are given and `observations_omitted` says so, so the model is
        never handed more numbers than it can use and never needs to invent in-between values.
        """
        d = self.model_dump(exclude={"internal"}, mode="json")
        d["visualization"].pop("points", None)
        if len(self.observations) > max_observations:
            d["observations"] = []
            d["observations_omitted"] = (f"{len(self.observations)} yearly observations are not listed; use the "
                                         "statistics block (start, end, latest, minimum, maximum).")
        for o in d["observations"]:
            o.pop("value", None)             # the LLM sees the display string only
        return d

    def allowed_numbers(self, max_observations: int = 40) -> set[float]:
        """Every number the LLM is allowed to quote: all numbers in `llm_view` (years included),
        parsed from ints, floats and numeric display strings. Used by the grounding checker."""
        out: set[float] = set()

        def walk(x):
            if isinstance(x, bool) or x is None:
                return
            if isinstance(x, (int, float)):
                out.add(float(x))
            elif isinstance(x, str):
                t = x.replace(",", "").lstrip("+")
                try:
                    out.add(float(t))
                except ValueError:
                    pass
            elif isinstance(x, dict):
                for v in x.values():
                    walk(v)
            elif isinstance(x, list):
                for v in x:
                    walk(v)
        walk(self.llm_view(max_observations))
        return out
