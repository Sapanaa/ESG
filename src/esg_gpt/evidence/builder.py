"""Evidence Package builder.

Orchestrates the deterministic layer for one parsed question and one chosen indicator, and packages
the results. It performs NO new calculations (everything comes from repository / analytics / charts),
makes NO LLM call, and never invents or interpolates a value.

Intent handling
  value_lookup, latest_value, trend, change, average, summary, country_comparison -> series (+ statistics)
  ranking                                                                        -> cross-section + rank
  definition                                                                     -> indicator metadata only
"""
from __future__ import annotations

import pandas as pd

from esg_gpt.analytics import stats
from esg_gpt.analytics.compare import compare
from esg_gpt.analytics.models import ChangeResult, Comparison, Point, RankingResult, SummaryStats
from esg_gpt.data.models import SeriesResult
from esg_gpt.data.repository import ObservationRepository, UnknownIndicatorError
from esg_gpt.evidence.formatting import fmt, fmt_signed
from esg_gpt.evidence.models import (EvChange, EvComparison, EvCountry, EvCountryQuality, EvCountryStats,
                                     EvDataQuality, EvidencePackage, EvIndicator, EvInternal, EvObs, EvPeriod,
                                     EvPoint, EvRanking, EvRankRow, EvSource, EvStatistics, EvSummary,
                                     EvVisualization)
from esg_gpt.query.models import ParsedQuery
from esg_gpt.visualization.charts import ranking_chart_spec, series_chart_spec

NEEDS_COUNTRY = {"value_lookup", "latest_value", "trend", "change", "country_comparison", "average", "summary"}


def _pt(p: Point | None) -> EvPoint | None:
    return None if p is None else EvPoint(year=p.year, value=p.value, display=fmt(p.value))


def _change(c: ChangeResult, is_percent: bool) -> EvChange:
    return EvChange(start=_pt(c.start), end=_pt(c.end), years_apart=c.years_apart,
                    used_requested_years=c.used_requested_years, abs_change=c.abs_change,
                    abs_change_display=fmt_signed(c.abs_change),
                    pp_change_display=fmt_signed(c.pp_change) if is_percent else None,
                    pct_change=c.pct_change, pct_change_display=fmt_signed(c.pct_change), notes=list(c.notes))


def _summary(s: SummaryStats) -> EvSummary:
    return EvSummary(n_obs=s.n_obs, start_year=s.start_year, end_year=s.end_year, mean=s.mean, median=s.median,
                     mean_display=fmt(s.mean), median_display=fmt(s.median),
                     minimum=_pt(s.minimum), maximum=_pt(s.maximum))


class EvidenceBuilder:
    def __init__(self, repo: ObservationRepository | None = None) -> None:
        self.repo = repo or ObservationRepository()

    # ---------------------------------------------------------------- public
    def build(self, parsed: ParsedQuery, indicator_code: str | None, alternatives: list[dict] | None = None,
              retrieval_candidates: list[dict] | None = None, indicator_match: str | None = None) -> EvidencePackage:
        pkg = EvidencePackage(
            question=parsed.question, intent=parsed.intent, answerability="answerable",
            alternative_indicators=alternatives or [], indicator_match=indicator_match,
            source=EvSource(**{k: v for k, v in self.repo.provenance().items() if k in ("workbook_sha256", "fetched_at_utc")}),
            internal=EvInternal(retrieval_candidates=retrieval_candidates or [],
                                parser_low_confidence=parsed.low_confidence, indicator_phrase=parsed.indicator_phrase))
        dq = pkg.data_quality
        dq.warnings += list(parsed.warnings)
        for c in parsed.countries:
            if c.state == "ambiguous":
                dq.ambiguous_countries.append({"text": c.text, "candidates": [self.repo._countries.get(i, i) for i in c.candidates]})
            elif c.state == "unavailable":
                dq.unavailable_countries.append({"text": c.text, "reason": c.reason})

        # ---- indicator
        if indicator_code is None:
            return self._stop(pkg, "no_matching_indicator", "No indicator in the World Bank ESG data matches the question.")
        try:
            info = self.repo.indicator_info(indicator_code)
        except UnknownIndicatorError:
            return self._stop(pkg, "no_matching_indicator", f"Unknown indicator code {indicator_code}.")
        in_fw = info.pillar is not None
        pkg.indicator = EvIndicator(code=info.code, name=info.name, pillar=info.pillar, group=info.group, unit=info.unit,
                                    definition=info.definition, is_percent=info.is_percent, in_framework=in_fw,
                                    change_unit_label="percentage points" if info.is_percent else info.unit)
        if info.definition is None:
            dq.known_gaps.append("No definition text is available for this indicator.")
        if not in_fw:
            dq.known_gaps.append("This indicator is not part of the official ESG Framework and has no ESG pillar.")

        if parsed.intent == "definition":
            pkg.answerability = "partial" if info.definition is None else "answerable"
            if info.definition is None:
                pkg.answerability_reason = ("Only the indicator name, unit and ESG classification are known; "
                                            "there is no definition text to quote.")
            return pkg

        if parsed.intent == "ranking":
            return self._ranking(pkg, parsed, info)

        # ---- countries
        codes = parsed.country_codes
        if parsed.intent in NEEDS_COUNTRY and not codes:
            if dq.ambiguous_countries:
                return self._stop(pkg, "needs_clarification", "A country name in the question is ambiguous: "
                                  + "; ".join(f"'{a['text']}' could be {', '.join(a['candidates'])}" for a in dq.ambiguous_countries))
            if dq.unavailable_countries:
                return self._stop(pkg, "no_data", "; ".join(f"'{u['text']}': {u['reason']}" for u in dq.unavailable_countries))
            return self._stop(pkg, "needs_clarification", "No country was identified in the question.")
        return self._series(pkg, parsed, info, codes)

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _stop(pkg: EvidencePackage, status: str, reason: str) -> EvidencePackage:
        pkg.answerability, pkg.answerability_reason = status, reason  # type: ignore[assignment]
        return pkg

    def _series(self, pkg: EvidencePackage, parsed: ParsedQuery, info, codes: list[str]) -> EvidencePackage:
        intent, a, b = parsed.intent, parsed.start_year, parsed.end_year
        if intent == "value_lookup" and a is None and b is None:
            a = b = None
        res: SeriesResult = self.repo.get_series(info.code, codes, a, b)
        dq = pkg.data_quality
        dq.warnings += res.warnings
        for c in res.coverage:
            dq.per_country.append(EvCountryQuality(iso3=c.iso3, country=c.country or c.iso3, status=c.status,
                                                   first_year=c.first_year, last_year=c.last_year,
                                                   n_observed=c.n_observed, missing_years=c.missing_years))
            if c.country:
                pkg.countries.append(EvCountry(name=c.country, iso3=c.iso3, status=c.status))
        dq.missing_values = any(c.missing_years or c.status in ("no_data_for_period", "no_data_for_indicator") for c in res.coverage)

        df = res.frame() if res.observations else pd.DataFrame(columns=["iso3", "country", "year", "value"])
        obs = df.dropna(subset=["value"]) if len(df) else df
        pkg.observations = [EvObs(iso3=r.iso3, country=r.country, year=int(r.year), value=float(r.value), display=fmt(r.value))
                            for r in obs.itertuples()]
        pkg.period = EvPeriod(requested_start=a, requested_end=b, resolved_start=res.resolved_start,
                              resolved_end=res.resolved_end,
                              actual={c.iso3: self._actual(obs, c.iso3, res.resolved_start, res.resolved_end) for c in res.coverage if c.country})

        usable = [c for c in res.coverage if c.status in ("ok", "partial")]
        if not usable:
            reasons = []
            for c in res.coverage:
                if c.status == "no_data_for_period":
                    reasons.append(f"{c.country}: no observation in the requested period (data available {c.first_year}-{c.last_year})")
                elif c.status == "no_data_for_indicator":
                    reasons.append(f"{c.country}: the dataset has no observations for this indicator")
                else:
                    reasons.append(f"{c.iso3}: unknown country")
            return self._stop(pkg, "no_data", "; ".join(reasons))

        # ---- statistics (all from analytics; nothing computed here)
        lo = a if a is not None else res.resolved_start
        hi = b if b is not None else res.resolved_end
        comp: Comparison | None = None
        if intent == "country_comparison" or len(usable) >= 2:
            comp = compare(res, a, b)
        entries = {e.iso3: e for e in comp.entries} if comp else {}
        for c in usable:
            s = pd.Series(obs[obs.iso3 == c.iso3].value.values, index=obs[obs.iso3 == c.iso3].year.values, dtype=float)
            cs = EvCountryStats(iso3=c.iso3, country=c.country or c.iso3, latest=_pt(stats.latest(stats.clean(s, a, b))))
            if intent in ("trend", "change", "summary", "country_comparison"):
                cs.change = _change(stats.change(s, a, b, info.is_percent), info.is_percent)
            if intent in ("trend", "average", "summary", "country_comparison"):
                cs.summary = _summary(stats.summary_stats(s, a, b))
            pkg.statistics.per_country.append(cs)
        if comp is not None and len(usable) >= 2:
            diff = comp.difference_first_minus_second
            pkg.statistics.comparison = EvComparison(
                common_year=comp.common_year,
                values_at_common_year={k: fmt(v) for k, v in comp.values_at_common_year.items()},
                leader_iso3=comp.leader_iso3,
                difference_first_minus_second_display=fmt_signed(diff) if diff is not None else None,
                difference_unit_label=("percentage points" if info.is_percent else info.unit) if diff is not None else None,
                notes=list(comp.notes))

        # ---- status, chart
        incomplete = len(usable) < len(res.coverage) or any(c.missing_years for c in usable) or bool(
            pkg.data_quality.ambiguous_countries or pkg.data_quality.unavailable_countries)
        pkg.answerability = "partial" if incomplete else "answerable"
        if incomplete:
            pkg.answerability_reason = "Some requested countries or years have no data, or a country in the question could not be used."
        spec = series_chart_spec(res, intent, a, b, requested=parsed.requested_chart)
        pkg.visualization = EvVisualization(required=spec.chart_type != "none", chart_type=spec.chart_type,
                                            title=spec.title, x_label=spec.x_label, y_label=spec.y_label,
                                            requested_type=parsed.requested_chart, notes=list(spec.notes),
                                            points=[p.model_dump() for p in spec.points])
        return pkg

    @staticmethod
    def _actual(obs: pd.DataFrame, iso: str, lo: int, hi: int) -> dict:
        d = obs[(obs.iso3 == iso) & (obs.year >= lo) & (obs.year <= hi)] if len(obs) else obs
        return {"first": int(d.year.min()) if len(d) else None, "last": int(d.year.max()) if len(d) else None}

    def _ranking(self, pkg: EvidencePackage, parsed: ParsedQuery, info) -> EvidencePackage:
        year = parsed.start_year if parsed.single_year else (parsed.end_year or parsed.start_year)
        if parsed.start_year and parsed.end_year and not parsed.single_year:
            pkg.data_quality.warnings.append("A period was given for a ranking; the ranking uses a single year "
                                             f"({parsed.end_year}).")
        cs = self.repo.get_cross_section(info.code, year)
        pkg.data_quality.warnings += cs.warnings
        if not cs.rows:
            return self._stop(pkg, "no_data", f"No observations for this indicator in {cs.year}.")
        rows = [(r.iso3, r.country, r.value) for r in cs.rows]
        order = parsed.order or "desc"
        n = parsed.effective_top_n
        top = stats.rank(rows, cs.year, order, n)
        full = stats.rank(rows, cs.year, order, None)
        focus = [r for r in full.rows if r.iso3 in set(parsed.country_codes) and r.iso3 not in {x.iso3 for x in top.rows}]
        mk = lambda r: EvRankRow(rank=r.rank, iso3=r.iso3, country=r.country, value=r.value, display=fmt(r.value))  # noqa: E731
        pkg.statistics.ranking = EvRanking(year=cs.year, year_was_requested=cs.year_was_requested, order=order, top_n=n,
                                           n_ranked=top.n_ranked, n_economies=cs.n_economies,
                                           rows=[mk(r) for r in top.rows], focus_rows=[mk(r) for r in focus],
                                           notes=list(top.notes))
        pkg.observations = [EvObs(iso3=r.iso3, country=r.country, year=cs.year, value=r.value, display=fmt(r.value)) for r in top.rows]
        pkg.period = EvPeriod(requested_start=parsed.start_year, requested_end=parsed.end_year,
                              resolved_start=cs.year, resolved_end=cs.year)
        pkg.countries = [EvCountry(name=r.country, iso3=r.iso3, status="ok") for r in top.rows]
        pkg.data_quality.missing_values = cs.n_countries_with_data < cs.n_economies
        spec = ranking_chart_spec(top, info)
        if parsed.requested_chart == "line":
            spec.notes.append("A ranking is shown as a horizontal bar chart; a line chart would not be meaningful.")
        pkg.visualization = EvVisualization(required=spec.chart_type != "none", chart_type=spec.chart_type,
                                            title=spec.title, x_label=spec.x_label, y_label=spec.y_label,
                                            requested_type=parsed.requested_chart, notes=list(spec.notes),
                                            points=[p.model_dump() for p in spec.points])
        pkg.answerability = "partial" if pkg.data_quality.warnings and cs.n_countries_with_data < 0.5 * cs.n_economies else "answerable"
        return pkg
