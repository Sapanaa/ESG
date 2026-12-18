import json

import pytest

from esg_gpt.evidence.builder import EvidenceBuilder
from esg_gpt.evidence.models import EvidencePackage
from esg_gpt.query.parser import QueryParser

P, B = QueryParser(), EvidenceBuilder()


def build(q, code):
    return B.build(P.parse(q), code)


def test_value_lookup_answerable():
    p = build("What was Portugal's renewable energy consumption in 2020?", "EG.FEC.RNEW.ZS")
    assert p.answerability == "answerable"
    assert p.observations[0].display == "31.3"


def test_partial_when_years_missing():
    p = build("Compare renewable energy consumption in Portugal and Spain from 2010 to 2023.", "EG.FEC.RNEW.ZS")
    assert p.answerability == "partial" and p.data_quality.missing_values
    assert p.statistics.comparison.common_year == 2021
    assert p.statistics.comparison.difference_unit_label == "percentage points"


def test_no_data_keeps_available_range():
    p = build("What was Portugal's Government Effectiveness in 1970?", "GOV_WGI_GE_EST")
    assert p.answerability == "no_data" and "1996" in p.answerability_reason and not p.observations


def test_ranking_tie_note():
    p = build("Which 5 countries had the lowest under-5 mortality in 2020?", "SH.DYN.MORT")
    assert any("Tie" in n for n in p.statistics.ranking.notes)


def test_definition_is_not_invented():
    p = build("What does Government Effectiveness measure?", "GOV_WGI_GE_EST")
    assert p.indicator.definition is None and p.answerability == "partial"


def test_ambiguous_country_needs_clarification():
    assert build("Life expectancy in Korea", "SP.DYN.LE00.IN").answerability == "needs_clarification"


def test_no_indicator():
    assert build("What was Portugal's stock market return in 2020?", None).answerability == "no_matching_indicator"


def test_llm_view_hides_internal_and_chart_points():
    p = build("Compare renewable energy consumption in Portugal and Spain from 2010 to 2021.", "EG.FEC.RNEW.ZS")
    v = json.dumps(p.llm_view())
    assert "retrieval_candidates" not in v and '"points"' not in v


def test_allowed_numbers_and_roundtrip():
    p = build("What was Portugal's renewable energy consumption in 2020?", "EG.FEC.RNEW.ZS")
    assert 31.3 in p.allowed_numbers()
    assert EvidencePackage.model_validate_json(p.model_dump_json()) == p


def test_prompt_messages():
    from esg_gpt.generation.prompt import PROMPT_VERSION, build_messages
    p = build("What was Portugal's renewable energy consumption in 2020?", "EG.FEC.RNEW.ZS")
    m = build_messages(p)
    assert [x["role"] for x in m] == ["system", "user"] and PROMPT_VERSION in {"answer-v1"}
    assert "31.3" in m[1]["content"] and p.question in m[1]["content"]
    assert "retrieval_candidates" not in m[1]["content"]


def test_requested_bar_chart_reaches_the_evidence_and_renders():
    from esg_gpt.visualization.charts import figure_points, render
    p = build("Compare renewable energy consumption in Portugal and Spain from 2018 to 2021 as a bar chart.", "EG.FEC.RNEW.ZS")
    v = p.visualization
    assert v.chart_type == "bar" and v.requested_type == "bar" and v.x_label == "Year"
    fig = render(v.to_spec())
    shown = {(n, x, round(y, 4)) for n, x, y in figure_points(fig)}
    held = {(o.country, str(o.year), round(o.value, 4)) for o in p.observations}
    assert shown == held                                           # the chart plots exactly the retrieved values
