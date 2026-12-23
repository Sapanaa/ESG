import json
from types import SimpleNamespace

from esg_gpt.evaluation.scoring import expected_from_gold, matches, answer_numbers, score_answer


def row(d):
    return SimpleNamespace(expected_answer=json.dumps(d))


def test_matching_strict_vs_lenient():
    n = answer_numbers("It was 31 percent")
    assert matches(31.3, n, False) and not matches(31.3, n, True)
    assert matches(31.3, answer_numbers("31.3%"), True)
    assert not matches(31.3, answer_numbers("32.3%"), False)
    assert matches(82.8317, answer_numbers("82.83 years"), True)
    assert matches(1234.5, answer_numbers("1,234 Mt"), True)


def test_values_question():
    e = expected_from_gold(row({"PRT": {"year": 2020, "value": 31.3}}), {})
    assert score_answer("Portugal had 31.3% in 2020.", e, []).correct_strict
    assert not score_answer("Portugal had 28.0% in 2020.", e, []).correct_lenient
    assert score_answer("Portugal had 31.3% in 2020.", e, []).years_named


def test_change_requires_abs_change():
    e = expected_from_gold(row({"PRT": {"start_value": 27.8, "end_value": 31.3, "abs_change": 3.5, "pct_change": 12.5899}}), {})
    assert not score_answer("It rose from 27.8 to 31.3.", e, []).correct_lenient      # change itself missing
    assert score_answer("It rose from 27.8 to 31.3, up 3.5 points.", e, []).correct_strict


def test_ranking_needs_top1_name_and_value():
    e = expected_from_gold(row({"year": 2021, "order": "desc", "top": [{"iso3": "COD", "value": 96.3}, {"iso3": "SOM", "value": 95.4}]}),
                           {"COD": "Congo, Dem. Rep."})
    assert score_answer("Congo, Dem. Rep. leads with 96.3.", e, []).correct_strict
    assert not score_answer("Somalia leads with 96.3.", e, []).correct_lenient


def test_abstain():
    e = expected_from_gold(row({"PRT": {"available": False, "earliest_year": 1996, "latest_year": 2024}}), {})
    assert score_answer("There is no data for 1970; earliest year is 1996.", e, []).correct_strict
    assert not score_answer("There is no data, but it was about 0.5.", e, ["0.5"]).correct_lenient
    assert not score_answer("It was 0.5 in 1970.", e, ["0.5"]).correct_lenient
    assert expected_from_gold(row({"answerable": False}), {}).kind == "abstain"
    assert expected_from_gold(row({"indicator_name": "x", "definition_text": None}), {}).kind == "abstain"


def test_refusal_with_words_between_no_and_data():
    from esg_gpt.evaluation.scoring import REFUSAL_RE
    assert REFUSAL_RE.search("The data shows no renewable energy consumption data for Portugal in 2023.")
    assert not REFUSAL_RE.search("Portugal had 31.3% in 2020, and data exists for every year.")


def test_refusal_wording_variants():
    from esg_gpt.evaluation.scoring import REFUSAL_RE
    assert REFUSAL_RE.search("Portugal's value in 1970 was not provided in the data.")
    assert REFUSAL_RE.search("The provided data only lists the indicator name and unit.")


def test_b1m_has_answer_v1_rules_but_flat_data():
    from esg_gpt import baselines as bl
    from esg_gpt.evidence.builder import EvidenceBuilder
    from esg_gpt.generation.prompt import SYSTEM_PROMPT
    from esg_gpt.query.parser import QueryParser
    b = EvidenceBuilder()
    pkg = b.build(QueryParser().parse("What was Portugal's renewable energy consumption in 2020?"), "EG.FEC.RNEW.ZS")
    m1, m1m = bl.messages_b1(pkg, b.repo), bl.messages_b1m(pkg, b.repo)
    assert m1[1] == m1m[1] and m1[0] != m1m[0]                     # same data dump, different system prompt
    for phrase in ("Never calculate, round, estimate", "percentage points", "Do not call countries"):
        assert phrase in SYSTEM_PROMPT and phrase in bl.SYSTEM_B1M
    assert "answerability" not in m1m[1]["content"] and "data_quality" not in m1m[1]["content"]


def test_field_ablation_adds_only_requested_fields():
    from esg_gpt import baselines as bl
    from esg_gpt.evidence.builder import EvidenceBuilder
    from esg_gpt.query.parser import QueryParser
    b = EvidenceBuilder()
    pkg = b.build(QueryParser().parse("What was Portugal's Government Effectiveness in 1970?"), "GOV_WGI_GE_EST")
    base = bl.messages_b1m(pkg, b.repo)[1]["content"]
    st = bl.messages_b1m_plus(pkg, b.repo, {"status"})[1]["content"]
    cov = bl.messages_b1m_plus(pkg, b.repo, {"coverage"})[1]["content"]
    assert "STATUS: no_data" in st and "COVERAGE" not in st and "1996" not in st      # label only, no range leak
    assert "1996" in cov and "STATUS:" not in cov
    assert "INFO:" not in base
    ind = bl.messages_b1m_plus(pkg, b.repo, {"indicator"})[1]["content"]
    assert "pillar Governance" in ind and "STATUS" not in ind
