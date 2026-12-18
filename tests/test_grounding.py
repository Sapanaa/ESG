from esg_gpt.evidence.builder import EvidenceBuilder
from esg_gpt.generation.grounding import check_answer
from esg_gpt.query.parser import QueryParser

P, B = QueryParser(), EvidenceBuilder()
pkg = B.build(P.parse("Compare renewable energy consumption in Portugal and Spain from 2010 to 2023."), "EG.FEC.RNEW.ZS")


def test_grounded_answer_passes():
    a = ("In 2021 Portugal's renewable energy share was 32.3% versus 19.0% in Spain, +13.3 percentage points; "
         "data for 2022-2023 are missing.")
    r = check_answer(a, pkg)
    assert r.strict_pass and not r.ungrounded


def test_fabricated_number_fails():
    r = check_answer("Portugal reached 35.1% in 2021.", pkg)
    assert r.ungrounded == ["35.1"] and not r.lenient_pass


def test_rounded_is_lenient_only():
    r = check_answer("Portugal had 32% in 2021.", pkg)
    assert r.rounded == ["32"] and r.lenient_pass and not r.strict_pass


def test_self_computed_sum_fails():
    assert check_answer("Combined they had 51.3 in 2021.", pkg).ungrounded == ["51.3"]


def test_indicator_code_and_country_digits_ignored():
    p = B.build(P.parse("Life expectancy in Portugal in 2020"), "SP.DYN.LE00.IN")
    r = check_answer("SP.DYN.LE00.IN for Portugal in 2020 is " + p.observations[0].display + ".", p)
    assert r.strict_pass


def test_thousands_separator():
    from esg_gpt.generation.grounding import NUM_RE
    assert NUM_RE.findall("1,234.5 and 12") == ["1,234.5", "12"]
