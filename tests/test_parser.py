import pytest

from esg_gpt.query.parser import QueryParser

P = QueryParser()


def parse(q):
    return P.parse(q)


@pytest.mark.parametrize("q,intent", [
    ("What was Portugal's renewable energy consumption in 2020?", "value_lookup"),
    ("What is Portugal's most recent Government Effectiveness score?", "latest_value"),
    ("How long do people live in Spain these days?", "latest_value"),
    ("How has Portugal's life expectancy changed since 2000?", "trend"),
    ("Show the trend in Spain's GDP growth from 2000 to 2020.", "trend"),            # 'growth' is a noun here
    ("What was Spain's average GDP growth between 2010 and 2019?", "average"),
    ("By how much did Portugal's renewable energy share change between 2010 and 2020?", "change"),
    ("What was the percentage change in Portugal's CO2 emissions between 2000 and 2020?", "change"),
    ("Compare Portugal and Spain's CO2 emissions from 2010 to 2023.", "country_comparison"),
    ("Is life expectancy higher in Portugal or Spain in 2020?", "country_comparison"),
    ("Which countries have the highest renewable energy consumption?", "ranking"),
    ("What does Government Effectiveness measure?", "definition"),
    ("How is Portugal doing on clean energy?", "summary"),
])
def test_intents(q, intent):
    assert parse(q).intent == intent


def test_years():
    f = lambda q: (parse(q).start_year, parse(q).end_year)
    assert f("Portugal life expectancy in 2015") == (2015, 2015)
    assert f("Portugal life expectancy since 2000") == (2000, None)
    assert f("Portugal life expectancy from 2010 to 2020") == (2010, 2020)
    assert f("Portugal life expectancy between 2020 and 2010") == (2010, 2020)
    assert f("Portugal life expectancy up to 2018") == (None, 2018)
    assert f("Portugal life expectancy") == (None, None)
    assert f("Population aged 65 and above in Italy") == (None, None)   # 65 is not a year


def test_ranking_n_and_order():
    p = parse("Which 5 countries had the lowest under-5 mortality in 2020?")
    assert (p.intent, p.top_n, p.order, p.start_year, p.end_year) == ("ranking", 5, "asc", 2020, 2020)
    q = parse("Which countries have the highest renewable energy consumption?")
    assert q.top_n is None and q.effective_top_n == 10 and q.order == "desc"
    assert parse("Top three countries for life expectancy in 2021").top_n == 3
    assert parse("Life expectancy in Portugal").effective_top_n is None


def test_indicator_phrase_strips_countries_years_and_question_words():
    assert parse("What was Portugal's renewable energy consumption in 2020?").indicator_phrase == "renewable energy consumption"
    assert parse("Compare Portugal and Spain's CO2 emissions from 2010 to 2023.").indicator_phrase == "CO2 emissions"
    assert parse("Which countries have the highest renewable energy consumption?").indicator_phrase == "renewable energy consumption"


def test_countries_flow_through_with_warnings():
    p = parse("Compare Europe and Korea and Portugal on life expectancy")
    assert p.country_codes == ["PRT"]
    states = {c.text: c.state for c in p.countries}
    assert states == {"Europe": "unavailable", "Korea": "ambiguous", "Portugal": "resolved"}
    assert len(p.warnings) == 2
    assert p.intent == "country_comparison"


def test_chart_need_follows_chart_policy():
    assert parse("What was Portugal's renewable energy consumption in 2020?").needs_chart is False
    assert parse("How has Portugal's life expectancy changed since 2000?").needs_chart is True
    assert parse("What does Government Effectiveness measure?").needs_chart is False


def test_no_intent_signal_is_flagged_low_confidence():
    p = parse("renewable energy")
    assert p.intent == "summary" and p.low_confidence and p.warnings


# ---- KNOWN LIMITATIONS, found on the held-out set (benchmark/parser_heldout.csv) ----------------
# strict xfail: if someone fixes one, this test fails and the documentation must be updated.
KNOWN = [
    ("How did Brazil's Internet usage develop between 2000 and 2015?", "trend"),       # H003 verb 'develop'
    ("How is Spain performing on education?", "summary"),                              # H020 'performing'
    ("Show me Poland's GDP growth from 2010 until 2020", "trend"),                     # H023 no trend word
    ("Is Portugal's life expectancy improving?", "trend"),                             # H034 implicit trend
    ("Lowest 5 countries in labor force participation in 2015", "ranking"),            # H036 no rank phrase
    ("Biggest emitters of CO2 in 2020", "ranking"),                                    # H037 paraphrase of ranking
]


@pytest.mark.xfail(strict=True, reason="documented limitation of the rule-based parser (see docs/progress.md)")
@pytest.mark.parametrize("q,intent", KNOWN)
def test_known_limitations(q, intent):
    assert parse(q).intent == intent


@pytest.mark.xfail(strict=True, reason="typos are not fuzzy-matched in free text (H031)")
def test_typo_in_free_text_is_not_resolved():
    assert parse("What is Portugual's life expectancy?").country_codes == ["PRT"]


def test_lone_weak_word_phrase_is_dropped():
    assert parse("How long do people live in Spain these days?").indicator_phrase is None
    assert parse("What was GDP in Spain in 2020?").indicator_phrase == "GDP"
    assert parse("What was Spain's CO2 in 2020?").indicator_phrase == "CO2"


def test_chart_type_request_is_detected_and_stripped():
    r = parse("Compare Portugal and Spain's renewable energy consumption from 2010 to 2021 as a bar chart.")
    assert r.requested_chart == "bar" and r.indicator_phrase == "renewable energy consumption"
    assert r.question.endswith("bar chart.")                       # the original question is kept
    assert parse("Show a line chart of life expectancy in Spain since 2000").requested_chart == "line"
    assert parse("Make a bar graph of CO2 emissions in Portugal and Spain in 2020").indicator_phrase == "CO2 emissions"
    assert parse("Compare Portugal and Spain on renewable energy consumption in 2020").requested_chart is None
    assert parse("How many crossbars does Spain have?").requested_chart is None
