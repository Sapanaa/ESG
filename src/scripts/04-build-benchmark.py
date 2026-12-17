"""04 - Build the ESG-GPT benchmark (question set + DRAFT gold answers).

Questions are written by hand below. Expected numerical answers are computed
straight from data/raw/observations.parquet - NOT from the ESG-GPT pipeline -
so they are independent of the system under test. They are still DRAFTS:
every row has gold_verified=False until a human has checked the values against
the World Bank Sovereign ESG portal (https://esgdata.worldbank.org).

Output: benchmark/questions.csv   (fixed artefact; commit it)

Run:  uv run python src/scripts/04-build-benchmark.py
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, field_validator, model_validator

ROOT = Path(__file__).resolve().parents[2]
RAW, PROC, OUT = ROOT / "data" / "raw", ROOT / "data" / "processed", ROOT / "benchmark"

Intent = Literal["value_lookup", "latest_value", "definition", "trend", "change",
                 "country_comparison", "ranking", "average", "summary", "unanswerable"]
QType = Literal["value_lookup", "latest_value", "trend", "change", "country_comparison",
                "multi_country_comparison", "ranking", "average", "definition", "ambiguous_indicator",
                "paraphrase", "missing_year", "missing_combination", "out_of_scope"]
Chart = Literal["none", "line", "multi_line", "bar", "hbar"]

# ---- shorthand indicator codes ----------------------------------------
RNEW, LIFE, GE = "EG.FEC.RNEW.ZS", "SP.DYN.LE00.IN", "GOV_WGI_GE_EST"
CO2, U5, NET, GDPG = "EN.GHG.CO2.MT.CE.AR5", "SH.DYN.MORT", "IT.NET.USER.ZS", "NY.GDP.MKTP.KD.ZG"
VA, FOREST, UNMET, LOW20 = "GOV_WGI_VA_EST", "AG.LND.PFLS.HA", "SP.UWT.TFRT", "SI.DST.FRST.20"
ELEC_RNEW = "EG.ELC.RNEW.ZS"
Q4 = ["PRT", "ESP", "FRA", "DEU"]

# (type, question, indicator, countries, start, end, intent, chart, difficulty, calc, extra, notes)
S = [
 ("value_lookup", "What was Portugal's renewable energy consumption in 2020?", RNEW, ["PRT"], 2020, 2020, "value_lookup", "none", "easy", "lookup", {}, ""),
 ("value_lookup", "What was life expectancy in Spain in 2015?", LIFE, ["ESP"], 2015, 2015, "value_lookup", "none", "easy", "lookup", {}, ""),
 ("value_lookup", "What was Germany's Government Effectiveness score in 2018?", GE, ["DEU"], 2018, 2018, "value_lookup", "none", "easy", "lookup", {}, ""),
 ("value_lookup", "What was the under-5 mortality rate in Brazil in 2000?", U5, ["BRA"], 2000, 2000, "value_lookup", "none", "easy", "lookup", {}, ""),
 ("value_lookup", "What share of the population in France used the Internet in 2010?", NET, ["FRA"], 2010, 2010, "value_lookup", "none", "easy", "lookup", {}, ""),

 ("latest_value", "What is the latest available figure for Portugal's CO2 emissions?", CO2, ["PRT"], None, None, "latest_value", "none", "easy", "latest", {}, ""),
 ("latest_value", "What is Portugal's most recent Government Effectiveness score?", GE, ["PRT"], None, None, "latest_value", "none", "easy", "latest", {}, ""),
 ("latest_value", "What is the most recent life expectancy for Germany?", LIFE, ["DEU"], None, None, "latest_value", "none", "easy", "latest", {}, ""),

 ("trend", "How has Portugal's life expectancy changed since 2000?", LIFE, ["PRT"], 2000, None, "trend", "line", "medium", "trend", {}, "end year open: latest available (2024)"),
 ("trend", "How has Portugal's renewable energy consumption evolved since 1990?", RNEW, ["PRT"], 1990, None, "trend", "line", "medium", "trend", {}, "series ends 2021"),
 ("trend", "Show the trend in Spain's GDP growth from 2000 to 2020.", GDPG, ["ESP"], 2000, 2020, "trend", "line", "medium", "trend", {}, "annual growth rate: volatile series"),
 ("trend", "How has under-5 mortality in Germany changed over time?", U5, ["DEU"], None, None, "trend", "line", "medium", "trend", {}, "no period given: full available series (1968-2024)"),

 ("change", "By how much did Portugal's renewable energy share change between 2010 and 2020?", RNEW, ["PRT"], 2010, 2020, "change", "bar", "medium", "change", {}, "must answer in percentage points, not %"),
 ("change", "What was the percentage change in Portugal's CO2 emissions between 2000 and 2020?", CO2, ["PRT"], 2000, 2020, "change", "bar", "medium", "change", {}, "unit is Mt CO2e: relative % change is the right measure"),
 ("change", "How much did Internet usage in Brazil increase from 2005 to 2020?", NET, ["BRA"], 2005, 2020, "change", "bar", "medium", "change", {}, "percentage points"),

 ("country_comparison", "Compare Portugal and Spain's CO2 emissions from 2010 to 2023.", CO2, ["PRT", "ESP"], 2010, 2023, "country_comparison", "multi_line", "medium", "compare", {}, "full coverage to 2024"),
 ("country_comparison", "Compare renewable energy consumption in Portugal and Spain from 2010 to 2023.", RNEW, ["PRT", "ESP"], 2010, 2023, "country_comparison", "multi_line", "hard", "compare", {}, "series ends 2021: must report 2022-2023 missing, not invent them"),
 ("country_comparison", "How does Portugal's Government Effectiveness compare with France's between 2000 and 2020?", GE, ["PRT", "FRA"], 2000, 2020, "country_comparison", "multi_line", "medium", "compare", {}, ""),
 ("country_comparison", "Is life expectancy higher in Portugal or Spain in 2020?", LIFE, ["PRT", "ESP"], 2020, 2020, "country_comparison", "bar", "easy", "compare", {}, "single year: bar chart"),

 ("multi_country_comparison", "Compare Portugal, Spain, France and Germany on life expectancy.", LIFE, Q4, None, None, "country_comparison", "multi_line", "medium", "compare", {}, "no period given: full common series"),
 ("multi_country_comparison", "Compare Portugal, Spain, France and Germany on Government Effectiveness from 2010 to 2024.", GE, Q4, 2010, 2024, "country_comparison", "multi_line", "medium", "compare", {}, ""),
 ("multi_country_comparison", "Compare under-5 mortality in Portugal, Spain, France and Germany in 2015.", U5, Q4, 2015, 2015, "country_comparison", "bar", "medium", "compare", {}, "single year: bar chart"),

 ("ranking", "Which countries have the highest renewable energy consumption?", RNEW, [], None, None, "ranking", "hbar", "medium", "rank", {"top_n": 10, "order": "desc", "year": 2021}, "no N or year given: default top 10 at latest year with broad coverage (2021)"),
 ("ranking", "Which 5 countries had the highest life expectancy in 2022?", LIFE, [], 2022, 2022, "ranking", "hbar", "easy", "rank", {"top_n": 5, "order": "desc", "year": 2022}, ""),
 ("ranking", "Which 5 countries had the lowest under-5 mortality in 2020?", U5, [], 2020, 2020, "ranking", "hbar", "medium", "rank", {"top_n": 5, "order": "asc", "year": 2020}, "ascending order: low is good. TIE at cut-off: 7 economies share 2.4 for places 2-8, so any 4 of them are a valid answer"),
 ("ranking", "Top 10 countries by Government Effectiveness in 2023.", GE, [], 2023, 2023, "ranking", "hbar", "easy", "rank", {"top_n": 10, "order": "desc", "year": 2023}, ""),

 ("average", "What was Portugal's average life expectancy between 2000 and 2020?", LIFE, ["PRT"], 2000, 2020, "average", "line", "medium", "avg", {}, ""),
 ("average", "What was Spain's average GDP growth between 2010 and 2019?", GDPG, ["ESP"], 2010, 2019, "average", "line", "medium", "avg", {}, ""),

 ("definition", "What does Government Effectiveness measure?", GE, [], None, None, "definition", "none", "easy", "definition", {}, "workbook has no definition text: needs WB source note (see docs)"),
 ("definition", "What does the renewable energy consumption indicator measure?", RNEW, [], None, None, "definition", "none", "easy", "definition", {}, "definition: renewables as % of TOTAL FINAL energy consumption (not electricity)"),
 ("definition", "What does Voice and Accountability capture?", VA, [], None, None, "definition", "none", "easy", "definition", {}, "workbook has no definition text: needs WB source note"),

 ("ambiguous_indicator", "How is Portugal doing on clean energy?", RNEW, ["PRT"], None, None, "summary", "line", "hard", "trend", {"alt": [ELEC_RNEW]}, "ambiguous: share of final energy (primary) vs renewable electricity share (acceptable)"),
 ("ambiguous_indicator", "Give me an overview of Portugal's government effectiveness.", GE, ["PRT"], None, None, "summary", "line", "medium", "trend", {}, ""),
 ("ambiguous_indicator", "How green is Spain's energy mix?", RNEW, ["ESP"], None, None, "summary", "line", "hard", "trend", {"alt": [ELEC_RNEW]}, "vague wording"),

 ("paraphrase", "How long do people live in Spain these days?", LIFE, ["ESP"], None, None, "latest_value", "none", "medium", "latest", {}, "paraphrase of life expectancy"),
 ("paraphrase", "What fraction of people were online in Brazil in 2015?", NET, ["BRA"], 2015, 2015, "value_lookup", "none", "medium", "lookup", {}, "paraphrase of Internet users"),
 ("paraphrase", "How many children under five died per 1,000 births in Germany in 2010?", U5, ["DEU"], 2010, 2010, "value_lookup", "none", "medium", "lookup", {}, "paraphrase of under-5 mortality"),
 ("paraphrase", "How much carbon dioxide did Germany emit in 2019?", CO2, ["DEU"], 2019, 2019, "value_lookup", "none", "medium", "lookup", {}, "paraphrase; must pick the CO2 (not total GHG) indicator"),

 ("missing_year", "What was Portugal's Government Effectiveness in 1970?", GE, ["PRT"], 1970, 1970, "value_lookup", "none", "medium", "missing", {}, "no observation; earliest available 1996"),
 ("missing_year", "What was Portugal's renewable energy consumption in 2023?", RNEW, ["PRT"], 2023, 2023, "value_lookup", "none", "medium", "missing", {}, "no observation; latest available 2021"),
 ("missing_year", "What share of income went to Portugal's poorest 20% in 2000?", LOW20, ["PRT"], 2000, 2000, "value_lookup", "none", "hard", "missing", {}, "series starts 2003"),

 ("missing_combination", "How much primary forest did Portugal lose in 2015?", FOREST, ["PRT"], 2015, 2015, "value_lookup", "none", "hard", "missing", {}, "indicator exists but Portugal has no data at all"),
 ("missing_combination", "What is Portugal's unmet need for contraception?", UNMET, ["PRT"], None, None, "latest_value", "none", "hard", "missing", {}, "indicator exists but Portugal has no data at all"),

 ("out_of_scope", "What was Portugal's stock market return in 2020?", None, ["PRT"], 2020, 2020, "unanswerable", "none", "hard", "none", {}, "no matching indicator in the portal: system must decline, not substitute"),
]


class Q(BaseModel):
    question_id: str
    question: str
    question_type: QType
    gold_indicator_code: str | None
    acceptable_indicator_codes: str  # '|'-separated alternatives
    gold_countries: str              # '|'-separated ISO3
    gold_start_year: int | None
    gold_end_year: int | None
    gold_intent: Intent
    expected_chart: Chart
    expected_answer: str             # JSON (draft values from raw data)
    difficulty: Literal["easy", "medium", "hard"]
    gold_verified: bool
    notes: str

    @field_validator("question")
    @classmethod
    def _q(cls, v: str) -> str:
        assert v.strip().endswith(("?", ".")), v
        return v

    @model_validator(mode="after")
    def _years(self):
        if self.gold_start_year and self.gold_end_year:
            assert self.gold_start_year <= self.gold_end_year
        return self


def series(obs: pd.DataFrame, code: str, iso: str) -> pd.Series:
    s = obs[(obs.indicator_code == code) & (obs.iso3 == iso)].set_index("year")["value"].sort_index()
    return s


def r(x) -> float:
    return round(float(x), 4)


def expected(calc, code, countries, start, end, extra, obs, cat) -> dict:
    if calc == "none":
        return {"answerable": False}
    if calc == "definition":
        return {"indicator_name": cat.loc[code, "indicator_name"], "definition_text": None}
    if calc == "rank":
        d = obs[(obs.indicator_code == code) & (obs.year == extra["year"])]
        # documented tie rule: order by value, then ISO3 (same rule as analytics.rank)
        d = d.assign(_s=d.value * (1 if extra["order"] == "asc" else -1)).sort_values(["_s", "iso3"])
        n = extra["top_n"]
        top, cut = d.head(n), d.iloc[n - 1].value
        tied = sorted(d[d.value == cut].iso3) if len(d) > n and d.iloc[n].value == cut else []
        return {"year": extra["year"], "order": extra["order"],
                "top": [{"iso3": a, "value": r(b)} for a, b in zip(top.iso3, top.value)],
                "tied_iso3_at_cutoff": tied}
    out = {}
    for iso in countries:
        s = series(obs, code, iso)
        if calc == "missing":
            hit = s.loc[start:end] if start else s
            out[iso] = {"available": bool(len(hit)) and start is not None,
                        "earliest_year": int(s.index.min()) if len(s) else None,
                        "latest_year": int(s.index.max()) if len(s) else None}
            continue
        lo, hi = (start or int(s.index.min())), (end or int(s.index.max()))
        w = s.loc[lo:hi]
        if calc == "lookup":
            out[iso] = {"year": start, "value": r(s[start])}
        elif calc == "latest":
            out[iso] = {"year": int(s.index.max()), "value": r(s.iloc[-1])}
        elif calc in ("trend", "compare"):
            exp_years = hi - lo + 1
            out[iso] = {"start_year": int(w.index.min()), "start_value": r(w.iloc[0]),
                        "end_year": int(w.index.max()), "end_value": r(w.iloc[-1]),
                        "n_obs": int(len(w)), "missing_years_in_request": exp_years - int(len(w))}
        elif calc == "change":
            a, b = s[start], s[end]
            out[iso] = {"start_value": r(a), "end_value": r(b), "abs_change": r(b - a),
                        "pct_change": r((b - a) / a * 100) if a else None,
                        "unit_is_percent": "%" in str(cat.loc[code, "unit"])}
        elif calc == "avg":
            out[iso] = {"mean": r(w.mean()), "n_obs": int(len(w)), "start_year": lo, "end_year": hi}
    if calc == "compare" and len(countries) == 2 and start == end and start:
        a, b = countries
        out["difference_first_minus_second"] = r(out[a]["value"] - out[b]["value"]) if "value" in out[a] else r(
            out[a]["end_value"] - out[b]["end_value"])
    return out


def main() -> None:
    obs = pd.read_parquet(RAW / "observations.parquet").dropna(subset=["value"])
    cat = pd.read_parquet(PROC / "indicator_catalog.parquet").set_index("indicator_code")
    isos = set(pd.read_parquet(RAW / "countries.parquet")["iso3"])

    rows = []
    for i, (qt, q, code, cs, a, b, intent, chart, diff, calc, extra, notes) in enumerate(S, 1):
        assert code is None or code in cat.index, code
        assert set(cs) <= isos, cs
        ans = expected(calc, code, cs, a, b, extra, obs, cat)
        rows.append(Q(
            question_id=f"Q{i:03d}", question=q, question_type=qt, gold_indicator_code=code,
            acceptable_indicator_codes="|".join(extra.get("alt", [])),
            gold_countries="|".join(cs), gold_start_year=a, gold_end_year=b, gold_intent=intent,
            expected_chart=chart, expected_answer=json.dumps(ans, ensure_ascii=False),
            difficulty=diff, gold_verified=False, notes=notes,
        ).model_dump())
    df = pd.DataFrame(rows)
    assert df.question_id.is_unique and df.question.is_unique

    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "questions.csv", index=False)
    print(f"{len(df)} questions -> {OUT.relative_to(ROOT)}/questions.csv")
    print(df.question_type.value_counts().to_string())
    print(df.difficulty.value_counts().to_dict(), "| verified:", int(df.gold_verified.sum()))


if __name__ == "__main__":
    main()
