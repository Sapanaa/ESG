"""08 - Write the held-out parser test set (benchmark/parser_heldout.csv).

Written AFTER the parser was tuned on benchmark/questions.csv. Labels are for the INTENDED reading
of each question, including phrasings and typos the parser is not expected to handle (they measure
its limits). Run the evaluation once; do not tune against it. If the parser is changed after reading
these results, this set becomes a dev set and a new held-out set must be written.

Row: (question, intent, countries '|', start, end, top_n, order)
"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
N = None
R = [
 ("What is the life expectancy in Japan in 2019?", "value_lookup", "JPN", 2019, 2019, N, N),
 ("Tell me Italy's CO2 emissions for 2005.", "value_lookup", "ITA", 2005, 2005, N, N),
 ("How did Brazil's Internet usage develop between 2000 and 2015?", "trend", "BRA", 2000, 2015, N, N),
 ("What is the current renewable energy share in Norway?", "latest_value", "NOR", N, N, N, N),
 ("Latest government effectiveness score for Canada", "latest_value", "CAN", N, N, N, N),
 ("How much did life expectancy in India go up from 1990 to 2020?", "change", "IND", 1990, 2020, N, N),
 ("Did Mexico's CO2 emissions fall between 2000 and 2020?", "change", "MEX", 2000, 2020, N, N),
 ("Compare the UK and the US on Internet usage.", "country_comparison", "GBR|USA", N, N, N, N),
 ("Which is higher in 2018, Germany's or France's government effectiveness?", "country_comparison", "DEU|FRA", 2018, 2018, N, N),
 ("Italy versus Greece life expectancy since 2000", "country_comparison", "ITA|GRC", 2000, N, N, N),
 ("Top three countries for life expectancy in 2021", "ranking", "", 2021, 2021, 3, "desc"),
 ("Which countries had the lowest CO2 emissions in 2019?", "ranking", "", 2019, 2019, 10, "asc"),
 ("Rank the ten countries with the highest Internet usage in 2020.", "ranking", "", 2020, 2020, 10, "desc"),
 ("How does Portugal rank in renewable energy consumption in 2020?", "ranking", "PRT", 2020, 2020, 10, "desc"),
 ("What was the average fertility rate in Spain from 1990 to 2010?", "average", "ESP", 1990, 2010, N, N),
 ("On average, how many hospital beds did Portugal have between 2000 and 2015?", "average", "PRT", 2000, 2015, N, N),
 ("What does the Control of Corruption indicator mean?", "definition", "", N, N, N, N),
 ("Can you define school enrollment rate?", "definition", "", N, N, N, N),
 ("Explain what Voice and Accountability means.", "definition", "", N, N, N, N),
 ("How is Spain performing on education?", "summary", "ESP", N, N, N, N),
 ("Give me an overview of Norway's emissions.", "summary", "NOR", N, N, N, N),
 ("How has child mortality in Nigeria changed since 1990?", "trend", "NGA", 1990, N, N, N),
 ("Show me Poland's GDP growth from 2010 until 2020", "trend", "POL", 2010, 2020, N, N),
 ("Poland's life expectancy over time", "trend", "POL", N, N, N, N),
 ("What was Chile's under-5 mortality in the year 2010?", "value_lookup", "CHL", 2010, 2010, N, N),
 ("Under-5 mortality in Chile, 2010", "value_lookup", "CHL", 2010, 2010, N, N),
 ("Compare Portugal, Spain and Italy renewable energy consumption up to 2018", "country_comparison", "PRT|ESP|ITA", N, 2018, N, N),
 ("What was Egypt's life expectancy in 1985?", "value_lookup", "EGY", 1985, 1985, N, N),
 ("How do Turkey and Korea compare on life expectancy?", "country_comparison", "TUR", N, N, N, N),
 ("Compare Europe and Portugal on CO2 emissions", "country_comparison", "PRT", N, N, N, N),
 ("What is Portugual's life expectancy?", "latest_value", "PRT", N, N, N, N),
 ("By how many points did Portugal's Government Effectiveness change between 1996 and 2024?", "change", "PRT", 1996, 2024, N, N),
 ("Percentage change in Italy's population aged 65 and above from 2000 to 2020", "change", "ITA", 2000, 2020, N, N),
 ("Is Portugal's life expectancy improving?", "trend", "PRT", N, N, N, N),
 ("Which countries have the highest government effectiveness?", "ranking", "", N, N, 10, "desc"),
 ("Lowest 5 countries in labor force participation in 2015", "ranking", "", 2015, 2015, 5, "asc"),
 ("Biggest emitters of CO2 in 2020", "ranking", "", 2020, 2020, 10, "desc"),
 ("What was the share of renewable energy in Sweden's consumption in 2012?", "value_lookup", "SWE", 2012, 2012, N, N),
 ("Population over 65 in Japan since 1980", "trend", "JPN", 1980, N, N, N),
 ("How much has Spain's Internet usage grown since 2000?", "change", "ESP", 2000, N, N, N),
 ("What is the average life expectancy worldwide?", "average", "", N, N, N, N),
 ("Compare life expectancy between Portugal and Spain in 1990 and 2020", "country_comparison", "PRT|ESP", 1990, 2020, N, N),
 ("Which of Germany and France has lower under-5 mortality?", "country_comparison", "DEU|FRA", N, N, N, N),
 ("What is Germany's GDP growth rate now?", "latest_value", "DEU", N, N, N, N),
 ("Does Portugal have more renewable energy than Spain?", "country_comparison", "PRT|ESP", N, N, N, N),
]
rows = []
for i, (q, intent, c, a, b, n, o) in enumerate(R, 1):
    rows.append(dict(question_id=f"H{i:03d}", question=q, gold_intent=intent, gold_countries=c,
                     gold_start_year=a, gold_end_year=b,
                     expected_answer=json.dumps({"order": o, "top": [{}] * n} if intent == "ranking" else {})))
df = pd.DataFrame(rows)
assert df.question.is_unique
(ROOT / "benchmark").mkdir(exist_ok=True)
df.to_csv(ROOT / "benchmark" / "parser_heldout.csv", index=False)
print(len(df), "held-out questions;", df.gold_intent.value_counts().to_dict())
