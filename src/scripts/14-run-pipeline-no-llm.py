"""14 - Run parser -> retriever (+abstention) -> Evidence Package on the 44 benchmark questions, WITHOUT an LLM.

First end-to-end measurement of error propagation (parser indicator_phrase -> retriever). Exploratory: the
benchmark is not a frozen test set and the retrieval policy was not tuned here. Output: results/pipeline_no_llm.csv
Run: uv run python src/scripts/14-run-pipeline-no-llm.py
"""
import pandas as pd

from esg_gpt import config
import sys
from esg_gpt.pipeline import IndicatorSelectorV2, Pipeline

q = pd.read_csv(config.BENCHMARK / "questions.csv", keep_default_na=False)
V2 = "--v2" in sys.argv
pipe = Pipeline(selector=IndicatorSelectorV2()) if V2 else Pipeline()
rows = []
for r in q.itertuples():
    res = pipe.run(r.question)
    ok = {r.gold_indicator_code} | {c for c in str(r.acceptable_indicator_codes).split("|") if c}
    gold = r.gold_indicator_code
    rows.append(dict(question_id=r.question_id, type=r.question_type, gold=gold, chosen=res.choice.code,
                     score=res.choice.score, phrase=res.choice.query_used,
                     indicator_ok=res.choice.code in ok if gold else res.choice.code is None,
                     status=res.package.answerability, sel=res.choice.status, margin=res.choice.margin, intent_ok=res.package.intent == r.gold_intent,
                     chart=res.package.visualization.chart_type, gold_chart=r.expected_chart))
d = pd.DataFrame(rows)
d.to_csv(config.RESULTS / ("pipeline_no_llm_v2.csv" if V2 else "pipeline_no_llm.csv"), index=False)
pd.set_option("display.width", 220, "display.max_colwidth", 50)
print(f"n={len(d)}  indicator correct {d.indicator_ok.mean():.3f}  intent correct {d.intent_ok.mean():.3f}  "
      f"chart match {(d.chart == d.gold_chart).mean():.3f}")
print(d.status.value_counts().to_string())
print('selection status:', d.sel.value_counts().to_dict())
print(d[~d.indicator_ok][["question_id", "gold", "chosen", "score", "phrase"]].to_string(index=False))
