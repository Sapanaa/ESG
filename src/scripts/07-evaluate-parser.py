"""07 - Evaluate the rule-based query parser against a labelled question file.

Metrics: intent accuracy (+ confusion matrix), country-set accuracy, start/end-year accuracy,
ranking N/order accuracy. Questions whose gold intent is "unanswerable" are scored separately:
the parser cannot emit that label (it is decided by retrieval when no indicator matches), so they
are excluded from intent accuracy but still scored for countries and years.

Protocol: `benchmark/questions.csv` is the DEV set (the parser was tuned on it).
`benchmark/parser_heldout.csv` was written AFTER tuning and must be run once, without tuning.

Run:  uv run python src/scripts/07-evaluate-parser.py [path-to-csv] [output-name]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from esg_gpt import config
from esg_gpt.query.parser import QueryParser


def nn(v):
    return None if pd.isna(v) else int(v)


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else config.BENCHMARK / "questions.csv"
    name = sys.argv[2] if len(sys.argv) > 2 else "parser_eval_dev"
    qs = pd.read_csv(path)
    parser = QueryParser()
    rows = []
    for q in qs.itertuples():
        p = parser.parse(q.question)
        gold_c = {c for c in str(q.gold_countries).split("|") if c and c != "nan"}
        r = dict(question_id=q.question_id, question=q.question, gold_intent=q.gold_intent, pred_intent=p.intent,
                 intent_ok=p.intent == q.gold_intent, scored_intent=q.gold_intent != "unanswerable",
                 countries_ok=set(p.country_codes) == gold_c, gold_countries="|".join(sorted(gold_c)),
                 pred_countries="|".join(sorted(p.country_codes)),
                 start_ok=p.start_year == nn(q.gold_start_year), end_ok=p.end_year == nn(q.gold_end_year),
                 gold_years=f"{nn(q.gold_start_year)}-{nn(q.gold_end_year)}", pred_years=f"{p.start_year}-{p.end_year}",
                 indicator_phrase=p.indicator_phrase)
        if q.gold_intent == "ranking":
            exp = json.loads(q.expected_answer)
            r["rank_ok"] = (p.effective_top_n == len(exp["top"])) and (p.order == exp["order"])
        rows.append(r)
    df = pd.DataFrame(rows)
    sc = df[df.scored_intent]
    summary = {
        "file": str(path.name), "n_questions": len(df), "n_scored_for_intent": len(sc),
        "intent_accuracy": round(float(sc.intent_ok.mean()), 4),
        "country_accuracy": round(float(df.countries_ok.mean()), 4),
        "start_year_accuracy": round(float(df.start_ok.mean()), 4),
        "end_year_accuracy": round(float(df.end_ok.mean()), 4),
        "ranking_n_and_order_accuracy": round(float(df.rank_ok.dropna().mean()), 4) if "rank_ok" in df else None,
        "intent_errors": sc[~sc.intent_ok][["question_id", "gold_intent", "pred_intent"]].to_dict("records"),
        "country_errors": df[~df.countries_ok][["question_id", "gold_countries", "pred_countries"]].to_dict("records"),
        "year_errors": df[~(df.start_ok & df.end_ok)][["question_id", "gold_years", "pred_years"]].to_dict("records"),
        "confusion": pd.crosstab(sc.gold_intent, sc.pred_intent).to_dict(),
    }
    config.RESULTS.mkdir(exist_ok=True)
    df.to_csv(config.RESULTS / f"{name}.csv", index=False)
    (config.RESULTS / f"{name}_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "confusion"}, indent=2))


if __name__ == "__main__":
    main()
