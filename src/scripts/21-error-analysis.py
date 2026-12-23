"""21 - Error taxonomy for the full system: why do answers fail strict correctness?

Reads the per-question scores (script 17) and the saved pipeline records, and puts every strictly incorrect answer of
systems B and Bv2 into ONE category, checked in this order:
  llm_or_json_error   the model call failed or the JSON was invalid
  wrong_indicator     the indicator chosen by retrieval is neither the gold nor an accepted alternative
  fabricated_number   a number not supported by the evidence (strict) is in the answer
  missed_refusal      an abstain-type question (missing year/combination, out of scope, no definition) was answered
  wrong_refusal       an answerable question was refused
  incomplete_or_other the right indicator and no invented number, but required values/years are missing from the answer
Rules are mechanical, so they are repeatable; the categories describe symptoms, not root causes, and a hand check of the
listed rows is still advised before quoting percentages. Gold is the repository gold in benchmark/questions.csv.
Outputs: results/error_analysis_<model>.csv (one row per failed answer) and results/error_analysis_summary.json
Run: uv run python src/scripts/21-error-analysis.py
"""
import json

import pandas as pd

from esg_gpt import config

MODELS = ["qwen3:4b", "qwen3:8b"]
SYSTEMS = {"B": "pipeline_llm_{tag}.jsonl", "Bv2": "pipeline_llm_v2_{tag}.jsonl"}
questions = pd.read_csv(config.BENCHMARK / "questions.csv", keep_default_na=False).set_index("question_id")


def accepted(qid: str) -> set[str]:
    r = questions.loc[qid]
    alt = [c.strip() for c in str(r.acceptable_indicator_codes).replace(";", ",").replace("|", ",").split(",") if c.strip()]
    return {c for c in [r.gold_indicator_code, *alt] if c}


def category(row: pd.Series, rec: dict) -> str:
    if row.get("error") not in (None, "") and not pd.isna(row.get("error")) or row.get("json_valid") is False:
        return "llm_or_json_error"
    chosen, gold_ok = rec.get("chosen"), accepted(row.question_id)
    if gold_ok and chosen not in gold_ok:
        return "wrong_indicator"
    if bool(row.unsupported_strict):
        return "fabricated_number"
    if row.kind == "abstain" and not bool(row.refusal_wording):
        return "missed_refusal"
    if row.kind != "abstain" and bool(row.refusal_wording):
        return "wrong_refusal"
    return "incomplete_or_other"


summary: dict = {}
for model in MODELS:
    tag = model.replace(":", "_")
    path = config.RESULTS / f"system_scores_{tag}.csv"
    if not path.exists():
        print("skip", model, "- no", path.name)
        continue
    scores = pd.read_csv(path)
    out = []
    for system, pattern in SYSTEMS.items():
        f = config.RESULTS / pattern.format(tag=tag)
        if not f.exists():
            continue
        recs = {r["question_id"]: r for r in map(json.loads, f.read_text().splitlines())}
        s = scores[scores.system == system]
        failed = s[~s.correct_strict.astype(bool)]
        for row in failed.itertuples(index=False):
            row = pd.Series(row._asdict())
            out.append(dict(system=system, question_id=row.question_id, type=row["type"], category=category(row, recs.get(row.question_id, {})),
                            chosen=recs.get(row.question_id, {}).get("chosen"), gold=questions.loc[row.question_id].gold_indicator_code,
                            answer=str(row.get("answer"))[:300]))
        summary.setdefault(model, {})[system] = dict(
            n=len(s), n_failed=len(failed),
            categories=pd.Series([o["category"] for o in out if o["system"] == system]).value_counts().to_dict())
    pd.DataFrame(out).to_csv(config.RESULTS / f"error_analysis_{tag}.csv", index=False)

(config.RESULTS / "error_analysis_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
