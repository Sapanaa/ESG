"""17 - Score all systems (A, B0, B1, B) on the 44 benchmark questions against gold, with bootstrap CIs.

Inputs: results/system_{A,B0,B1}_<model>.jsonl (script 16) and results/pipeline_llm_<model>.jsonl (script 15 = system B).
Scoring rules: src/esg_gpt/evaluation/scoring.py. Unsupported numbers are measured against the Evidence Package built with the
GOLD indicator (so a wrong-indicator answer shows up as unsupported). Gold is unverified (gold_verified=False).
Outputs: results/system_scores_<model>.csv (per question x system) and results/system_summary_<model>.json
Run: uv run python src/scripts/17-score-systems.py [model]
"""
import json
import sys

import numpy as np
import pandas as pd

from esg_gpt import config
from esg_gpt.evaluation.scoring import REFUSAL_RE, expected_from_gold, score_answer
from esg_gpt.evidence.builder import EvidenceBuilder
from esg_gpt.generation.grounding import NUM_RE, check_answer
from esg_gpt.query.parser import QueryParser

model = sys.argv[1] if len(sys.argv) > 1 else config.DEFAULT_MODEL
tag = model.replace(":", "_")
GROUP = {"value_lookup": "values", "latest_value": "values", "paraphrase": "values",
         "trend": "analytic", "change": "analytic", "average": "analytic", "country_comparison": "analytic",
         "multi_country_comparison": "analytic", "ambiguous_indicator": "analytic", "ranking": "ranking",
         "missing_year": "abstain", "missing_combination": "abstain", "out_of_scope": "abstain", "definition": "abstain"}
N_BOOT, SEED = 2000, 42

q = pd.read_csv(config.BENCHMARK / "questions.csv", keep_default_na=False)
parser, builder = QueryParser(), EvidenceBuilder()
countries = builder.repo._countries
files = {"A": f"system_A_{tag}.jsonl", "B0": f"system_B0_{tag}.jsonl", "B1": f"system_B1_{tag}.jsonl", "B1m": f"system_B1m_{tag}.jsonl",
         **{f"B1m_{f}": f"system_B1m_{f}_{tag}.jsonl" for f in ("status", "coverage", "notes", "indicator", "all")},
         "B": f"pipeline_llm_{tag}.jsonl", "Bv2": f"pipeline_llm_v2_{tag}.jsonl"}
answers = {s: {json.loads(l)["question_id"]: json.loads(l) for l in (config.RESULTS / f).read_text().splitlines()}
           for s, f in files.items() if (config.RESULTS / f).exists()}

rows = []
for r in q.itertuples():
    exp = expected_from_gold(r, countries)
    gold_pkg = builder.build(parser.parse(r.question), r.gold_indicator_code or None)
    qnums = {n.replace(",", "") for n in NUM_RE.findall(r.question)}
    for s, d in answers.items():
        a = d.get(r.question_id)
        if a is None:
            continue
        text = a.get("answer") or ""
        g = check_answer(text, gold_pkg)
        uns_l = [t for t in g.ungrounded if t.replace(",", "") not in qnums]
        uns_s = [t for t in g.ungrounded + g.rounded if t.replace(",", "") not in qnums]
        sc = score_answer(text, exp, uns_l)
        rows.append(dict(question_id=r.question_id, type=r.question_type, group=GROUP[r.question_type], system=s,
                         kind=sc.kind, correct_strict=sc.correct_strict, correct_lenient=sc.correct_lenient,
                         recall=sc.recall, years_named=sc.years_named, refusal_wording=bool(REFUSAL_RE.search(text)),
                         unsupported_strict=len(uns_s) > 0, unsupported_lenient=len(uns_l) > 0,
                         n_unsupported=len(uns_l), error=a.get("error"), json_valid=a.get("json_valid"), answer=text))
df = pd.DataFrame(rows)
df.to_csv(config.RESULTS / f"system_scores_{tag}.csv", index=False)

rng = np.random.default_rng(SEED)
qids = sorted(df.question_id.unique())
idx = rng.integers(0, len(qids), size=(N_BOOT, len(qids)))


def vec(system: str, col: str) -> np.ndarray:
    s = df[df.system == system].set_index("question_id")[col].reindex(qids)
    return s.astype(float).to_numpy()


def ci(x: np.ndarray) -> list:
    m = np.nanmean(x[idx], axis=1)
    return [round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)]


summ: dict = {"model": model, "n_questions": len(qids), "bootstrap": {"resamples": N_BOOT, "seed": SEED}, "systems": {}, "paired_vs_B": {}}
for s in answers:
    d = df[df.system == s]
    ent = {"answer_correct_strict": [round(float(d.correct_strict.mean()), 3), ci(vec(s, "correct_strict"))],
           "answer_correct_lenient": [round(float(d.correct_lenient.mean()), 3), ci(vec(s, "correct_lenient"))],
           "answers_with_unsupported_number_strict": round(float(d.unsupported_strict.mean()), 3),
           "answers_with_unsupported_number_lenient": round(float(d.unsupported_lenient.mean()), 3),
           "mean_fact_recall_value_questions": round(float(d.recall.mean()), 3),
           "refusal_wording_on_answerable": int(((d.kind != "abstain") & d.refusal_wording).sum()),
           "llm_errors": int(d.error.notna().sum()), "json_invalid": int((d.json_valid == False).sum()),  # noqa: E712
           "by_group_lenient": {g: [round(float(x.correct_lenient.mean()), 3), len(x)] for g, x in d.groupby("group")}}
    summ["systems"][s] = ent
    ent["abstain_answers_with_unsupported_number"] = int(((d.kind == "abstain") & d.unsupported_lenient).sum())
    ent["years_named_non_abstain"] = f"{int((d[d.kind != 'abstain'].years_named == True).sum())}/{int(d[d.kind != 'abstain'].years_named.isin([True, False]).sum())}"  # noqa: E712
    if s.startswith("B1m_") and "B1m" in answers:
        for col in ("correct_lenient",):
            diff = vec(s, col) - vec("B1m", col)
            summ.setdefault("paired_vs_B1m", {})[f"{s} minus B1m ({col})"] = [round(float(np.nanmean(diff)), 3), ci(diff)]
    if s != "B" and "B" in answers:
        for col in ("correct_lenient", "correct_strict"):
            diff = vec("B", col) - vec(s, col)
            summ["paired_vs_B"][f"B minus {s} ({col})"] = [round(float(np.nanmean(diff)), 3), ci(diff)]
(config.RESULTS / f"system_summary_{tag}.json").write_text(json.dumps(summ, indent=2))

print(f"model {model}, n={len(qids)} questions (gold unverified)\n")
print(f"{'sys':4} {'correct lenient [95% CI]':28} {'strict':8} {'unsupp-num answers (strict/lenient)':38} {'by group (lenient)'}")
for s, e in summ["systems"].items():
    cl = e["answer_correct_lenient"]
    print(f"{s:4} {cl[0]:.3f} {cl[1]}   {e['answer_correct_strict'][0]:.3f}    "
          f"{e['answers_with_unsupported_number_strict']:.3f} / {e['answers_with_unsupported_number_lenient']:.3f}"
          f"{'':20} {e['by_group_lenient']}")
print("\nabstain-type answers containing an invented number:", {k: v["abstain_answers_with_unsupported_number"] for k, v in summ["systems"].items()})
print("paired differences vs B1m:", summ.get("paired_vs_B1m"))
print("\npaired differences (B minus other), mean and 95% CI:")
for k, v in summ["paired_vs_B"].items():
    print(f"  {k:42} {v[0]:+.3f} {v[1]}")
