"""15 - Full pipeline WITH a local LLM on the 44 benchmark questions (exploratory first run, one model, one prompt).

Per question it stores the chosen indicator, answerability, the answer, JSON validity, grounding classes,
timings, token counts and model digest. Lines are appended to results/pipeline_llm_<model>.jsonl as it goes
(re-running skips finished questions); the summary is printed and saved as results/pipeline_llm_<model>_summary.json.
Gold check (value questions only): the displayed gold value (same formatting as the evidence) must appear in the answer.
Run: uv run python src/scripts/15-run-pipeline-llm.py [model]
"""
import json
import sys

import pandas as pd

from esg_gpt import config
from esg_gpt.evidence.formatting import fmt
from esg_gpt.generation.grounding import NUM_RE
from esg_gpt.generation.llm import OllamaClient
from esg_gpt.generation.prompt import PROMPT_VERSION
from esg_gpt.pipeline import IndicatorSelectorV2, Pipeline

V2 = "--v2" in sys.argv
args = [a for a in sys.argv[1:] if not a.startswith("--")]
model = args[0] if args else config.DEFAULT_MODEL
tag = model.replace(":", "_")
out = config.RESULTS / (f"pipeline_llm_v2_{tag}.jsonl" if V2 else f"pipeline_llm_{tag}.jsonl")
q = pd.read_csv(config.BENCHMARK / "questions.csv", keep_default_na=False)
done = {json.loads(l)["question_id"] for l in out.read_text().splitlines()} if out.exists() else set()
pipe = (Pipeline(selector=IndicatorSelectorV2(), llm=OllamaClient(model=model), prompt_version="answer-v2") if V2
        else Pipeline(llm=OllamaClient(model=model)))


def gold_values(s: str) -> list[str]:
    try:
        d = json.loads(s)
        return [fmt(v["value"]) for v in d.values() if isinstance(v, dict) and "value" in v]
    except Exception:
        return []


for r in q.itertuples():
    if r.question_id in done:
        continue
    res = pipe.run(r.question)
    g = res.grounding
    nums = {n.replace(",", "") for n in NUM_RE.findall(res.answer or "")}
    gv = gold_values(r.expected_answer)
    rec = dict(question_id=r.question_id, selection=res.choice.status, margin=res.choice.margin, type=r.question_type, gold=r.gold_indicator_code, chosen=res.choice.code,
               status=res.package.answerability, answer=res.answer, error=res.error, json_valid=res.json_valid,
               numbers=g.numbers if g else None, rounded=g.rounded if g else None,
               ungrounded=g.ungrounded if g else None, strict_pass=g.strict_pass if g else None,
               lenient_pass=g.lenient_pass if g else None, gold_values=gv,
               gold_value_in_answer=all(v in nums for v in gv) if gv else None,
               timings=res.timings_s, llm=res.llm, prompt_version=pipe.prompt_version)
    with out.open("a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(r.question_id, rec["status"], "strict" if rec["strict_pass"] else f"UNGROUNDED {rec['ungrounded']} ROUNDED {rec['rounded']}",
          f"{res.timings_s.get('generate', 0):.1f}s", flush=True)

d = pd.DataFrame([json.loads(l) for l in out.read_text().splitlines()])
ok = d[d.error.isna()]
gv = d[d.gold_value_in_answer.notna() & (d.chosen == d.gold)]
summ = dict(model=model, prompt_version=("answer-v2" if V2 else PROMPT_VERSION), n=len(d), llm_errors=int(d.error.notna().sum()),
            json_valid=float(ok.json_valid.mean()), strict_grounding_pass=float(ok.strict_pass.mean()),
            lenient_grounding_pass=float(ok.lenient_pass.mean()),
            n_with_numbers=int((ok.numbers.apply(len) > 0).sum()),
            gold_value_in_answer_when_indicator_correct=[int(gv.gold_value_in_answer.sum()), len(gv)],
            median_generate_s=float(pd.Series([t["generate"] for t in d.timings if "generate" in t]).median()),
            status_counts=d.status.value_counts().to_dict())
(config.RESULTS / (f"pipeline_llm_v2_{tag}_summary.json" if V2 else f"pipeline_llm_{tag}_summary.json")).write_text(json.dumps(summ, indent=2))
print(json.dumps(summ, indent=2))
