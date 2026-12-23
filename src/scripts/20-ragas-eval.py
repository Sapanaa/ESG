"""20 - SECONDARY evaluation with RAGAS (LLM-judged faithfulness and answer relevancy) on saved pipeline answers.

This does NOT replace the deterministic scores (grounding check, numeric correctness, abstention counts); it adds
two citable judge metrics for the quality of the written explanation. Limits to state in the thesis:
  * the judge is a small local model (default qwen3:8b via Ollama), the same family as the systems being judged;
  * RAGAS cannot verify exact numbers, so it is a complement, not a correctness measure;
  * scores are only as trustworthy as the judge: spot-check by hand (use --n and read results/ragas_*.csv).

What it scores: for each row of a saved results/pipeline_llm*.jsonl file (system B, the full pipeline), the retrieved
context is REBUILT deterministically (same parser, selector and evidence builder, no LLM call), then
  * Faithfulness      = share of claims in the answer supported by that evidence context;
  * AnswerRelevancy   = how well the answer addresses the question (judge + sentence embeddings, BGE-small as in retrieval).

Requires: `uv sync --group eval`, and `ollama serve` with the judge model pulled.
Run: uv run python src/scripts/20-ragas-eval.py [results/pipeline_llm_v2_qwen3_8b.jsonl] [--judge qwen3:8b] [--n 10]
Output: results/ragas_<file stem>__<judge>.csv (resumable) and a printed + saved summary (.json).
"""
import argparse
import asyncio
import json
import warnings
from pathlib import Path

import pandas as pd

from esg_gpt import config
from esg_gpt.pipeline import IndicatorSelector, IndicatorSelectorV2, Pipeline

warnings.filterwarnings("ignore", category=DeprecationWarning)

ap = argparse.ArgumentParser()
ap.add_argument("results", nargs="?", default=str(config.RESULTS / "pipeline_llm_v2_qwen3_8b.jsonl"))
ap.add_argument("--judge", default="qwen3:8b", help="Ollama model used as the judge")
ap.add_argument("--n", type=int, default=0, help="score only the first N rows (0 = all)")
args = ap.parse_args()

src = Path(args.results)
rows = [json.loads(line) for line in src.read_text().splitlines()]
if args.n:
    rows = rows[: args.n]
tag = args.judge.replace(":", "_")
out = config.RESULTS / f"ragas_{src.stem}__{tag}.csv"
if out.exists():  # rows that failed in the judge are retried; finished rows are kept
    prev = pd.read_csv(out)
    prev[prev.error.isna()].to_csv(out, index=False)
    done = set(prev[prev.error.isna()].question_id)
else:
    done = set()

questions = pd.read_csv(config.BENCHMARK / "questions.csv", keep_default_na=False).set_index("question_id").question
v2 = any(r.get("prompt_version") == "answer-v2" for r in rows)
pipe = Pipeline(selector=IndicatorSelectorV2() if v2 else IndicatorSelector(), llm=None)   # context only, no generation


def context_of(question: str) -> str:
    pkg = pipe.run(question).package
    return json.dumps(pkg.llm_view(max_observations=40), separators=(",", ":"), ensure_ascii=False)


async def main() -> None:
    from openai import AsyncOpenAI
    from ragas.embeddings import HuggingFaceEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import AnswerRelevancy, Faithfulness

    client = AsyncOpenAI(base_url=f"{config.OLLAMA_URL}/v1", api_key="ollama", timeout=config.LLM_TIMEOUT_S)
    llm = llm_factory(args.judge, provider="openai", client=client, max_tokens=8192)
    emb = HuggingFaceEmbeddings(model=config.RETRIEVER_MODEL)
    faith, rel = Faithfulness(llm=llm), AnswerRelevancy(llm=llm, embeddings=emb)

    for r in rows:
        qid = r["question_id"]
        if qid in done or not r.get("answer"):
            continue
        q = questions[qid]
        rec = dict(question_id=qid, type=r["type"], status=r["status"], faithfulness=None, answer_relevancy=None, error=None)
        try:
            ctx = context_of(q)
            rec["faithfulness"] = (await faith.ascore(user_input=q, response=r["answer"], retrieved_contexts=[ctx])).value
            rec["answer_relevancy"] = (await rel.ascore(user_input=q, response=r["answer"])).value
        except Exception as e:  # recorded, never hidden: judge failures must not look like low scores
            rec["error"] = f"{type(e).__name__}: {e}"[:300]
        pd.DataFrame([rec]).to_csv(out, mode="a", header=not out.exists(), index=False)
        print(qid, rec["type"], rec["faithfulness"], rec["answer_relevancy"], rec["error"] or "", flush=True)


asyncio.run(main())

d = pd.read_csv(out)
ok = d[d.error.isna()]
summ = dict(source=str(src.name), judge=args.judge, n=len(d), judge_errors=int(d.error.notna().sum()),
            faithfulness_mean=float(ok.faithfulness.mean()), answer_relevancy_mean=float(ok.answer_relevancy.mean()),
            by_type=ok.groupby("type")[["faithfulness", "answer_relevancy"]].mean().round(3).to_dict("index"))
(config.RESULTS / f"ragas_{src.stem}__{tag}_summary.json").write_text(json.dumps(summ, indent=2))
print(json.dumps(summ, indent=2))
