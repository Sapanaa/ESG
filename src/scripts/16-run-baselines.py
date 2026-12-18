"""16 - Run baselines A, B0, B1, B1m (src/esg_gpt/baselines.py) on the 44 benchmark questions with one local model.

B0/B1 reuse the pipeline's own retrieval + Evidence Package builder, so only the prompt content differs.
Appends to results/system_<name>_<model>.jsonl (re-running skips finished questions).
Run: uv run python src/scripts/16-run-baselines.py [model] [systems, e.g. A,B0,B1,B1m; default A,B0,B1]
"""
import json
import sys

import pandas as pd

from esg_gpt import baselines as bl
from esg_gpt import config
from esg_gpt.generation.llm import OllamaClient
from esg_gpt.generation.prompt import RESPONSE_SCHEMA
from esg_gpt.pipeline import Pipeline

model = sys.argv[1] if len(sys.argv) > 1 else config.DEFAULT_MODEL
systems = (sys.argv[2] if len(sys.argv) > 2 else "A,B0,B1").split(",")
tag = model.replace(":", "_")
llm = OllamaClient(model=model)
pipe = Pipeline(llm=None)                       # retrieval + evidence only
q = pd.read_csv(config.BENCHMARK / "questions.csv", keep_default_na=False)
files = {s: config.RESULTS / f"system_{s}_{tag}.jsonl" for s in systems}
done = {s: ({json.loads(l)["question_id"] for l in f.read_text().splitlines()} if f.exists() else set())
        for s, f in files.items()}

for r in q.itertuples():
    res = None
    for s in systems:
        if r.question_id in done[s]:
            continue
        if s == "A":
            msgs = bl.messages_a(r.question)
        else:
            res = res or pipe.run(r.question)
            if s.startswith("B1m_"):
                g = set(bl.FIELD_GROUPS) if s == "B1m_all" else {s[4:]}
                msgs = bl.messages_b1m_plus(res.package, pipe.builder.repo, g)
            else:
                msgs = {"B0": bl.messages_b0, "B1": bl.messages_b1, "B1m": bl.messages_b1m}[s](res.package, pipe.builder.repo)
        err = ans = None
        valid = None
        try:
            out = llm.chat(msgs, schema=RESPONSE_SCHEMA)
            try:
                ans, valid = str(json.loads(out.text)["answer"]), True
            except (ValueError, KeyError, TypeError):
                ans, valid = out.text, False
        except Exception as e:
            err, out = f"{type(e).__name__}: {e}", None
        rec = dict(question_id=r.question_id, system=s, prompt_version=bl.VERSIONS[s], answer=ans, json_valid=valid,
                   error=err, chosen=res.choice.code if res else None,
                   latency_s=out.latency_s if out else None, prompt_tokens=out.prompt_tokens if out else None,
                   completion_tokens=out.completion_tokens if out else None, model=model)
        with files[s].open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(r.question_id, s, f"{rec['latency_s']}s", rec["prompt_tokens"], flush=True)
print("done")
