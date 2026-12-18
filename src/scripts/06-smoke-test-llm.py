"""06 - Smoke test of the local LLM (Ollama) on tasks ESG-GPT will need.

Four small checks, all on real data from the deterministic layer:
  1. basic call works and returns metadata
  2. structured output: free-text question -> JSON that validates against a schema
  3. grounded explanation: the answer must only use numbers present in the evidence
  4. abstention: when the evidence says "no data", the model must not invent a number

Results (answers, timings, token counts, model digest) -> results/llm_smoke_test.json
Run:  uv run python src/scripts/06-smoke-test-llm.py [model]
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone

from pydantic import BaseModel, ValidationError

from esg_gpt import config
from esg_gpt.analytics.compare import compare
from esg_gpt.data.repository import ObservationRepository
from esg_gpt.generation.llm import OllamaClient

SYSTEM = ("You explain World Bank ESG data. Use ONLY the numbers in the evidence. Never invent, "
          "estimate or calculate new numbers. If the evidence has no data for the request, say so.")


class Parsed(BaseModel):
    intent: str
    countries: list[str]
    start_year: int | None
    end_year: int | None


def numbers_in(text: str) -> set[str]:
    return {n.rstrip(".") for n in re.findall(r"\d+(?:\.\d+)?", text)}


def main() -> None:
    model = sys.argv[1] if len(sys.argv) > 1 else config.DEFAULT_MODEL
    llm = OllamaClient(model=model)
    if not llm.is_up():
        sys.exit("Ollama server is not running: start it with `ollama serve`.")
    if model not in llm.installed_models():
        sys.exit(f"{model} is not installed yet: `ollama pull {model}`.")
    results: dict = {"model": model, "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                     "checks": {}}

    # 1. basic call
    r = llm.chat([{"role": "user", "content": "Reply with exactly one word: ready"}])
    results["checks"]["basic"] = {"ok": "ready" in r.text.lower(), "text": r.text.strip(),
                                  "latency_s": r.latency_s, "completion_tokens": r.completion_tokens,
                                  "digest": r.model_digest, "parameters": r.parameters}

    # 2. structured output
    q = "Compare renewable energy consumption in Portugal and Spain from 2010 to 2023."
    r = llm.chat([{"role": "system", "content": "Extract the query as JSON. intent is one of: value_lookup, "
                   "latest_value, definition, trend, change, country_comparison, ranking, average, summary."},
                  {"role": "user", "content": q}], schema=Parsed.model_json_schema())
    try:
        p = Parsed.model_validate_json(r.text)
        ok = (p.intent == "country_comparison" and sorted(p.countries) == ["Portugal", "Spain"]
              and (p.start_year, p.end_year) == (2010, 2023))
        results["checks"]["structured"] = {"ok": ok, "parsed": p.model_dump(), "latency_s": r.latency_s}
    except ValidationError as e:
        results["checks"]["structured"] = {"ok": False, "error": str(e)[:300], "raw": r.text[:300]}

    # 3. grounded explanation from real evidence
    repo = ObservationRepository()
    series = repo.get_series("EG.FEC.RNEW.ZS", ["PRT", "ESP"], 2010, 2021)
    comp = compare(series)
    evidence = {
        "indicator": series.indicator.name, "unit": series.indicator.unit,
        "period": "2010-2021",
        "countries": [{"country": e.country, "start": e.change.start.model_dump(), "end": e.change.end.model_dump(),
                       "change_in_percentage_points": round(e.change.pp_change, 1)} for e in comp.entries],
        "latest_common_year": comp.common_year,
        "difference_in_percentage_points": round(comp.difference_first_minus_second, 1),
        "source": "World Bank Sovereign ESG Data Portal",
    }
    r = llm.chat([{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": f"Question: {q}\nEvidence (JSON): {json.dumps(evidence)}\n"
                   "Write a 3-sentence answer."}])
    # numbers in the QUESTION may be repeated (e.g. to say 2022-2023 are unavailable); changed after the first run
    allowed = numbers_in(json.dumps(evidence)) | numbers_in(q)
    invented = sorted(n for n in numbers_in(r.text) - allowed)
    results["checks"]["grounded"] = {"ok": not invented, "invented_numbers": invented,
                                     "answer": r.text.strip(), "latency_s": r.latency_s,
                                     "completion_tokens": r.completion_tokens}

    # 4. abstention
    ev = {"indicator": "Government Effectiveness - Governance estimate", "country": "Portugal",
          "requested_year": 1970, "observation": None,
          "note": "No observation for 1970. Earliest available year is 1996."}
    r = llm.chat([{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": f"Question: What was Portugal's Government Effectiveness in 1970?\n"
                   f"Evidence (JSON): {json.dumps(ev)}\nAnswer in 2 sentences."}])
    bad = sorted(n for n in numbers_in(r.text) - numbers_in(json.dumps(ev)))
    results["checks"]["abstention"] = {"ok": not bad and "1996" in r.text, "invented_numbers": bad,
                                       "answer": r.text.strip(), "latency_s": r.latency_s}

    results["all_ok"] = all(c["ok"] for c in results["checks"].values())
    config.RESULTS.mkdir(exist_ok=True)
    (config.RESULTS / "llm_smoke_test.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(json.dumps({k: (v if k != "checks" else {n: {"ok": c["ok"], "latency_s": c.get("latency_s")}
                                                     for n, c in v.items()}) for k, v in results.items()}, indent=2))


if __name__ == "__main__":
    main()
