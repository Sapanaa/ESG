# ESG-GPT

A retrieval-augmented question answering system for World Bank Sovereign ESG indicators.
Master's thesis project: *ESG-GPT: A Retrieval-Augmented Language Model for Interpreting and Exploring World Bank ESG Indicators*.

**Principle:** the numbers are retrieved and calculated by code. A language model only explains them and never calculates.
Every number in an answer is checked against the retrieved evidence.

## Data

World Bank Sovereign ESG Data Portal (https://esgdata.worldbank.org/data/download): 195 indicators, 214 economies, 1960 to 2025,
2,224,266 country-indicator-year rows, of which 1,157,065 have a value. The official ESG Framework classifies 78 indicators
(35 Environment, 26 Social, 17 Governance). The other 117 are kept and stay unclassified. Download date and file hash are
stored in `data/raw/fetch_log.json`.

## How a question is answered

1. **Parse**: rule-based parser extracts intent, countries, years and the indicator phrase.
2. **Resolve countries**: aliases and official names; ambiguous names return candidates.
3. **Find the indicator**: sentence-embedding retrieval over the 195 indicators, with abstention when nothing fits.
4. **Fetch the data**: DuckDB over Parquet; gaps are reported, never filled in.
5. **Calculate**: change, CAGR, rankings and comparisons are computed in code.
6. **Evidence package**: values, statistics, metadata, chart and missing-data status.
7. **Explain** (optional): a local LLM writes the answer from the evidence only.
8. **Check**: every number in the answer must appear in the evidence.

## Setup

Requires Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```
uv sync --group dev
uv run pytest
```

The LLM step (script 15) also needs [Ollama](https://ollama.com): `ollama serve` and `ollama pull qwen3:8b`.

## Scripts (run in this order)

| Script | What it does |
|---|---|
| `01-fetch-data.py` | Downloads the workbook, converts it to long format, removes exact duplicate rows, writes Parquet files to `data/raw/` |
| `02-audit-data.py` | Coverage, missingness and key checks |
| `03-build-indicator-catalog.py` | Joins the audit with the ESG Framework and extracts units |
| `04-build-benchmark.py` | Builds the 44-question benchmark with expected answers |
| `05-replay-benchmark.py` | Runs the gold fields through the deterministic code and compares with the expected answers |
| `06-smoke-test-llm.py` | Quick check of the local model, JSON output and grounding |
| `07-evaluate-parser.py` | Scores the rule-based parser |
| `08-build-parser-heldout.py` | Builds the held-out parser set |
| `09-build-retrieval-queries.py` | Builds the retrieval queries and the dev/test split |
| `10-evaluate-lexical-retrieval.py` | BM25 and TF-IDF on the dev split |
| `11-evaluate-embedding-retrieval.py` | Embedding retrieval on the dev split |
| `12-evaluate-hybrid-retrieval.py` | Hybrid fusion on the dev split |
| `13-run-retrieval-test.py` | One-shot frozen retrieval test (do not rerun and report as held-out) |
| `14-run-pipeline-no-llm.py` | Full pipeline up to the evidence package, no LLM |
| `15-run-pipeline-llm.py` | Full pipeline with a local LLM on the benchmark |

Run `08` before `07`. Scripts `10` and `11` must run before `12`. Results go to `results/`.

## Project layout

```
src/esg_gpt/     parser, retrieval, data access, analytics, charts, evidence, generation, grounding check
src/scripts/     the numbered scripts above
data/            raw and processed data, country alias tables
benchmark/       benchmark questions and retrieval/parser sets
results/         evaluation outputs
tests/           pytest suite
```

## Notes and limits

- Single-turn, English questions about country-level indicators.
- Series end years differ by indicator; the system says when a requested year does not exist.
- The workbook has no indicator definitions.
- Research prototype, not financial advice.

Data: World Bank