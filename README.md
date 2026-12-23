# ESG-GPT

A retrieval-augmented question answering system and data explorer for World Bank Sovereign ESG indicators.
Master's thesis project: *ESG-GPT: A Retrieval-Augmented Language Model for Interpreting and Exploring World Bank ESG Indicators*.

**Principle:** the numbers are retrieved and calculated by code. A language model only explains them and never calculates.
Every number in an answer is checked against the retrieved evidence.

## Data

World Bank Sovereign ESG Data Portal (https://esgdata.worldbank.org/data/download): 195 indicators, 214 economies, 1960 to 2025,
2,224,266 country-indicator-year rows, of which 1,157,065 have a value. The official ESG Framework classifies 78 indicators
(35 Environment, 26 Social, 17 Governance). The other 117 are kept and stay unclassified. Download date and file hash are
stored in `data/raw/fetch_log.json`.

## How a question is answered

1. **Parse**: a rule-based parser extracts intent, countries, years and the indicator phrase.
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

The LLM steps (scripts 15 and 16) also need [Ollama](https://ollama.com): `ollama serve` and `ollama pull qwen3:8b`.
The optional RAGAS script (20) needs `uv sync --group eval`.

## Web app

| Page | What it does |
|---|---|
| Home | Overview and a shortcut to any economy |
| Country profile | Indicators by pillar for any of the 214 economies: latest value, recent change, trend and rank |
| World map | Any indicator and year on a map, with a downloadable table |
| Ask | Plain-language questions with data, chart, status and an automatic check of every number |

```
uv run streamlit run Home.py
```

The "Explain with a local model" mode on the Ask page needs Ollama. A public deployment runs in evidence-only mode.
See `DEPLOY.md` for publishing on Hugging Face Spaces or Streamlit Community Cloud.

## Scripts (run in this order)

| Script | What it does |
|---|---|
| `01-fetch-data.py` | Downloads the workbook, converts it to long format, removes exact duplicate rows, writes Parquet files to `data/raw/` |
| `02-audit-data.py` | Coverage, missingness and key checks |
| `03-build-indicator-catalogue.py` | Joins the audit with the ESG Framework and extracts units |
| `04-build-benchmark.py` | Builds the 44-question benchmark with expected answers |
| `05-replay-benchmark.py` | Runs the gold fields through the deterministic code and compares with the expected answers |
| `06-smoke-test-llm.py` | Quick check of the local model, JSON output and grounding |
| `07-evaluate-parser.py` | Scores the rule-based parser |
| `08-build-parser-heldout.py` | Builds the held-out parser set |
| `09-build-retrieval-query.py` | Builds the retrieval queries and the dev/test split |
| `10-evaluate-lexical-retrieval.py` | BM25 and TF-IDF on the dev split |
| `11-evaluate-embedding-retrieval.py` | Embedding retrieval on the dev split |
| `12-evaluate-hybrid-retrieval.py` | Hybrid fusion on the dev split |
| `13-run-retrieval-test.py` | One-shot frozen retrieval test (do not rerun and report as held-out) |
| `14-run-pipeline-no-llm.py` | Full pipeline up to the evidence package, no LLM |
| `15-run-pipeline-llm.py` | Full pipeline with a local LLM on the benchmark |
| `16-run-baselines.py` | Runs baseline systems A, B0, B1 and B1m with the same local model |
| `17-score-systems.py` | Scores all systems against the benchmark gold with bootstrap confidence intervals |
| `18-selection-policy-dev.py` | Designs indicator-selection policy v2 on the dev retrieval split only |
| `19-run-selection-test.py` | One-shot frozen test of selection policy v2 (refuses a second run) |
| `20-ragas-eval.py` | Optional RAGAS faithfulness and answer-relevancy scores with a local judge model |
| `21-error-analysis.py` | Failure categories for the full system |
| `22-fetch-definitions.py` | Fetches indicator definitions from the public World Bank Indicators API |

Run `08` before `07`. Run `10` and `11` before `12`. Run `15` and `16` before `17`. Run `18` before `19`.
Results go to `results/`.

## Project layout

```
Home.py, pages/    web app (Streamlit multipage)
src/esg_gpt/       parser, retrieval, data access, analytics, charts, evidence, generation, grounding check, scoring
src/scripts/       the numbered scripts above
data/              raw and processed data, country alias tables
benchmark/         benchmark questions and retrieval, parser and selection sets
results/           evaluation outputs
tests/             pytest suite
```

## Notes and limits

- Single-turn, English questions about country-level indicators.
- Series end years differ by indicator; the system says when a requested year does not exist.
- The workbook has no indicator definitions. Script 22 fetches them from the World Bank API for the indicators it covers; they are not yet used by the pipeline.
- Scripts 13 and 19 are one-shot tests with lock files. Do not rerun them and report the new numbers as held-out.
- The language-model experiments use one model family (Qwen3), a 44-question author-written benchmark and a single run per model.
- Evaluation is rule-based. RAGAS (script 20) is a secondary, judge-based check, not a correctness measure.
- Research prototype, not financial advice.

Data: World Bank Sovereign ESG Data Portal. Follow the World Bank terms of use when redistributing.
