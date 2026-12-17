"""Central paths and constants (single source of truth)."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
ALIASES = ROOT / "data" / "aliases"
RESULTS = ROOT / "results"
BENCHMARK = ROOT / "benchmark"

OBSERVATIONS = RAW / "observations.parquet"
COUNTRIES = RAW / "countries.parquet"
INDICATOR_CATALOG = PROCESSED / "indicator_catalog.parquet"
FETCH_LOG = RAW / "fetch_log.json"

# Ranking: a year is "broad" if at least this share of economies has a value.
BROAD_COVERAGE_SHARE = 0.5
# Fuzzy country matching: minimum similarity (0-100) and minimum name length.
FUZZY_THRESHOLD = 92
FUZZY_MIN_LEN = 6

# ---- LLM (local, open-weight, via Ollama) ----------------------------------
OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen3:8b"   # small on purpose; see docs/progress.md 2.4b
LLM_TEMPERATURE = 0.0   # greedy-ish decoding for reproducibility
LLM_SEED = 42
LLM_NUM_CTX = 8192
LLM_TIMEOUT_S = 300

# ---- query parsing ---------------------------------------------------------
DEFAULT_TOP_N = 10  # ranking questions without an explicit N

# Retrieval policy v1 (documented in docs/build-log.md step 19): dense BGE-small over the full 195-indicator corpus,
# abstain when the top cosine score is below the threshold chosen on the DEV split (results/retrieval_test_results.json).
RETRIEVER_MODEL = "BAAI/bge-small-en-v1.5"
RETRIEVER_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
RETRIEVAL_ABSTAIN_THRESHOLD = 0.7166
N_ALTERNATIVES = 2

# Selection policy v2 (docs/build-log.md step 29): chosen on the DEV split only (script 18), fixed before the one-shot test.
SELECTION_STRATEGY = "mean"          # mean of the phrase and whole-sentence score vectors
SELECTION_ABSTAIN_THRESHOLD = 0.65   # top score below this -> no matching indicator
SELECTION_AMBIGUITY_MARGIN = 0.04    # top1 - top2 below this -> ambiguous: answer with the top choice and disclose alternatives
