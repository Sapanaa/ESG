"""12 - Evaluate hybrid (fused) retrievers on the DEV split only.

Components are FIXED from the earlier dev winners (not re-searched): best BM25, best char-n-gram TF-IDF,
and two dense models (BGE-small with query prefix, MiniLM), all without metadata in the document.
Grid: 3 lexical+dense pairs x 6 fusion settings + 2 three-way fusions = 20 configurations.
Fusion settings: RRF with k=60 (lexical weight 1.0 or 0.5, dense = 1), RRF with k=10, and weighted score
fusion with dense weight 0.5 / 0.7 / 0.85 (lexical weight = 1 - dense).
Selection criterion as before: strict MRR (core queries, core corpus), ties by Top-1, then grid order.
The winner is also compared query by query with the best SINGLE retriever (fixed / broken).
The frozen TEST split is not read here.

Outputs (results/): retrieval_hybrid_dev_grid.csv, retrieval_hybrid_dev_best.json,
retrieval_hybrid_dev_errors.csv

Run:  uv run python src/scripts/12-evaluate-hybrid-retrieval.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from esg_gpt import config
from esg_gpt.retrieval import evaluate as ev
from esg_gpt.retrieval.documents import load_documents
from esg_gpt.retrieval.embedding import EmbeddingRetriever
from esg_gpt.retrieval.hybrid import HybridRetriever
from esg_gpt.retrieval.lexical import BM25Retriever, TfidfCharRetriever

BGE = "BAAI/bge-small-en-v1.5"
BGE_PREFIX = "Represent this sentence for searching relevant passages: "
MINI = "sentence-transformers/all-MiniLM-L6-v2"

# (method, rrf k, value): for rrf value = lexical weight (dense weight 1); for score value = dense weight
SETTINGS = [("rrf", 60, 1.0), ("rrf", 60, 0.5), ("rrf", 10, 1.0),
            ("score", 0, 0.5), ("score", 0, 0.7), ("score", 0, 0.85)]
PAIRS = [("bm25", "bge"), ("tfidf", "bge"), ("bm25", "mini")]


def components(docs, lex_best):
    bm = json.loads(lex_best["bm25"]["params"])
    tf = json.loads(lex_best["tfidf"]["params"])
    tf["ngram"] = tuple(tf["ngram"])
    return {"bm25": BM25Retriever(docs, **bm), "tfidf": TfidfCharRetriever(docs, **tf),
            "bge": EmbeddingRetriever(docs, BGE, include_meta=False, query_prefix=BGE_PREFIX),
            "mini": EmbeddingRetriever(docs, MINI, include_meta=False)}


def grid_specs():
    """(parts, weights, method, k) in a fixed grid order."""
    for lex, dense in PAIRS:
        for method, k, v in SETTINGS:
            weights = [v, 1.0] if method == "rrf" else [1 - v, v]
            yield (lex, dense), weights, method, k
    yield ("bm25", "tfidf", "bge"), [1, 1, 1], "rrf", 60
    yield ("bm25", "tfidf", "bge"), [0.5, 0.5, 1], "rrf", 60


def hybrid(comp, spec):
    parts, weights, method, k = spec
    return HybridRetriever([comp[p] for p in parts], weights, method, k)


def top1_hits(r, df):
    out = []
    for q, g, a in zip(df["query"], df.gold_indicator_code, df.acceptable_codes):
        out.append(r.search(q, 1)[0].code in ({g} | {x for x in a.split("|") if x}))
    return np.array(out)


def main() -> None:
    lex_best = json.loads((config.RESULTS / "retrieval_lexical_dev_best.json").read_text())
    q = pd.read_csv(config.BENCHMARK / "retrieval_queries.csv", keep_default_na=False)
    dev = q[q.split == "dev"]                      # TEST IS NEVER READ HERE
    core_q, ext_q, nm_q = (dev[dev.scope == s] for s in ("core", "extended", "no_match"))
    cc = components(load_documents("core"), lex_best)
    cf = components(load_documents("full"), lex_best)

    rows, built = [], {}
    for spec in grid_specs():
        rc, rf = hybrid(cc, spec), hybrid(cf, spec)
        built[rf.name] = (rc, rf)
        rows.append(dict(config=rf.name, **ev.summarize(rc, rf, core_q, ext_q, nm_q)))
    metric_keys = ("core_in_core_top1", "core_in_core_top3", "core_in_core_mrr", "core_in_full_mrr",
                   "ext_in_full_mrr", "abstention_auroc")
    refs = {k: ev.summarize(cc[k], cf[k], core_q, ext_q, nm_q) for k in ("bge", "mini", "bm25", "tfidf")}

    grid = pd.DataFrame(rows)
    config.RESULTS.mkdir(exist_ok=True)
    grid.to_csv(config.RESULTS / "retrieval_hybrid_dev_grid.csv", index=False)

    g = grid.reset_index()
    top = g.sort_values(["core_in_core_mrr", "core_in_core_top1", "index"], ascending=[False, False, True]).iloc[0]
    rc, rf = built[top.config]
    pd.DataFrame(ev.top1_errors(rc, core_q)).to_csv(config.RESULTS / "retrieval_hybrid_dev_errors.csv", index=False)

    h1, d1 = top1_hits(rc, core_q), top1_hits(cc["bge"], core_q)
    answerable = pd.concat([core_q, ext_q])
    thr = ev.best_threshold(rf, answerable, nm_q)
    best = {
        "winner_on_dev": top.config,
        "metrics": {k: (None if pd.isna(top[k]) else float(top[k])) for k in metric_keys},
        "single_retrievers_dev": {k: {m: v[m] for m in metric_keys} for k, v in refs.items()},
        "paired_vs_dense_bge_top1": {"fixed_by_hybrid": int((h1 & ~d1).sum()), "broken_by_hybrid": int((~h1 & d1).sum()),
                                     "both_right": int((h1 & d1).sum()), "both_wrong": int((~h1 & ~d1).sum())},
        "abstention_at_dev_threshold": ev.apply_threshold(rf, answerable, nm_q, thr),
        "per_category_core_in_core_mrr": {c: ev.rank_metrics(rc, core_q[core_q.category == c])["strict"]["mrr"]
                                          for c in sorted(core_q.category.unique())},
        "n_dev": {"core": len(core_q), "extended": len(ext_q), "no_match": len(nm_q)}}
    (config.RESULTS / "retrieval_hybrid_dev_best.json").write_text(json.dumps(best, indent=2))

    pd.set_option("display.width", 260, "display.max_colwidth", 100)
    show = ["config", *metric_keys]
    print(f"{len(grid)} hybrid configurations on DEV; top 8 by dev MRR:\n")
    print(grid.sort_values("core_in_core_mrr", ascending=False)[show].head(8).to_string(index=False))
    print("\nsingle retrievers on dev:")
    print(pd.DataFrame(refs).T[list(metric_keys)].to_string())
    print("\nwinner:", top.config)
    print("paired vs dense BGE (core top-1):", best["paired_vs_dense_bge_top1"])
    print("abstention at dev threshold:", best["abstention_at_dev_threshold"])
    print("per-category MRR:", best["per_category_core_in_core_mrr"])


if __name__ == "__main__":
    main()
