"""11 - Evaluate dense (embedding) retrievers on the DEV split only.

Grid: model x metadata-in-document x (for BGE) query instruction prefix. Selection criterion (fixed in
advance, same as the lexical script): strict MRR of core queries on the core corpus; ties by Top-1, then
by earlier grid position. NO fine-tuning. The frozen TEST split is not read here.

Outputs (results/): retrieval_embedding_dev_grid.csv, retrieval_embedding_dev_best.json,
retrieval_embedding_dev_errors.csv

Run:  uv run python src/scripts/11-evaluate-embedding-retrieval.py
"""
from __future__ import annotations

import itertools
import json

import pandas as pd

from esg_gpt import config
from esg_gpt.retrieval import evaluate as ev
from esg_gpt.retrieval.documents import load_documents
from esg_gpt.retrieval.embedding import EmbeddingRetriever

BGE_PREFIX = "Represent this sentence for searching relevant passages: "
MODELS = {  # name -> list of query prefixes to try
    "sentence-transformers/all-MiniLM-L6-v2": [""],
    "BAAI/bge-small-en-v1.5": ["", BGE_PREFIX],
}


def main() -> None:
    q = pd.read_csv(config.BENCHMARK / "retrieval_queries.csv", keep_default_na=False)
    dev = q[q.split == "dev"]                      # TEST IS NEVER READ HERE
    core_q, ext_q, nm_q = (dev[dev.scope == s] for s in ("core", "extended", "no_match"))
    core_docs, full_docs = load_documents("core"), load_documents("full")

    rows, built = [], {}
    for model, prefixes in MODELS.items():
        for meta, qp in itertools.product((False, True), prefixes):
            rc = EmbeddingRetriever(core_docs, model, include_meta=meta, query_prefix=qp)
            rf = EmbeddingRetriever(full_docs, model, include_meta=meta, query_prefix=qp)
            built[rf.name] = (rc, rf)
            rows.append(dict(config=rf.name, model=model, revision=rf.model_revision, include_meta=meta,
                             query_prefix=bool(qp), **ev.summarize(rc, rf, core_q, ext_q, nm_q)))
    grid = pd.DataFrame(rows)
    config.RESULTS.mkdir(exist_ok=True)
    grid.to_csv(config.RESULTS / "retrieval_embedding_dev_grid.csv", index=False)

    g = grid.reset_index()
    top = g.sort_values(["core_in_core_mrr", "core_in_core_top1", "index"], ascending=[False, False, True]).iloc[0]
    rc, rf = built[top.config]
    errs = pd.DataFrame(ev.top1_errors(rc, core_q))
    errs.to_csv(config.RESULTS / "retrieval_embedding_dev_errors.csv", index=False)
    answerable = pd.concat([core_q, ext_q])
    thr = ev.best_threshold(rf, answerable, nm_q)
    best = {"winner_on_dev": top.config, "model": top.model, "revision": top.revision,
            "metrics": {k: (None if pd.isna(top[k]) else float(top[k])) for k in
                        ("core_in_core_top1", "core_in_core_top3", "core_in_core_mrr", "core_in_full_mrr",
                         "ext_in_full_mrr", "abstention_auroc")},
            "abstention_at_dev_threshold": ev.apply_threshold(rf, answerable, nm_q, thr),
            "per_category_core_in_core_mrr": {c: ev.rank_metrics(rc, core_q[core_q.category == c])["strict"]["mrr"]
                                              for c in sorted(core_q.category.unique())},
            "n_dev": {"core": len(core_q), "extended": len(ext_q), "no_match": len(nm_q)}}
    (config.RESULTS / "retrieval_embedding_dev_best.json").write_text(json.dumps(best, indent=2))

    pd.set_option("display.width", 250, "display.max_colwidth", 60)
    show = ["config", "core_in_core_top1", "core_in_core_top3", "core_in_core_mrr", "core_in_full_mrr",
            "ext_in_full_mrr", "abstention_auroc"]
    print(f"{len(grid)} configurations evaluated on DEV\n")
    print(grid.sort_values("core_in_core_mrr", ascending=False)[show].to_string(index=False))
    print("\nwinner on dev:", best["winner_on_dev"], "| revision:", best["revision"])
    print("abstention at dev-chosen threshold:", best["abstention_at_dev_threshold"])
    print("per-category MRR (core, core corpus):", best["per_category_core_in_core_mrr"])
    print(f"top-1 errors of winner: {len(errs)} of {len(core_q)} core dev queries")


if __name__ == "__main__":
    main()
