"""10 - Tune and evaluate the lexical retrievers on the DEV split only.

Grid (small, fully reported): BM25 over k1, b, stemming, metadata in the document, name weighting;
TF-IDF over character n-grams over n-gram range and metadata. Selection criterion (fixed in advance):
mean reciprocal rank (strict) of CORE queries on the CORE corpus. Ties are broken by Top-1, then by
the simpler configuration (earlier in the grid).

PROTOCOL: this script never reads the test split. The frozen test split is scored once, for ALL final
methods together (lexical, embedding, hybrid), by a later script, so no method is chosen on test.

Outputs (results/):
  retrieval_lexical_dev_grid.csv          one row per configuration (all metrics)
  retrieval_lexical_dev_best.json         best BM25 and best TF-IDF configuration + their dev metrics
  retrieval_lexical_dev_errors.csv        top-1 misses of the best configuration (error analysis)

Run:  uv run python src/scripts/10-evaluate-lexical-retrieval.py
"""
from __future__ import annotations

import itertools
import json

import pandas as pd

from esg_gpt import config
from esg_gpt.retrieval import evaluate as ev
from esg_gpt.retrieval.documents import load_documents
from esg_gpt.retrieval.lexical import BM25Retriever, TfidfCharRetriever


def configs():
    for k1, b, stem, meta, nw in itertools.product((1.2, 1.5, 2.0), (0.5, 0.75, 1.0), (False, True),
                                                   (False, True), (1, 2)):
        yield ("bm25", dict(k1=k1, b=b, stem=stem, include_meta=meta, name_weight=nw))
    for ng, meta in itertools.product(((2, 4), (3, 5)), (False, True)):
        yield ("tfidf", dict(ngram=ng, include_meta=meta))


def build(kind, params, docs):
    return BM25Retriever(docs, **params) if kind == "bm25" else TfidfCharRetriever(docs, **params)


def main() -> None:
    q = pd.read_csv(config.BENCHMARK / "retrieval_queries.csv", keep_default_na=False)
    dev = q[q.split == "dev"]                      # TEST IS NEVER READ HERE
    core_q = dev[dev.scope == "core"]
    ext_q = dev[dev.scope == "extended"]
    nm_q = dev[dev.scope == "no_match"]
    core_docs, full_docs = load_documents("core"), load_documents("full")

    rows = []
    for kind, params in configs():
        rc, rf = build(kind, params, core_docs), build(kind, params, full_docs)
        m_cc = ev.rank_metrics(rc, core_q)         # core queries, core corpus (headline)
        m_cf = ev.rank_metrics(rf, core_q)         # core queries, full corpus (more distractors)
        m_ef = ev.rank_metrics(rf, ext_q)          # extended queries, full corpus
        auroc = ev.abstention_auroc(rf, pd.concat([core_q, ext_q]), nm_q)
        rows.append(dict(kind=kind, config=rf.name,
                         core_in_core_top1=m_cc["strict"]["top1"], core_in_core_top3=m_cc["strict"]["top3"],
                         core_in_core_mrr=m_cc["strict"]["mrr"], core_in_core_mrr_lenient=m_cc["lenient"]["mrr"],
                         core_in_full_top1=m_cf["strict"]["top1"], core_in_full_mrr=m_cf["strict"]["mrr"],
                         ext_in_full_top1=m_ef["strict"]["top1"], ext_in_full_mrr=m_ef["strict"]["mrr"],
                         abstention_auroc=auroc, params=json.dumps(params, default=list)))
    grid = pd.DataFrame(rows)
    config.RESULTS.mkdir(exist_ok=True)
    grid.to_csv(config.RESULTS / "retrieval_lexical_dev_grid.csv", index=False)

    best = {}
    for kind in ("bm25", "tfidf"):
        g = grid[grid.kind == kind].reset_index()   # 'index' keeps grid order for tie-breaking
        top = g.sort_values(["core_in_core_mrr", "core_in_core_top1", "index"], ascending=[False, False, True]).iloc[0]
        best[kind] = top.drop(labels=["index"]).to_dict()
    # error analysis + abstention threshold for the better of the two (chosen on dev MRR)
    winner = max(best, key=lambda k: (best[k]["core_in_core_mrr"], best[k]["core_in_core_top1"]))
    wp = json.loads(best[winner]["params"])
    if "ngram" in wp:
        wp["ngram"] = tuple(wp["ngram"])
    rc, rf = build(winner, wp, core_docs), build(winner, wp, full_docs)
    errs = pd.DataFrame(ev.top1_errors(rc, core_q))
    errs.to_csv(config.RESULTS / "retrieval_lexical_dev_errors.csv", index=False)
    thr = ev.best_threshold(rf, pd.concat([core_q, ext_q]), nm_q)
    best["winner_on_dev"] = winner
    best["abstention_at_dev_threshold"] = ev.apply_threshold(rf, pd.concat([core_q, ext_q]), nm_q, thr)
    best["per_category_core_in_core_mrr"] = {
        c: ev.rank_metrics(rc, core_q[core_q.category == c])["strict"]["mrr"] for c in sorted(core_q.category.unique())}
    best["n_dev"] = {"core": len(core_q), "extended": len(ext_q), "no_match": len(nm_q)}
    (config.RESULTS / "retrieval_lexical_dev_best.json").write_text(json.dumps(best, indent=2, default=str))

    show = ["config", "core_in_core_top1", "core_in_core_top3", "core_in_core_mrr", "core_in_full_mrr",
            "ext_in_full_mrr", "abstention_auroc"]
    pd.set_option("display.width", 250, "display.max_colwidth", 70)
    print(f"{len(grid)} configurations evaluated on DEV ({len(core_q)} core, {len(ext_q)} extended, {len(nm_q)} no_match)\n")
    for kind in ("bm25", "tfidf"):
        print(f"--- best {kind} by dev MRR (core queries, core corpus)")
        print(pd.DataFrame([best[kind]])[show].to_string(index=False))
    print(f"\nwinner on dev: {winner}")
    print("abstention at dev-chosen threshold:", best["abstention_at_dev_threshold"])
    print("per-category MRR (core, core corpus):", best["per_category_core_in_core_mrr"])
    print(f"top-1 errors of winner: {len(errs)} of {len(core_q)} core dev queries -> results/retrieval_lexical_dev_errors.csv")


if __name__ == "__main__":
    main()
