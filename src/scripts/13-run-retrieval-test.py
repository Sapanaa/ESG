"""13 - THE SINGLE, PRE-REGISTERED RETRIEVAL TEST RUN.

Scores the frozen TEST split (benchmark/retrieval_queries.csv, split == "test") for exactly the six
configurations pre-registered in docs/build-log.md (step 13). Nothing is tuned here:
  * components and settings are asserted to equal the pre-registered ones (and model revisions too);
  * abstention thresholds are chosen on DEV and applied unchanged to TEST;
  * the run refuses to execute a second time (lock file) unless --force is given, which is logged.

If any component, setting or query changes after these results are read, the test split becomes a dev
split and a new test set must be written (see docs/build-log.md).

Outputs (results/): retrieval_test_results.json, retrieval_test_per_query.csv, retrieval_test_lock.json
Run:  uv run python src/scripts/13-run-retrieval-test.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from esg_gpt import config
from esg_gpt.retrieval import evaluate as ev
from esg_gpt.retrieval.documents import load_documents
from esg_gpt.retrieval.embedding import EmbeddingRetriever
from esg_gpt.retrieval.hybrid import HybridRetriever
from esg_gpt.retrieval.lexical import BM25Retriever, TfidfCharRetriever

LOCK = config.RESULTS / "retrieval_test_lock.json"
QUERIES = config.BENCHMARK / "retrieval_queries.csv"

# ---- PRE-REGISTERED (docs/build-log.md step 13) -------------------------------------------------
BM25_PARAMS = dict(k1=2.0, b=0.75, stem=True, include_meta=True, name_weight=2)
TFIDF_PARAMS = dict(ngram=(3, 5), include_meta=False)
BGE, BGE_REV = "BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
MINI, MINI_REV = "sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
BGE_PREFIX = "Represent this sentence for searching relevant passages: "
N_BOOT, SEED = 2000, 42


def components(docs):
    return {"bm25": BM25Retriever(docs, **BM25_PARAMS), "tfidf": TfidfCharRetriever(docs, **TFIDF_PARAMS),
            "bge": EmbeddingRetriever(docs, BGE, include_meta=False, query_prefix=BGE_PREFIX),
            "mini": EmbeddingRetriever(docs, MINI, include_meta=False)}


def six(comp):
    """The six pre-registered configurations over one corpus."""
    return {
        "1 BM25": comp["bm25"],
        "2 TF-IDF char 3-5": comp["tfidf"],
        "3 Dense BGE-small": comp["bge"],
        "4 Dense MiniLM-L6": comp["mini"],
        "5 Hybrid score 0.15 BM25 + 0.85 BGE": HybridRetriever([comp["bm25"], comp["bge"]], [0.15, 0.85], "score"),
        "6 Hybrid RRF k=60 BM25 + BGE": HybridRetriever([comp["bm25"], comp["bge"]], [1, 1], "rrf", 60),
    }


def per_query(retriever, df: pd.DataFrame, lenient: bool) -> pd.DataFrame:
    rows = []
    for r in df.itertuples():
        golds = {r.gold_indicator_code}
        if lenient:
            golds |= {a for a in str(r.acceptable_codes).split("|") if a}
        rk = ev._ranks(retriever, r.query, golds)
        rows.append((r.query_id, 0.0 if rk is None else 1 / rk, rk == 1, rk is not None and rk <= 3, rk))
    return pd.DataFrame(rows, columns=["query_id", "rr", "top1", "top3", "rank"])


def boot_ci(x: np.ndarray, idx: np.ndarray) -> list[float]:
    m = x[idx].mean(axis=1)
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def main() -> None:
    force = "--force" in sys.argv
    if LOCK.exists() and not force:
        sys.exit(f"REFUSING: the one-shot test run was already executed ({LOCK.name}). "
                 "A second run is not allowed; use --force only for a documented re-run.")

    qdf = pd.read_csv(QUERIES, keep_default_na=False)
    dev, test = qdf[qdf.split == "dev"], qdf[qdf.split == "test"]
    groups = lambda d: (d[d.scope == "core"], d[d.scope == "extended"], d[d.scope == "no_match"])  # noqa: E731
    d_core, d_ext, d_nm = groups(dev)
    t_core, t_ext, t_nm = groups(test)

    core_docs, full_docs = load_documents("core"), load_documents("full")
    cc, cf = components(core_docs), components(full_docs)
    # pre-registration guard: model snapshots must be exactly the registered ones
    assert cc["bge"].model_revision == BGE_REV, cc["bge"].model_revision
    assert cc["mini"].model_revision == MINI_REV, cc["mini"].model_revision
    rc_all, rf_all = six(cc), six(cf)

    rng = np.random.default_rng(SEED)
    results: dict = {}
    pq_rows = []
    boot_idx = {n: rng.integers(0, n, size=(N_BOOT, n)) for n in {len(t_core), len(t_ext)}}
    core_rr: dict[str, np.ndarray] = {}

    for name in rc_all:
        rc, rf = rc_all[name], rf_all[name]
        res: dict = {}
        for mode, lenient in (("strict", False), ("lenient", True)):
            a = per_query(rc, t_core, lenient)                    # core queries, core corpus (headline)
            b = per_query(rf, t_core, lenient)                    # core queries, full corpus
            idx = boot_idx[len(t_core)]
            res[f"core_in_core_{mode}"] = {
                "n": len(a),
                "top1": round(float(a.top1.mean()), 4), "top1_ci95": boot_ci(a.top1.to_numpy(float), idx),
                "top3": round(float(a.top3.mean()), 4), "top3_ci95": boot_ci(a.top3.to_numpy(float), idx),
                "mrr": round(float(a.rr.mean()), 4), "mrr_ci95": boot_ci(a.rr.to_numpy(), idx)}
            res[f"core_in_full_{mode}"] = {
                "top1": round(float(b.top1.mean()), 4), "top3": round(float(b.top3.mean()), 4),
                "mrr": round(float(b.rr.mean()), 4), "mrr_ci95": boot_ci(b.rr.to_numpy(), idx)}
            c = per_query(rf, t_ext, lenient)                     # extended queries, full corpus
            res[f"ext_in_full_{mode}"] = {
                "n": len(c), "top1": round(float(c.top1.mean()), 4), "top3": round(float(c.top3.mean()), 4),
                "mrr": round(float(c.rr.mean()), 4), "mrr_ci95": boot_ci(c.rr.to_numpy(), boot_idx[len(t_ext)])}
            if mode == "strict":
                core_rr[name] = a.rr.to_numpy()
                for r in a.itertuples():
                    pq_rows.append((name, "core_in_core", r.query_id, r.rank, r.rr))
        # per-category (strict, core in core)
        cat = {}
        for cname, g in t_core.groupby("category"):
            x = per_query(rc, g, False)
            cat[cname] = {"n": len(g), "mrr": round(float(x.rr.mean()), 4), "top1": round(float(x.top1.mean()), 4)}
        res["per_category_core_in_core"] = cat
        # abstention: threshold chosen on DEV, applied unchanged to TEST
        thr = ev.best_threshold(rf, pd.concat([d_core, d_ext]), d_nm)
        t_ans = pd.concat([t_core, t_ext])
        s_a, s_n = ev.top_scores(rf, list(t_ans["query"])), ev.top_scores(rf, list(t_nm["query"]))
        ranks_ok = np.r_[per_query(rf, t_core, False).top1.to_numpy(), per_query(rf, t_ext, False).top1.to_numpy()]
        res["abstention"] = {
            "auroc_test": ev.abstention_auroc(rf, t_ans, t_nm), "dev_threshold": round(thr, 4),
            "answerable_answered": round(float((s_a >= thr).mean()), 4),
            "answered_and_top1_correct": round(float(((s_a >= thr) & ranks_ok).mean()), 4),
            "no_match_abstained": round(float((s_n < thr).mean()), 4), "n_answerable": len(t_ans), "n_no_match": len(t_nm)}
        res["top1_errors_core_in_core"] = len(ev.top1_errors(rc, t_core))
        results[name] = res

    # supplementary (not in the pre-registration list): paired bootstrap of MRR difference vs dense BGE
    idx = boot_idx[len(t_core)]
    base = core_rr["3 Dense BGE-small"]
    paired = {}
    for name, rr in core_rr.items():
        d = rr - base
        m = d[idx].mean(axis=1)
        paired[name] = {"mrr_diff_vs_bge": round(float(d.mean()), 4),
                        "ci95": [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]}
    for name, rr in core_rr.items():
        results[name]["supplementary_paired_vs_bge_core_in_core_mrr"] = paired[name]

    config.RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(pq_rows, columns=["config", "setting", "query_id", "gold_rank", "rr"]).to_csv(
        config.RESULTS / "retrieval_test_per_query.csv", index=False)
    out = {"run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "queries_sha256": hashlib.sha256(QUERIES.read_bytes()).hexdigest(),
           "n_test": {"core": len(t_core), "extended": len(t_ext), "no_match": len(t_nm)},
           "bootstrap": {"resamples": N_BOOT, "seed": SEED, "interval": "percentile 95%"},
           "models": {"bge": [BGE, BGE_REV], "minilm": [MINI, MINI_REV]},
           "forced_rerun": force, "results": results}
    (config.RESULTS / "retrieval_test_results.json").write_text(json.dumps(out, indent=2))
    LOCK.write_text(json.dumps({"executed_at_utc": out["run_at_utc"], "queries_sha256": out["queries_sha256"],
                                "forced_rerun": force}, indent=2))

    print(f"TEST: {len(t_core)} core, {len(t_ext)} extended, {len(t_nm)} no_match queries; "
          f"{N_BOOT} bootstrap resamples; queries sha256 {out['queries_sha256'][:12]}\n")
    print("Core queries, core corpus (strict):")
    for name, r in results.items():
        s = r["core_in_core_strict"]
        print(f"  {name:40} Top-1 {s['top1']:.3f} {s['top1_ci95']}  Top-3 {s['top3']:.3f}  "
              f"MRR {s['mrr']:.3f} {s['mrr_ci95']}")
    print("\nCore queries, FULL corpus (strict MRR) | extended queries, full corpus (strict MRR) | abstention")
    for name, r in results.items():
        a = r["abstention"]
        print(f"  {name:40} {r['core_in_full_strict']['mrr']:.3f} | {r['ext_in_full_strict']['mrr']:.3f} | "
              f"AUROC {a['auroc_test']} answered {a['answerable_answered']:.3f} "
              f"(correct {a['answered_and_top1_correct']:.3f}) abstained {a['no_match_abstained']:.3f}")
    print("\nPaired MRR difference vs dense BGE (supplementary):")
    for name, r in results.items():
        p = r["supplementary_paired_vs_bge_core_in_core_mrr"]
        print(f"  {name:40} {p['mrr_diff_vs_bge']:+.4f} {p['ci95']}")


if __name__ == "__main__":
    main()
