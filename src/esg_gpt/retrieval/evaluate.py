"""Retrieval metrics: Top-1, Top-3, MRR (strict and lenient) and abstention AUROC.

strict  : the retrieved indicator must equal the gold indicator.
lenient : gold OR any listed acceptable alternative counts (for genuinely ambiguous queries).
Abstention: no_match queries have no correct indicator; the top retrieval SCORE is used to separate
answerable from unanswerable queries (AUROC, threshold-free) and, at a threshold chosen on dev,
accuracy / false-answer rate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def _ranks(retriever, q: str, golds: set[str]) -> int | None:
    hits = retriever.search(q, k=len(retriever.docs))
    for h in hits:
        if h.code in golds:
            return h.rank
    return None


def rank_metrics(retriever, df: pd.DataFrame) -> dict:
    """df needs: query, gold_indicator_code, acceptable_codes."""
    out = {}
    for mode in ("strict", "lenient"):
        rr, t1, t3 = [], [], []
        for r in df.itertuples():
            golds = {r.gold_indicator_code}
            if mode == "lenient":
                golds |= {a for a in str(r.acceptable_codes).split("|") if a}
            rk = _ranks(retriever, r.query, golds)
            rr.append(0.0 if rk is None else 1 / rk)
            t1.append(rk == 1)
            t3.append(rk is not None and rk <= 3)
        out[mode] = {"top1": round(float(np.mean(t1)), 4), "top3": round(float(np.mean(t3)), 4),
                     "mrr": round(float(np.mean(rr)), 4)}
    out["n"] = len(df)
    return out


def top_scores(retriever, queries: list[str]) -> np.ndarray:
    """Confidence signal per query for abstention. Retrievers whose own scores are not comparable
    across queries (hybrid fusion) expose `abstention_score(query)`; others use the top hit score."""
    if hasattr(retriever, "abstention_score"):
        return np.array([retriever.abstention_score(q) for q in queries])
    return np.array([retriever.search(q, k=1)[0].score for q in queries])


def abstention_auroc(retriever, answerable: pd.DataFrame, no_match: pd.DataFrame) -> float | None:
    if not len(answerable) or not len(no_match):
        return None
    s_a, s_n = top_scores(retriever, list(answerable["query"])), top_scores(retriever, list(no_match["query"]))
    y = np.r_[np.ones(len(s_a)), np.zeros(len(s_n))]
    return round(float(roc_auc_score(y, np.r_[s_a, s_n])), 4)


def best_threshold(retriever, answerable: pd.DataFrame, no_match: pd.DataFrame) -> float:
    """Threshold on the top score maximising balanced accuracy (choose on DEV only)."""
    s_a, s_n = top_scores(retriever, list(answerable["query"])), top_scores(retriever, list(no_match["query"]))
    cands = np.unique(np.r_[s_a, s_n])
    best, best_t = -1.0, float(cands[0])
    for t in cands:
        bal = ((s_a >= t).mean() + (s_n < t).mean()) / 2
        if bal > best:
            best, best_t = bal, float(t)
    return best_t


def apply_threshold(retriever, answerable: pd.DataFrame, no_match: pd.DataFrame, t: float) -> dict:
    s_a, s_n = top_scores(retriever, list(answerable["query"])), top_scores(retriever, list(no_match["query"]))
    return {"threshold": round(t, 4), "answerable_answered": round(float((s_a >= t).mean()), 4),
            "no_match_abstained": round(float((s_n < t).mean()), 4)}


def top1_errors(retriever, df: pd.DataFrame, k: int = 3) -> list[dict]:
    rows = []
    for r in df.itertuples():
        golds = {r.gold_indicator_code} | {a for a in str(r.acceptable_codes).split("|") if a}
        hits = retriever.search(r.query, k=len(retriever.docs))
        top = hits[0].code
        if top not in golds:
            rk = next((h.rank for h in hits if h.code in golds), None)
            rows.append({"query_id": r.query_id, "query": r.query, "category": r.category,
                         "gold": r.gold_indicator_code, "gold_rank": rk,
                         "top_k": "|".join(h.code for h in hits[:k])})
    return rows


def summarize(rc, rf, core_q: pd.DataFrame, ext_q: pd.DataFrame, nm_q: pd.DataFrame) -> dict:
    """Standard dev/test summary for one configuration.

    rc = retriever over the core corpus, rf = same configuration over the full corpus.
    """
    m_cc = rank_metrics(rc, core_q)       # core queries, core corpus (headline)
    m_cf = rank_metrics(rf, core_q)       # core queries, full corpus (more distractors)
    m_ef = rank_metrics(rf, ext_q)        # extended queries, full corpus
    return dict(
        core_in_core_top1=m_cc["strict"]["top1"], core_in_core_top3=m_cc["strict"]["top3"],
        core_in_core_mrr=m_cc["strict"]["mrr"], core_in_core_mrr_lenient=m_cc["lenient"]["mrr"],
        core_in_full_top1=m_cf["strict"]["top1"], core_in_full_mrr=m_cf["strict"]["mrr"],
        ext_in_full_top1=m_ef["strict"]["top1"], ext_in_full_mrr=m_ef["strict"]["mrr"],
        abstention_auroc=abstention_auroc(rf, pd.concat([core_q, ext_q]), nm_q))
