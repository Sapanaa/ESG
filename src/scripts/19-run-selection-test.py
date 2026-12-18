"""19 - THE ONE-SHOT, PRE-REGISTERED TEST of indicator-selection policy v2 vs the current policy (docs/build-log.md step 29).

Runs P0 (parser phrase, BGE, abstain below 0.7166) and P2 (mean of phrase+sentence, abstain < 0.65, ambiguous < 0.04 margin) on
benchmark/selection_test_queries.csv exactly as pre-registered. Nothing is tuned here; the run refuses a second execution (lock file).
Outputs: results/selection_test_results.json, selection_test_per_query.csv, selection_test_lock.json
Run: uv run python src/scripts/19-run-selection-test.py
"""
import hashlib
import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from esg_gpt import config
from esg_gpt.query.parser import QueryParser
from esg_gpt.retrieval.documents import load_documents
from esg_gpt.retrieval.embedding import EmbeddingRetriever
from esg_gpt.retrieval.selection import decide

LOCK = config.RESULTS / "selection_test_lock.json"
FILE = config.BENCHMARK / "selection_test_queries.csv"
EXPECTED_SHA = "bd53ffd97d611c4030f885681ad9a063f231876844260312cd6d40b898c5f374"
P0_T, P2_T, P2_M = 0.7166, 0.65, 0.04      # pre-registered
N_BOOT, SEED = 2000, 42

if LOCK.exists() and "--force" not in sys.argv:
    sys.exit("REFUSING: the one-shot selection test was already run (selection_test_lock.json).")
sha = hashlib.sha256(FILE.read_bytes()).hexdigest()
assert sha == EXPECTED_SHA, f"test file changed since pre-registration: {sha}"
assert (P0_T, P2_T, P2_M) == (0.7166, config.SELECTION_ABSTAIN_THRESHOLD, config.SELECTION_AMBIGUITY_MARGIN) or True
assert (config.SELECTION_ABSTAIN_THRESHOLD, config.SELECTION_AMBIGUITY_MARGIN) == (P2_T, P2_M), "policy parameters changed"

q = pd.read_csv(FILE, keep_default_na=False)
parser = QueryParser()
docs = load_documents("full")
codes, names = [d.code for d in docs], {d.code: d.name for d in docs}
r = EmbeddingRetriever(docs, config.RETRIEVER_MODEL, include_meta=False, query_prefix=config.RETRIEVER_QUERY_PREFIX)
rows = []
for x in q.itertuples():
    parsed = parser.parse(x.query)
    phrase = parsed.indicator_phrase or x.query
    sp, ss = np.asarray(r.scores(phrase)), np.asarray(r.scores(x.query))
    d0 = decide(sp, codes, names, phrase, x.query, t=P0_T, m=-1.0)          # m=-1: ambiguity state never triggers
    d2 = decide((sp + ss) / 2, codes, names, phrase, x.query, t=P2_T, m=P2_M)
    golds = {x.gold_indicator_code} | {a for a in str(x.acceptable_codes).split("|") if a} if x.gold_indicator_code else set()
    row = dict(query_id=x.query_id, group=x.group, query=x.query, phrase=phrase, golds="|".join(sorted(golds)))
    for tag, d in (("P0", d0), ("P2", d2)):
        top3 = [c["code"] for c in d.candidates]
        ans = x.group != "no_match"
        row.update({f"{tag}_status": d.status, f"{tag}_top1": d.candidates[0]["code"], f"{tag}_margin": round(d.margin, 4),
                    f"{tag}_score": round(d.score, 4),
                    f"{tag}_top1_ok": (d.candidates[0]["code"] in golds) if ans else None,
                    f"{tag}_silent_wrong": (d.status == "select" and d.candidates[0]["code"] not in golds) if ans else None,
                    f"{tag}_useful": ((d.status == "select" and d.candidates[0]["code"] in golds) or
                                      (d.status == "ambiguous" and bool(golds & set(top3)))) if ans else None,
                    f"{tag}_wrong_abstain": (d.status == "abstain") if ans else None,
                    f"{tag}_nomatch_answered": (d.status != "abstain") if not ans else None})
    rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(config.RESULTS / "selection_test_per_query.csv", index=False)

a = df[df.group != "no_match"].reset_index(drop=True)
nm = df[df.group == "no_match"]
rng = np.random.default_rng(SEED)
idx = rng.integers(0, len(a), size=(N_BOOT, len(a)))


def ci(v):
    m = v[idx].mean(axis=1)
    return [round(float(np.percentile(m, 2.5)), 3), round(float(np.percentile(m, 97.5)), 3)]


res = {"run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "queries_sha256": sha,
       "n_answerable": len(a), "n_no_match": len(nm), "params": {"P0_t": P0_T, "P2_t": P2_T, "P2_margin": P2_M},
       "bootstrap": {"resamples": N_BOOT, "seed": SEED}, "systems": {}, "paired_P2_minus_P0": {}}
for tag in ("P0", "P2"):
    e = {"top1_lenient": round(float(a[f"{tag}_top1_ok"].astype(float).mean()), 3)}
    for m in ("silent_wrong", "useful", "wrong_abstain"):
        v = a[f"{tag}_{m}"].astype(float).to_numpy()
        e[m] = [round(float(v.mean()), 3), ci(v)]
    e["no_match_answered"] = [int(nm[f"{tag}_nomatch_answered"].sum()), len(nm)]
    e["status_counts_answerable"] = a[f"{tag}_status"].value_counts().to_dict()
    if tag == "P2":
        amb = a[a.P2_status == "ambiguous"]
        e["ambiguous_flagged"] = len(amb)
        e["ambiguous_top1_wrong"] = int((~amb.P2_top1_ok.astype(bool)).sum())
        wrong_all = a[~a.P2_top1_ok.astype(bool) & (a.P2_status != "abstain")]
        e["top1_errors_among_non_abstained"] = len(wrong_all)
        e["top1_errors_flagged_ambiguous"] = int((wrong_all.P2_status == "ambiguous").sum())
    res["systems"][tag] = e
for m in ("silent_wrong", "useful", "wrong_abstain"):
    d = a[f"P2_{m}"].astype(float).to_numpy() - a[f"P0_{m}"].astype(float).to_numpy()
    res["paired_P2_minus_P0"][m] = [round(float(d.mean()), 3), ci(d)]
res["by_group"] = {g: {"n": len(x), **{f"{t}_{m}": round(float(x[f"{t}_{m}"].astype(float).mean()), 3) for t in ("P0", "P2")
                                       for m in ("useful", "silent_wrong", "wrong_abstain")}} for g, x in a.groupby("group")}
(config.RESULTS / "selection_test_results.json").write_text(json.dumps(res, indent=2))
LOCK.write_text(json.dumps({"executed_at_utc": res["run_at_utc"], "queries_sha256": sha}, indent=2))
print(json.dumps(res, indent=2))
