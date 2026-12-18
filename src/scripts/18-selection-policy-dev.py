"""18 - Indicator-selection policy v2: design on the DEV retrieval split only (the retrieval TEST split is consumed and never read).

1. Wrap each dev query in a deterministic natural-language question template (seed 42), run the REAL parser to get the
   indicator phrase, and compare three query strategies: phrase only (current), whole sentence, mean of both score vectors.
2. For the chosen strategy, grid-search a 3-way policy over an absolute-score threshold t and a top1-top2 margin m:
      score < t -> ABSTAIN (no matching indicator); margin < m -> AMBIGUOUS (disclose top candidates); else SELECT.
   Fixed selection criterion (written before the grid was run): maximise 'useful rate' = (selected & correct + ambiguous with gold
   in top-3) / answerable, subject to silent-wrong rate <= 5% of answerable and no_match answered (selected or ambiguous) <= 10%.
Outputs results/selection_dev_*.json/csv. Run: uv run python src/scripts/18-selection-policy-dev.py
"""
import itertools
import json

import numpy as np
import pandas as pd

from esg_gpt import config
from esg_gpt.query.parser import QueryParser
from esg_gpt.retrieval.documents import load_documents
from esg_gpt.retrieval.embedding import EmbeddingRetriever

rng = np.random.default_rng(42)
COUNTRIES = ["Portugal", "Spain", "France", "Germany", "Brazil", "India", "Kenya", "Japan", "Canada", "Mexico", "Italy", "Norway"]
NOUN = ["What was {c}'s {x} in {y}?", "What is the latest {x} for {c}?", "How has {x} changed in {c} since {y}?",
        "Show me {x} in {c}.", "What was {x} in {c} between {y} and 2022?", "Compare {x} in {c} and {c2}."]
CLAUSE = ["{x} in {c}?", "Tell me {x} in {c} in {y}.", "In {c}, {x}?", "Can you tell me {x} for {c}?"]
NOUN_CATS = {"name", "keyword", "jargon", "ambiguous"}


def wrap(row):
    c, c2 = rng.choice(COUNTRIES, 2, replace=False)
    t = rng.choice(NOUN if row.category in NOUN_CATS or row.scope == "no_match" else CLAUSE)
    return t.format(x=row.query, c=c, c2=c2, y=int(rng.integers(2000, 2021)))


q = pd.read_csv(config.BENCHMARK / "retrieval_queries.csv", keep_default_na=False)
dev = q[q.split == "dev"].copy()                                     # TEST NEVER READ
dev["sentence"] = [wrap(r) for r in dev.itertuples()]
parser = QueryParser()
dev["phrase"] = [parser.parse(s).indicator_phrase or s for s in dev.sentence]
docs = load_documents("full")
r = EmbeddingRetriever(docs, config.RETRIEVER_MODEL, include_meta=False, query_prefix=config.RETRIEVER_QUERY_PREFIX)
codes = [d.code for d in docs]


def top3(scores):
    i = np.argsort(-scores)[:3]
    return [codes[j] for j in i], scores[i]


def run(strategy, text_phr, text_sen):
    out = []
    for p, s in zip(text_phr, text_sen):
        sc = {"phrase": lambda: r.scores(p), "sentence": lambda: r.scores(s), "mean": lambda: (r.scores(p) + r.scores(s)) / 2}[strategy]()
        c, v = top3(np.asarray(sc))
        out.append((c, v))
    return out


ans = dev[dev.scope.isin(["core", "extended"])]
nm = dev[dev.scope == "no_match"]
res: dict = {"n_answerable": len(ans), "n_no_match": len(nm), "strategies": {}}
cache = {}
for strat in ("phrase", "sentence", "mean"):
    a = run(strat, ans.phrase, ans.sentence)
    n = run(strat, nm.phrase, nm.sentence)
    cache[strat] = (a, n)
    gold = list(ans.gold_indicator_code)
    top1 = np.mean([c[0] == g for (c, _), g in zip(a, gold)])
    in3 = np.mean([g in c for (c, _), g in zip(a, gold)])
    res["strategies"][strat] = {"top1": round(float(top1), 3), "top3": round(float(in3), 3)}
print("parser phrase equals original dev query for", int((dev.phrase.str.lower() == dev["query"].str.lower()).sum()), "of", len(dev), "dev queries")
print("strategy top-1/top-3 on sentence-wrapped dev answerable queries:", json.dumps(res["strategies"]))
# the strategy is chosen by dev top-1 (ties -> the simpler: phrase < sentence < mean)
best = max(("phrase", "sentence", "mean"), key=lambda s: (res["strategies"][s]["top1"], -["phrase", "sentence", "mean"].index(s)))
res["chosen_strategy"] = best
a, n = cache[best]
gold = list(ans.gold_indicator_code)
feat = pd.DataFrame([dict(s1=v[0], margin=v[0] - v[1], ok=c[0] == g, in3=g in c) for (c, v), g in zip(a, gold)])
nm_feat = pd.DataFrame([dict(s1=v[0], margin=v[0] - v[1]) for c, v in n])
rows = []
for t, m in itertools.product(np.arange(0.55, 0.80, 0.01), (0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.07)):
    ab = feat.s1 < t
    amb = (~ab) & (feat.margin < m)
    sel = (~ab) & (~amb)
    nab = nm_feat.s1 < t
    namb = (~nab) & (nm_feat.margin < m)
    rows.append(dict(t=round(float(t), 2), m=m, selected=float(sel.mean()), silent_wrong=float((sel & ~feat.ok).mean()),
                     selected_correct=float((sel & feat.ok).mean()), ambiguous=float(amb.mean()),
                     amb_gold_in_top3=float((amb & feat.in3).mean()), wrong_abstain=float(ab.mean()),
                     useful=float(((sel & feat.ok) | (amb & feat.in3)).mean()),
                     no_match_answered=float((~nab).mean())))
grid = pd.DataFrame(rows)
grid.to_csv(config.RESULTS / "selection_dev_grid.csv", index=False)
ok = grid[(grid.silent_wrong <= 0.05) & (grid.no_match_answered <= 0.10)]
base = grid[(grid.m == 0.0)].sort_values("useful", ascending=False).head(1)
chosen = ok.sort_values(["useful", "selected"], ascending=False).head(1) if len(ok) else None
res["current_policy_equiv_best_m0"] = base.iloc[0].round(3).to_dict()
res["chosen"] = None if chosen is None else chosen.iloc[0].round(3).to_dict()
res["old_threshold_0.7166_m0"] = grid[(grid.t == 0.72) & (grid.m == 0.0)].iloc[0].round(3).to_dict()
(config.RESULTS / "selection_dev_summary.json").write_text(json.dumps(res, indent=2))
dev[["query_id", "query", "sentence", "phrase", "scope", "category"]].to_csv(config.RESULTS / "selection_dev_sentences.csv", index=False)
print("\nchosen strategy:", best)
print("old policy (t~0.72, no margin):", res["old_threshold_0.7166_m0"])
print("best with m=0 (abstain only):  ", res["current_policy_equiv_best_m0"])
print("CHOSEN under the fixed criterion:", res["chosen"])
