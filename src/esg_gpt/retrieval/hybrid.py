"""Hybrid retrieval: fuse several retrievers over the SAME document list.

Two fusion methods, both transparent:
  rrf    Reciprocal Rank Fusion: score(d) = sum_i w_i / (k + rank_i(d)). Uses ranks only, so retrievers
         with incomparable score scales (BM25 vs cosine) can be combined without calibration.
  score  Weighted sum of per-query min-max normalised scores.

Abstention: fused scores are not comparable across queries (RRF is rank based; min-max pins the top
score near 1), so `abstention_score` returns the top COSINE of the dense component, the signal that was
measured to separate answerable from unanswerable queries. If no dense component exists, the raw top
score of the first component is used.
"""
from __future__ import annotations

import numpy as np

from esg_gpt.retrieval.lexical import Hit, _top


class HybridRetriever:
    def __init__(self, components: list, weights: list[float] | None = None, method: str = "rrf",
                 k: int = 60, abstention_component: int | None = None) -> None:
        if method not in ("rrf", "score"):
            raise ValueError("method must be 'rrf' or 'score'")
        codes = [d.code for d in components[0].docs]
        if any([d.code for d in c.docs] != codes for c in components[1:]):
            raise ValueError("all components must index the same documents in the same order")
        self.components, self.docs, self.method, self.k = components, components[0].docs, method, k
        self.weights = list(weights) if weights is not None else [1.0] * len(components)
        if len(self.weights) != len(components):
            raise ValueError("one weight per component")
        self._abst = abstention_component
        if self._abst is None:  # prefer a dense component
            self._abst = next((i for i, c in enumerate(components) if hasattr(c, "model_name")), 0)
        w = "+".join(f"{x:g}*{c.name}" for x, c in zip(self.weights, components))
        self.name = f"hybrid-{method}({'k=' + str(k) + ',' if method == 'rrf' else ''}{w})"

    @staticmethod
    def _ranks(s: np.ndarray, codes: list[str]) -> np.ndarray:
        order = sorted(range(len(s)), key=lambda i: (-s[i], codes[i]))
        r = np.empty(len(s))
        for pos, i in enumerate(order):
            r[i] = pos + 1
        return r

    def scores(self, query: str) -> np.ndarray:
        codes = [d.code for d in self.docs]
        parts = [c.scores(query) for c in self.components]
        if self.method == "rrf":
            return sum(w / (self.k + self._ranks(p, codes)) for w, p in zip(self.weights, parts))
        out = np.zeros(len(self.docs))
        for w, p in zip(self.weights, parts):
            lo, hi = float(p.min()), float(p.max())
            out += w * ((p - lo) / (hi - lo) if hi > lo else np.zeros_like(p))
        return out

    def search(self, query: str, k: int = 10) -> list[Hit]:
        return _top(self.docs, self.scores(query), k)

    def abstention_score(self, query: str) -> float:
        return float(self.components[self._abst].scores(query).max())
