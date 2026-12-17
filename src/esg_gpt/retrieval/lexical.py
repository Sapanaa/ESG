"""Lexical retrievers: BM25 (word level) and TF-IDF over character n-grams.

BM25 is implemented here (about 30 lines) instead of imported so the scoring is fully transparent
for the thesis. Tokenisation: lower-case, alphanumeric tokens, a short stop list, and an optional
plural-only stemmer (no aggressive stemming: "emissions" -> "emission", "countries" -> "country").
"""
from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
from pydantic import BaseModel
from sklearn.feature_extraction.text import TfidfVectorizer

from esg_gpt.retrieval.documents import IndicatorDoc

STOP = frozenset("""the of a an in on to for and or is are was were how what do does did that this it by with as at be
from have has which who whom there their they them you your me my we our us""".split())
_TOKEN = re.compile(r"[a-z0-9]+")


def stem_plural(t: str) -> str:
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 4 and t.endswith("sses"):
        return t[:-2]
    if len(t) > 3 and t.endswith("s") and not t.endswith(("ss", "us", "is")):
        return t[:-1]
    return t


def tokenize(text: str, stem: bool = False) -> list[str]:
    toks = [t for t in _TOKEN.findall(text.lower()) if t not in STOP]
    return [stem_plural(t) for t in toks] if stem else toks


class Hit(BaseModel):
    code: str
    score: float
    rank: int


class BM25Retriever:
    def __init__(self, docs: list[IndicatorDoc], k1: float = 1.5, b: float = 0.75, stem: bool = False,
                 include_meta: bool = True, name_weight: int = 1) -> None:
        self.docs, self.k1, self.b, self.stem = docs, k1, b, stem
        self.name = f"bm25(k1={k1},b={b},stem={stem},meta={include_meta},name_w={name_weight})"
        self._tf: list[Counter] = []
        for d in docs:
            toks = tokenize(d.text(include_meta), stem) + tokenize(d.name, stem) * (name_weight - 1)
            self._tf.append(Counter(toks))
        self._len = np.array([sum(c.values()) for c in self._tf], dtype=float)
        self._avg = float(self._len.mean())
        n = len(docs)
        df = Counter(t for c in self._tf for t in c)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        q = tokenize(query, self.stem)
        out = np.zeros(len(self.docs))
        for i, tf in enumerate(self._tf):
            norm = self.k1 * (1 - self.b + self.b * self._len[i] / self._avg)
            for t in set(q):
                f = tf.get(t, 0)
                if f:
                    out[i] += self._idf[t] * f * (self.k1 + 1) / (f + norm)
        return out

    def search(self, query: str, k: int = 10) -> list[Hit]:
        return _top(self.docs, self.scores(query), k)


class TfidfCharRetriever:
    """Cosine similarity over TF-IDF of character n-grams (robust to morphology and small typos)."""

    def __init__(self, docs: list[IndicatorDoc], ngram: tuple[int, int] = (3, 5), include_meta: bool = True) -> None:
        self.docs = docs
        self.name = f"tfidf-char(ngram={ngram[0]}-{ngram[1]},meta={include_meta})"
        self._vec = TfidfVectorizer(analyzer="char_wb", ngram_range=ngram, sublinear_tf=True, lowercase=True)
        self._m = self._vec.fit_transform([d.text(include_meta) for d in docs])

    def scores(self, query: str) -> np.ndarray:
        q = self._vec.transform([query])
        return (self._m @ q.T).toarray().ravel()

    def search(self, query: str, k: int = 10) -> list[Hit]:
        return _top(self.docs, self.scores(query), k)


def _top(docs: list[IndicatorDoc], s: np.ndarray, k: int) -> list[Hit]:
    # ties broken by indicator code so results are deterministic
    order = sorted(range(len(docs)), key=lambda i: (-s[i], docs[i].code))[:k]
    return [Hit(code=docs[i].code, score=float(s[i]), rank=r + 1) for r, i in enumerate(order)]
