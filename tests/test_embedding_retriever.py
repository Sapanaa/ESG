"""Embedding retriever logic, tested with a stub model (no download, fully deterministic)."""
import hashlib

import numpy as np
import pytest

from esg_gpt.retrieval import embedding
from esg_gpt.retrieval.documents import IndicatorDoc
from esg_gpt.retrieval.embedding import EmbeddingRetriever


class StubModel:
    """Hashing bag-of-words embedder: shared words -> higher cosine. Records what it was asked to encode."""
    def __init__(self):
        self.calls = []

    def encode(self, texts, normalize_embeddings=True, **kw):
        self.calls.append(list(texts))
        out = np.zeros((len(texts), 64))
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % 64] += 1
        n = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(n == 0, 1, n)


def doc(code, name, group="g"):
    return IndicatorDoc(code=code, name=name, pillar="P", group=group, unit=None, definition=None, in_framework=True)


DOCS = [doc("A", "life expectancy at birth"), doc("B", "forest area share"), doc("C", "unemployment rate total")]


@pytest.fixture
def retr(monkeypatch, tmp_path):
    stub = StubModel()
    monkeypatch.setitem(embedding._MODELS, "stub/model", stub)
    monkeypatch.setattr(embedding.config, "PROCESSED", tmp_path)
    r = EmbeddingRetriever(DOCS, "stub/model", include_meta=False, query_prefix="Q: ")
    return r, stub


def test_ranks_by_cosine_and_is_deterministic(retr):
    r, _ = retr
    top = r.search("expectancy birth life", k=3)
    assert [h.code for h in top][0] == "A" and [h.rank for h in top] == [1, 2, 3]
    assert top[0].score >= top[1].score >= top[2].score
    assert [h.code for h in r.search("forest", 3)] == [h.code for h in r.search("forest", 3)]


def test_query_prefix_applied_and_queries_cached(retr):
    r, stub = retr
    r.search("forest area", 1)
    r.search("forest area", 1)
    qcalls = [c for c in stub.calls if len(c) == 1]
    assert qcalls == [["Q: forest area"]]                       # prefix used, encoded once


def test_document_embeddings_are_cached_on_disk(monkeypatch, tmp_path):
    stub = StubModel()
    monkeypatch.setitem(embedding._MODELS, "stub/model", stub)
    monkeypatch.setattr(embedding.config, "PROCESSED", tmp_path)
    EmbeddingRetriever(DOCS, "stub/model", include_meta=False)
    EmbeddingRetriever(DOCS, "stub/model", include_meta=False)
    doc_calls = [c for c in stub.calls if len(c) == len(DOCS)]
    assert len(doc_calls) == 1 and list((tmp_path / "embeddings").glob("*.npy"))


def test_meta_changes_document_text_and_cache_key(monkeypatch, tmp_path):
    stub = StubModel()
    monkeypatch.setitem(embedding._MODELS, "stub/model", stub)
    monkeypatch.setattr(embedding.config, "PROCESSED", tmp_path)
    EmbeddingRetriever(DOCS, "stub/model", include_meta=False)
    EmbeddingRetriever(DOCS, "stub/model", include_meta=True)
    assert len(list((tmp_path / "embeddings").glob("*.npy"))) == 2
