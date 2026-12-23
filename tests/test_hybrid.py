import numpy as np
import pytest

from esg_gpt.retrieval.documents import IndicatorDoc
from esg_gpt.retrieval.evaluate import top_scores
from esg_gpt.retrieval.hybrid import HybridRetriever
from esg_gpt.retrieval.lexical import Hit, _top


def doc(c):
    return IndicatorDoc(code=c, name=c, pillar=None, group=None, unit=None, definition=None, in_framework=True)


DOCS = [doc(c) for c in "ABCD"]


class Fake:
    """Retriever with fixed score vectors per query."""
    def __init__(self, table, name="fake", dense=False):
        self.docs, self._t, self.name = DOCS, table, name
        if dense:
            self.model_name = "stub"

    def scores(self, q):
        return np.array(self._t[q], dtype=float)

    def search(self, q, k=10):
        return _top(self.docs, self.scores(q), k)


def test_rrf_combines_ranks_not_scales():
    lex = Fake({"q": [100, 50, 1, 0]}, "lex")       # huge scale; ranks A,B,C,D
    den = Fake({"q": [0.1, 0.9, 0.8, 0.0]}, "den")  # tiny scale; ranks B,C,A,D
    h = HybridRetriever([lex, den], method="rrf", k=1)
    # A: 1/2+1/4=.75 ; B: 1/3+1/2=.833 ; C: 1/4+1/3=.583
    assert [x.code for x in h.search("q", 4)] == ["B", "A", "C", "D"]


def test_weights_shift_the_ranking():
    lex = Fake({"q": [3, 2, 1, 0]}, "lex")
    den = Fake({"q": [0, 1, 2, 3]}, "den")
    assert HybridRetriever([lex, den], [1, 0.01], "rrf").search("q", 1)[0].code == "A"
    assert HybridRetriever([lex, den], [0.01, 1], "rrf").search("q", 1)[0].code == "D"


def test_score_fusion_min_max_normalised():
    lex = Fake({"q": [10, 0, 5, 0]}, "lex")
    den = Fake({"q": [0.0, 1.0, 0.5, 0.0]}, "den")
    s = HybridRetriever([lex, den], [0.5, 0.5], "score").scores("q")
    assert s == pytest.approx([0.5, 0.5, 0.5, 0.0])


def test_constant_component_does_not_divide_by_zero():
    flat = Fake({"q": [1, 1, 1, 1]}, "flat")
    den = Fake({"q": [0.1, 0.9, 0.2, 0.3]}, "den")
    assert HybridRetriever([flat, den], method="score").search("q", 1)[0].code == "B"


def test_rejects_mismatched_documents_and_bad_args():
    other = Fake({"q": [1, 2]}, "o")
    other.docs = DOCS[:2]
    with pytest.raises(ValueError):
        HybridRetriever([Fake({"q": [1, 2, 3, 4]}), other])
    with pytest.raises(ValueError):
        HybridRetriever([Fake({"q": [1, 2, 3, 4]})], method="nope")
    with pytest.raises(ValueError):
        HybridRetriever([Fake({"q": [1, 2, 3, 4]})], weights=[1, 2])


def test_abstention_uses_dense_component_cosine_not_fused_score():
    lex = Fake({"hi": [9, 0, 0, 0], "lo": [9, 0, 0, 0]}, "lex")
    den = Fake({"hi": [0.9, 0, 0, 0], "lo": [0.2, 0, 0, 0]}, "den", dense=True)
    h = HybridRetriever([lex, den], method="rrf")
    assert h.abstention_score("hi") == pytest.approx(0.9) and h.abstention_score("lo") == pytest.approx(0.2)
    # RRF top score is identical for both queries, so it could not separate them
    assert h.search("hi", 1)[0].score == pytest.approx(h.search("lo", 1)[0].score)
    assert list(top_scores(h, ["hi", "lo"])) == pytest.approx([0.9, 0.2])


def test_deterministic_ties():
    a = Fake({"q": [1, 1, 1, 1]}, "a")
    assert [x.code for x in HybridRetriever([a], method="rrf").search("q", 4)] == ["A", "B", "C", "D"]
