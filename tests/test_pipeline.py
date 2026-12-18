import json
from types import SimpleNamespace

from esg_gpt.pipeline import IndicatorSelector, Pipeline
from esg_gpt.retrieval.lexical import Hit


class FakeRetriever:
    def __init__(self, code, score):
        self.code, self.score = code, score

    def search(self, q, k=10):
        return [Hit(code=self.code, score=self.score, rank=1), Hit(code="SP.DYN.LE00.IN", score=0.5, rank=2)][:k]


class FakeLLM:
    def __init__(self, text):
        self.text = text

    def chat(self, messages, schema=None):
        return SimpleNamespace(text=self.text, model="fake", model_digest=None, parameters={}, prompt_tokens=1,
                               completion_tokens=1, latency_s=0.0)


def pipe(code="EG.FEC.RNEW.ZS", score=0.9, llm=None):
    return Pipeline(selector=IndicatorSelector(FakeRetriever(code, score)), llm=llm)


Q = "What was Portugal's renewable energy consumption in 2020?"


def test_without_llm_stops_at_evidence():
    r = pipe().run(Q)
    assert r.package.answerability == "answerable" and r.answer is None and r.choice.code == "EG.FEC.RNEW.ZS"


def test_low_score_abstains():
    r = pipe(score=0.3).run(Q)
    assert r.choice.abstained and r.package.answerability == "no_matching_indicator"


def test_grounded_answer_end_to_end():
    r = pipe(llm=FakeLLM(json.dumps({"answer": "Portugal's renewable share was 31.3% in 2020.",
                                     "numbers_used": ["31.3"]}))).run(Q)
    assert r.json_valid and r.grounding.strict_pass


def test_fabricated_number_is_flagged():
    r = pipe(llm=FakeLLM(json.dumps({"answer": "It was 40.2% in 2020.", "numbers_used": []}))).run(Q)
    assert r.grounding.ungrounded == ["40.2"]


def test_invalid_json_is_recorded_not_hidden():
    r = pipe(llm=FakeLLM("It was 31.3 in 2020")).run(Q)
    assert r.json_valid is False and r.answer == "It was 31.3 in 2020" and r.grounding.strict_pass


def test_llm_failure_recorded():
    class Boom:
        def chat(self, *a, **k):
            raise RuntimeError("down")
    r = pipe(llm=Boom()).run(Q)
    assert r.error.startswith("RuntimeError") and r.answer is None


def test_selection_decide_three_outcomes():
    import numpy as np
    from esg_gpt.retrieval.selection import decide
    codes, names = ["A", "B", "C"], {"A": "a", "B": "b", "C": "c"}
    assert decide(np.array([0.9, 0.5, 0.4]), codes, names, "p", "s").status == "select"
    d = decide(np.array([0.80, 0.79, 0.4]), codes, names, "p", "s")
    assert d.status == "ambiguous" and d.code == "A" and d.candidates[1]["code"] == "B"
    assert decide(np.array([0.6, 0.3, 0.2]), codes, names, "p", "s").status == "abstain"


def test_prompt_v2_adds_only_rule_9_and_package_flag():
    from esg_gpt.generation.prompt import PROMPTS
    v1, v2 = PROMPTS["answer-v1"], PROMPTS["answer-v2"]
    assert "indicator_match" in v2 and "indicator_match" not in v1 and v2.count("OUTPUT:") == 1
    assert v2.replace(v2[v2.index("\n9. "):v2.index("\n\nOUTPUT:")], "") == v1


def test_ambiguous_choice_is_flagged_in_evidence():
    from esg_gpt.pipeline import IndicatorChoice
    class Sel:
        def select(self, parsed):
            return IndicatorChoice("EG.FEC.RNEW.ZS", 0.8, False, [{"code": "SP.DYN.LE00.IN", "name": "x"}], [], "q", "ambiguous", 0.01)
    r = Pipeline(selector=Sel()).run(Q)
    assert r.package.indicator_match == "ambiguous" and r.package.alternative_indicators
    assert r.package.llm_view()["indicator_match"] == "ambiguous"
