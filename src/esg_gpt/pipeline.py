"""Full pipeline: question -> parse -> indicator retrieval (+abstention) -> Evidence Package -> prompt ->
LLM -> parse JSON answer -> grounding check. The LLM is optional (`llm=None` runs everything up to the
evidence package), and any object with `chat(messages, schema) -> LLMResponse`-like output can be injected,
so tests use a stub. Nothing here computes a number the LLM could not also have been given."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

from esg_gpt import config
from esg_gpt.evidence.builder import EvidenceBuilder
from esg_gpt.evidence.models import EvidencePackage
from esg_gpt.generation import prompt as P
from esg_gpt.generation.grounding import GroundingResult, check_answer
from esg_gpt.query.parser import QueryParser


@dataclass
class IndicatorChoice:
    code: str | None
    score: float | None
    abstained: bool
    alternatives: list[dict] = field(default_factory=list)
    candidates: list[dict] = field(default_factory=list)
    query_used: str = ""
    status: str = "select"              # select | ambiguous | abstain (policy v2); v1 only uses select | abstain
    margin: float | None = None


@dataclass
class PipelineResult:
    question: str
    package: EvidencePackage
    choice: IndicatorChoice
    answer: str | None = None
    numbers_used: list[str] | None = None
    json_valid: bool | None = None
    grounding: GroundingResult | None = None
    llm: dict[str, Any] | None = None
    prompt_version: str = P.PROMPT_VERSION
    timings_s: dict[str, float] = field(default_factory=dict)
    error: str | None = None


class IndicatorSelector:
    """Retrieval policy v1: top hit unless its score is below the dev-chosen threshold."""

    def __init__(self, retriever=None, threshold: float = config.RETRIEVAL_ABSTAIN_THRESHOLD,
                 n_alternatives: int = config.N_ALTERNATIVES) -> None:
        if retriever is None:
            from esg_gpt.retrieval.documents import load_documents
            from esg_gpt.retrieval.embedding import EmbeddingRetriever
            retriever = EmbeddingRetriever(load_documents("full"), config.RETRIEVER_MODEL, include_meta=False,
                                           query_prefix=config.RETRIEVER_QUERY_PREFIX)
        self.retriever, self.threshold, self.n_alt = retriever, threshold, n_alternatives
        self._names = {}
        try:
            from esg_gpt.retrieval.documents import load_documents
            self._names = {d.code: d.name for d in load_documents("full")}
        except Exception:  # pragma: no cover - names are only for display
            pass

    def select(self, parsed) -> IndicatorChoice:
        # the parser's indicator phrase is what the retriever was designed for; fall back to the whole question
        q = parsed.indicator_phrase or parsed.question
        hits = self.retriever.search(q, k=1 + self.n_alt)
        cands = [{"code": h.code, "name": self._names.get(h.code), "score": round(float(h.score), 4)} for h in hits]
        if not hits or hits[0].score < self.threshold:
            return IndicatorChoice(None, hits[0].score if hits else None, True, [], cands, q)
        return IndicatorChoice(hits[0].code, float(hits[0].score), False,
                               [{"code": c["code"], "name": c["name"]} for c in cands[1:]], cands, q)


class IndicatorSelectorV2:
    """Selection policy v2 (retrieval/selection.py): mean of phrase and sentence scores, abstain / ambiguous / select."""

    def __init__(self, retriever=None, t: float = config.SELECTION_ABSTAIN_THRESHOLD,
                 m: float = config.SELECTION_AMBIGUITY_MARGIN) -> None:
        from esg_gpt.retrieval.documents import load_documents
        docs = load_documents("full")
        if retriever is None:
            from esg_gpt.retrieval.embedding import EmbeddingRetriever
            retriever = EmbeddingRetriever(docs, config.RETRIEVER_MODEL, include_meta=False,
                                           query_prefix=config.RETRIEVER_QUERY_PREFIX)
        self.retriever, self.t, self.m = retriever, t, m
        self.codes, self.names = [d.code for d in docs], {d.code: d.name for d in docs}

    def select(self, parsed) -> IndicatorChoice:
        from esg_gpt.retrieval.selection import decide
        phrase = parsed.indicator_phrase or parsed.question
        scores = (self.retriever.scores(phrase) + self.retriever.scores(parsed.question)) / 2
        d = decide(scores, self.codes, self.names, phrase, parsed.question, self.t, self.m)
        alts = [{"code": c["code"], "name": c["name"]} for c in d.candidates[1:]] if d.status != "abstain" else []
        return IndicatorChoice(d.code, d.score, d.status == "abstain", alts if d.status == "ambiguous" else [],
                               d.candidates, phrase, d.status, d.margin)


class Pipeline:
    def __init__(self, selector: IndicatorSelector | None = None, builder: EvidenceBuilder | None = None,
                 parser: QueryParser | None = None, llm=None, prompt_version: str = P.PROMPT_VERSION) -> None:
        self.parser, self.builder, self.llm = parser or QueryParser(), builder or EvidenceBuilder(), llm
        self.selector = selector or IndicatorSelector()
        self.prompt_version = prompt_version

    def run(self, question: str) -> PipelineResult:
        t: dict[str, float] = {}
        t0 = time.perf_counter()
        parsed = self.parser.parse(question)
        t["parse"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        choice = self.selector.select(parsed)
        t["retrieve"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        match = {"ambiguous": "ambiguous", "select": "confident"}.get(choice.status) if choice.code else None
        pkg = self.builder.build(parsed, choice.code, alternatives=choice.alternatives,
                                 retrieval_candidates=choice.candidates, indicator_match=match)
        t["evidence"] = time.perf_counter() - t0
        res = PipelineResult(question, pkg, choice, timings_s=t, prompt_version=self.prompt_version)
        if self.llm is None:
            return res
        t0 = time.perf_counter()
        try:
            r = self.llm.chat(P.build_messages(pkg, version=self.prompt_version), schema=P.RESPONSE_SCHEMA)
        except Exception as e:  # LLMError, connection problems: recorded, never hidden
            res.error = f"{type(e).__name__}: {e}"
            return res
        t["generate"] = time.perf_counter() - t0
        res.llm = {"model": r.model, "digest": r.model_digest, "parameters": r.parameters,
                   "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens, "latency_s": r.latency_s}
        try:
            obj = json.loads(r.text)
            res.answer, res.numbers_used, res.json_valid = str(obj["answer"]), list(obj.get("numbers_used", [])), True
        except (ValueError, KeyError, TypeError):
            res.answer, res.json_valid = r.text, False      # keep the raw text; the checker still runs on it
        res.grounding = check_answer(res.answer, pkg)
        return res
