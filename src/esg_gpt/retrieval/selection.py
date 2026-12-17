"""Indicator selection policy v2: three outcomes instead of 'top hit unless below a threshold'.

  ABSTAIN    top score < t               -> no matching indicator
  AMBIGUOUS  top1 - top2 < m             -> use the top candidate but DISCLOSE the close alternatives (answer-v2 rule 9)
  SELECT     otherwise
Query strategy 'mean': the score vectors of the parser's indicator phrase and of the whole question are averaged, so a bad
phrase (filler words, a lone stop word) is corrected by the sentence and vice versa. The margin carries most of the signal:
on dev it predicts a wrong top-1 with AUROC 0.92 against 0.68 for the top score (script 18, build-log step 29)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from esg_gpt import config


@dataclass
class Decision:
    status: str                         # select | ambiguous | abstain
    code: str | None
    score: float
    margin: float
    candidates: list[dict] = field(default_factory=list)      # top-3: code, name, score
    query_phrase: str = ""
    query_sentence: str = ""


def decide(scores: np.ndarray, codes: list[str], names: dict[str, str], phrase: str, sentence: str,
           t: float = config.SELECTION_ABSTAIN_THRESHOLD, m: float = config.SELECTION_AMBIGUITY_MARGIN) -> Decision:
    i = np.argsort(-scores)[:3]
    cand = [{"code": codes[j], "name": names.get(codes[j]), "score": round(float(scores[j]), 4)} for j in i]
    s1, margin = float(scores[i[0]]), float(scores[i[0]] - scores[i[1]])
    if s1 < t:
        return Decision("abstain", None, s1, margin, cand, phrase, sentence)
    if margin < m:
        return Decision("ambiguous", cand[0]["code"], s1, margin, cand, phrase, sentence)
    return Decision("select", cand[0]["code"], s1, margin, cand, phrase, sentence)
