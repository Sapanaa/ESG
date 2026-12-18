"""Grounding checker: every number in an answer must come from the Evidence Package.

Deterministic, no LLM. Extracts the numbers written in the answer text and compares them with the numbers
the model was shown (`allowed_numbers()` plus numbers inside the evidence's notes/warnings/reason strings).

Classification of each number found:
  grounded        value equals an allowed number (compared on the absolute value; sign errors are NOT detected)
  rounded         not allowed, but equals an allowed number after rounding to fewer decimals ("31" for 31.3)
  ungrounded      neither: a fabricated or self-computed number
Strict pass = no rounded/ungrounded numbers; lenient pass = no ungrounded numbers.

Text that is not a quoted data value is removed first: indicator code and name, country names, ISO3 codes.
Limits (documented): sign flips, wrong attribution of a real number to the wrong country/year, number words
("thirty"), and scale words ("million") are not caught here; the benchmark's numeric metrics cover those.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from esg_gpt.evidence.models import EvidencePackage

NUM_RE = re.compile(r"(?<![\w.])[-+−]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])[-+−]?\d+(?:\.\d+)?")
EPS = 1e-9


@dataclass
class GroundingResult:
    numbers: list[str] = field(default_factory=list)
    grounded: list[str] = field(default_factory=list)
    rounded: list[str] = field(default_factory=list)
    ungrounded: list[str] = field(default_factory=list)

    @property
    def strict_pass(self) -> bool:
        return not self.rounded and not self.ungrounded

    @property
    def lenient_pass(self) -> bool:
        return not self.ungrounded


def _value(tok: str) -> float:
    return float(tok.replace(",", "").replace("−", "-").lstrip("+"))


def _strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from _strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from _strings(v)


def allowed_values(pkg: EvidencePackage, max_observations: int = 40) -> set[float]:
    vals = {abs(v) for v in pkg.allowed_numbers(max_observations)}
    for s in _strings(pkg.llm_view(max_observations)):          # numbers inside notes, warnings, reasons
        vals |= {abs(_value(t)) for t in NUM_RE.findall(s)}
    return vals


def _strip_non_data(text: str, pkg: EvidencePackage) -> str:
    """Remove names and codes that legitimately contain digits (not quoted data values)."""
    drop: list[str] = []
    if pkg.indicator:
        drop += [pkg.indicator.code, pkg.indicator.name]
    drop += [c.name for c in pkg.countries] + [c.iso3 for c in pkg.countries]
    for d in sorted(filter(None, drop), key=len, reverse=True):
        text = re.sub(re.escape(d), " ", text, flags=re.IGNORECASE)
    return text


def _is_rounded(v: float, allowed: set[float]) -> bool:
    for a in allowed:
        for nd in (0, 1, 2):
            if abs(round(a, nd) - v) < EPS and abs(a - v) > EPS and a != 0:
                return True
    return False


def check_answer(answer: str, pkg: EvidencePackage, max_observations: int = 40) -> GroundingResult:
    allowed = allowed_values(pkg, max_observations)
    res = GroundingResult()
    for tok in NUM_RE.findall(_strip_non_data(answer, pkg)):
        v = abs(_value(tok))
        res.numbers.append(tok)
        if any(abs(v - a) < EPS for a in allowed):
            res.grounded.append(tok)
        elif _is_rounded(v, allowed):
            res.rounded.append(tok)
        else:
            res.ungrounded.append(tok)
    return res
