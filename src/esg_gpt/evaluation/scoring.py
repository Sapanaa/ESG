"""Deterministic scoring of one answer against the benchmark gold (`expected_answer`).

Everything here is rule-based and documented; none of it is verified against the portal (gold_verified=False).

Number matching (both modes compare ABSOLUTE values, so sign errors are not caught):
  lenient: the number in the answer equals the gold value rounded to the answer's own number of decimals
  strict:  as lenient, and at least as precise as the display format (>=1000: 0 dp, >=10: 1 dp, else 2 dp), capped at
           the gold value's own exact precision
Question kinds from gold: values (numeric facts), ranking (top-1 value AND top-1 country name required, all listed
values counted in recall), abstain (no data / out of scope / definition missing): correct = refusal wording AND no
number outside the allowed set. Refusal wording is a keyword heuristic (REFUSAL_RE), inspect its failures by hand."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from esg_gpt.evidence.formatting import fmt
from esg_gpt.generation.grounding import NUM_RE, _value

REFUSAL_RE = re.compile(
    r"\bno (data|observations?|indicator|matching|information|definition|available|relevant)\b|\bno\b[^.]{0,60}\b(data|observations?)\b|\bnot (available|contain\w*|include\w*|"
    r"have|provid\w*|found|covered)\b|\bonly (lists|shows|contains|includes)\b|\bdoes not\b|\bdoesn't\b|\bunavailable\b|\bcannot\b|\bcan't\b|\bunable\b|\bnot able\b|"
    r"\bdon't (know|have)\b|\bdo not (know|have)\b", re.I)


@dataclass
class Expected:
    kind: str                                   # values | ranking | abstain
    facts: list[tuple[str, float, bool]] = field(default_factory=list)   # (label, value, required)
    names: list[str] = field(default_factory=list)                       # country names that must appear (ranking top-1)
    years: list[int] = field(default_factory=list)


@dataclass
class AnswerScore:
    kind: str
    recall: float | None = None                 # share of REQUIRED facts found (lenient)
    facts_strict: bool | None = None
    facts_lenient: bool | None = None
    names_ok: bool | None = None
    years_named: bool | None = None
    refusal: bool | None = None
    correct_strict: bool = False
    correct_lenient: bool = False


def _decimals(tok: str) -> int:
    return len(tok.split(".")[1]) if "." in tok else 0


def _fmt_decimals(g: float) -> int:
    """Precision a strict answer needs: the display format's, but never more than the gold value itself has (gold is
    stored to 4 dp), so 3.5 (exact) is not penalised for lacking a second decimal."""
    shown = _decimals(fmt(abs(g)).replace(",", ""))
    exact = len(f"{abs(g):.4f}".rstrip("0").split(".")[1]) if "." in f"{abs(g):.4f}" else 0
    return min(shown, exact)


def answer_numbers(text: str) -> list[tuple[float, int]]:
    return [(abs(_value(t)), _decimals(t.replace(",", ""))) for t in NUM_RE.findall(text)]


def matches(g: float, nums: list[tuple[float, int]], strict: bool) -> bool:
    fd = _fmt_decimals(g)
    return any(abs(round(abs(g), d) - v) < 1e-9 and (d >= fd or not strict) for v, d in nums)


def expected_from_gold(row, countries: dict[str, str]) -> Expected:
    exp = json.loads(row.expected_answer)
    if exp.get("answerable") is False or "indicator_name" in exp:
        return Expected("abstain")
    if "top" in exp:
        top = exp["top"]
        facts = [(f"top{i + 1}", t["value"], i == 0) for i, t in enumerate(top)]
        return Expected("ranking", facts, names=[countries.get(top[0]["iso3"], top[0]["iso3"])] if top else [],
                        years=[exp["year"]] if exp.get("year") else [])
    facts: list[tuple[str, float, bool]] = []
    years: set[int] = set()
    for iso, d in exp.items():
        if not isinstance(d, dict):                      # top-level scalar such as difference_first_minus_second
            if isinstance(d, (int, float)):
                facts.append((iso, float(d), False))     # optional: the question may only ask which is higher
            continue
        if d.get("available") is False:
            return Expected("abstain")
        for k in ("value", "start_value", "end_value", "abs_change", "mean"):
            if d.get(k) is not None:
                facts.append((f"{iso}.{k}", d[k], True))
        if d.get("pct_change") is not None:
            facts.append((f"{iso}.pct_change", d["pct_change"], False))
        years |= {int(d[k]) for k in ("year", "start_year", "end_year") if d.get(k)}
    return Expected("values", facts, years=sorted(years))


def score_answer(answer: str | None, exp: Expected, unsupported_lenient: list[str]) -> AnswerScore:
    """`unsupported_lenient`: numbers in the answer that are not in the gold-indicator evidence (and not in the question)."""
    text = answer or ""
    s = AnswerScore(exp.kind)
    nums = answer_numbers(text)
    if exp.kind == "abstain":
        s.refusal = bool(REFUSAL_RE.search(text))
        s.correct_strict = s.correct_lenient = s.refusal and not unsupported_lenient
        return s
    req = [(g, r) for _, g, r in exp.facts if r]
    ok_l = [matches(g, nums, False) for g, _ in req]
    ok_s = [matches(g, nums, True) for g, _ in req]
    s.recall = sum(ok_l) / len(ok_l) if ok_l else None
    s.facts_lenient, s.facts_strict = all(ok_l), all(ok_s)
    s.names_ok = all(n.lower() in text.lower() for n in exp.names) if exp.names else None
    s.years_named = all(str(y) in text for y in exp.years) if exp.years else None
    names = s.names_ok is not False
    s.correct_lenient = s.facts_lenient and names
    s.correct_strict = s.facts_strict and names
    return s
