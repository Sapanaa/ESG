"""Baseline / ablation systems from docs/thesis-roadmap.md section 2 (same model, same JSON output schema).

  A   no retrieval, no data, question only                      (ungrounded baseline)
  B0  structured retrieval, RAW rows only, LLM must do the arithmetic and may calculate
  B1  structured retrieval + deterministic results, as a flat text dump: no Evidence Package structure
      (no answerability status, no data-quality block, no notes/warnings, no known-gap flags)
  B   full system (pipeline.py, prompt answer-v1)
B0 and B1 reuse the pipeline's own retrieval and builder, so differences isolate (B0 vs B) deterministic analytics and
(B1 vs B) the Evidence Package. A2 (LLM with browsing) is NOT implemented. Any prompt change must bump the version."""
from __future__ import annotations

import json

from esg_gpt.evidence.models import EvidencePackage

VERSIONS = {"A": "baseline-A-v1", "B0": "baseline-B0-v1", "B1": "baseline-B1-v1", "B1m": "baseline-B1m-v1",
            **{f"B1m_{f}": f"baseline-B1m-{f}-v1" for f in ("status", "coverage", "notes", "indicator", "all")}}
OUTPUT = 'OUTPUT: a JSON object {"answer": "<text>", "numbers_used": ["<each number exactly as you wrote it>"]}.'

SYSTEM_A = ("You answer questions about World Bank ESG (environmental, social, governance) indicator data for countries. "
            "Answer concisely in 2-5 sentences. If you do not know a value, say so. " + OUTPUT)
SYSTEM_B0 = ("You answer questions about World Bank ESG indicators. You receive the indicator and the raw observations "
             "(JSON). Use only these observations; calculate any change, difference, average or ranking yourself and round "
             "to one decimal. Name the indicator, country and years. If the data do not cover the request, say so. "
             "Answer concisely in 2-5 sentences. " + OUTPUT)
SYSTEM_B1 = ("You answer questions about World Bank ESG indicators from the data below. Use only numbers shown there; do "
             "not calculate new numbers. Name the indicator, country and years. Answer concisely in 2-5 sentences. " + OUTPUT)
# B1m = B1's flat data dump with the SAME rules as answer-v1 (generation/prompt.py), so the only remaining difference to
# B is the Evidence Package itself (status, data-quality notes, definition/pillar fields). Rules 1,2,3,6,8 are copied from
# answer-v1; rule 4 is stated as behaviour (B must be told the status, B1m must infer it from the data); rule 5 drops the
# "definition is null" field reference; rule 7 (pillar / Framework) is omitted because no such information is shown.
SYSTEM_B1M = """You are ESG-GPT, an assistant that explains World Bank ESG indicator data.
You receive DATA computed by software. Write the answer from it and nothing else.

RULES
1. Use ONLY numbers that appear in the data. Copy each number exactly as written. \
Never calculate, round, estimate, convert, average, or interpolate anything yourself. If a number you would \
like to state is not in the data, do not state it.
2. Always name the indicator, the country, and the actual year of each value. If the years shown differ from \
the requested years, say which years were actually available.
3. Use the stated unit. For indicators in percent, a difference or change in "percentage points" is not a \
"percent" change; use the data's labels and do not mix them.
4. If the data cover the request, answer directly and briefly. If they cover only part of it, answer what they support \
and clearly say what is missing. If there are no values for the requested country or period, say there is no data and \
give the years that are shown, if any; do not guess a value. If the question is ambiguous (for example a country name \
that could mean two countries), do not answer; ask one short question. If no indicator in the data matches the question, \
say the dataset has no matching indicator; do not answer from general knowledge.
5. Do not describe what the indicator measures beyond its name and unit unless the data state it.
6. Describe change and ranking only as the data give them (including ties). Do not explain \
causes, give forecasts, or add outside facts or opinions. Do not call countries "best" or "worst".
7. Be concise: 2-5 sentences, plain text, no markdown tables.

""" + OUTPUT

MAX_ROWS = 400


def messages_a(question: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_A}, {"role": "user", "content": f"QUESTION: {question}"}]


def _raw_rows(pkg: EvidencePackage, repo) -> list[dict]:
    """All observations behind the answer (not capped at 40); ranking uses the full unranked cross-section."""
    if pkg.statistics.ranking is not None:
        cs = repo.get_cross_section(pkg.indicator.code, pkg.statistics.ranking.year)
        return [{"country": r.country, "year": cs.year, "value": round(r.value, 4)}
                for r in sorted(cs.rows, key=lambda r: r.country)]
    return [{"country": o.country, "year": o.year, "value": round(o.value, 4)} for o in pkg.observations]


def messages_b0(pkg: EvidencePackage, repo) -> list[dict]:
    ev = {"indicator": None, "observations": _raw_rows(pkg, repo)[:MAX_ROWS]}
    if pkg.indicator:
        ev["indicator"] = {"name": pkg.indicator.name, "unit": pkg.indicator.unit}
    return [{"role": "system", "content": SYSTEM_B0},
            {"role": "user", "content": f"QUESTION: {pkg.question}\n\nDATA:\n"
             + json.dumps(ev, separators=(",", ":"), ensure_ascii=False)}]


def messages_b1(pkg: EvidencePackage, repo, system: str = SYSTEM_B1) -> list[dict]:
    lines: list[str] = []
    if pkg.indicator:
        lines.append(f"Indicator: {pkg.indicator.name} (unit: {pkg.indicator.unit})")
    st = pkg.statistics
    for c in st.per_country:
        if c.latest:
            lines.append(f"{c.country} latest value: {c.latest.display} ({c.latest.year})")
        if c.change:
            ch = c.change
            if ch.start and ch.end:
                lines.append(f"{c.country} change {ch.start.year} to {ch.end.year}: {ch.abs_change_display}"
                             + (f" (percentage points)" if ch.pp_change_display else "")
                             + (f", {ch.pct_change_display}%" if ch.pct_change_display else ""))
        if c.summary:
            lines.append(f"{c.country} {c.summary.start_year}-{c.summary.end_year}: mean {c.summary.mean_display}, "
                         f"median {c.summary.median_display}, n={c.summary.n_obs}")
    if st.comparison:
        lines.append(f"Difference at {st.comparison.common_year}: {st.comparison.difference_first_minus_second_display}")
    if st.ranking:
        lines.append(f"Ranking {st.ranking.year} ({st.ranking.order}):")
        lines += [f"{r.rank}. {r.country}: {r.display}" for r in st.ranking.rows]
    rows = _raw_rows(pkg, repo) if st.ranking is None else []
    lines += [f"{r['country']} {r['year']}: {r['value']}" for r in rows[:MAX_ROWS]]
    return [{"role": "system", "content": system},
            {"role": "user", "content": f"QUESTION: {pkg.question}\n\nDATA:\n" + "\n".join(lines)}]


def messages_b1m(pkg: EvidencePackage, repo) -> list[dict]:
    return messages_b1(pkg, repo, system=SYSTEM_B1M)


# ---- Evidence Package field ablation (add ONE field group back to B1m; B1m system prompt is identical for all) ---------
FIELD_GROUPS = ("status", "coverage", "notes", "indicator")


def _year_list(ys: list[int]) -> str:
    return ", ".join(map(str, ys)) if ys else "none"


def field_lines(pkg: EvidencePackage, groups: set[str]) -> list[str]:
    """Text rendering of Evidence Package fields. status = label only (its reason text carries the available range, so the
    reason is part of `coverage`); coverage = per-country observed range and missing years, the status reason, warnings,
    ambiguous/unavailable countries; notes = tie/change/comparison/ranking notes; indicator = pillar, Framework membership,
    missing-definition flag."""
    out: list[str] = []
    dq, st = pkg.data_quality, pkg.statistics
    if "status" in groups:
        out.append(f"STATUS: {pkg.answerability}")
    if "coverage" in groups:
        if pkg.answerability_reason:
            out.append(f"STATUS DETAIL: {pkg.answerability_reason}")
        for c in dq.per_country:
            rng = f"{c.first_year}-{c.last_year}" if c.first_year else "none"
            out.append(f"COVERAGE {c.country}: {c.status}; observed years in dataset {rng}; values in request: {c.n_observed}; "
                       f"missing years in request: {_year_list(c.missing_years)}")
        out += [f"WARNING: {w}" for w in dq.warnings]
        out += [f"AMBIGUOUS COUNTRY: '{a['text']}' could be {', '.join(a['candidates'])}" for a in dq.ambiguous_countries]
        out += [f"UNAVAILABLE ENTITY: '{u['text']}' ({u['reason']})" for u in dq.unavailable_countries]
    if "notes" in groups:
        notes = [n for c in st.per_country if c.change for n in c.change.notes]
        notes += st.comparison.notes if st.comparison else []
        notes += st.ranking.notes if st.ranking else []
        out += [f"NOTE: {n}" for n in notes]
    if "indicator" in groups and pkg.indicator:
        i = pkg.indicator
        out.append(f"INDICATOR INFO: pillar {i.pillar or 'none'}; "
                   f"{'part of' if i.in_framework else 'not part of'} the World Bank ESG Framework; "
                   f"{'definition: ' + i.definition if i.definition else 'no definition text available'}")
    return out


def messages_b1m_plus(pkg: EvidencePackage, repo, groups: set[str]) -> list[dict]:
    base = messages_b1m(pkg, repo)
    extra = field_lines(pkg, groups)
    if extra:
        base[1]["content"] = base[1]["content"].replace("\n\nDATA:\n", "\n\nINFO:\n" + "\n".join(extra) + "\n\nDATA:\n", 1)
    return base
