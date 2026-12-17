"""Rule-based query parser (no LLM).

Turns a question into a ParsedQuery using explicit, inspectable rules:
countries via CountryResolver, years via patterns, intent via an ordered rule list.

Intent priority (first match wins):
  definition > ranking > country_comparison > change > trend > average > summary
  > value_lookup (one year) > latest_value (default for a bare lookup)

Rules are deliberately simple so every parse can be explained and every failure categorised.
Words like "best"/"worst" are NOT used for ordering because their polarity depends on the
indicator (low mortality is good); only highest/lowest-type words set the order.
"""
from __future__ import annotations

import re

from esg_gpt.data.countries import CountryResolver, default_resolver
from esg_gpt.query.models import CountryMention, Intent, ParsedQuery

_NUM_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve fifteen twenty".split())}
_NUM_WORDS.update({"fifteen": 15, "twenty": 20, "twelve": 12, "eleven": 11})

YEAR_RE = re.compile(r"(?<![\d.])(1[89]\d\d|20\d\d)(?![\d%])")

DEFINITION_RE = re.compile(
    r"\bwhat\s+(does|do|is meant by)\b.*\b(measure|mean|capture|represent|indicate|cover|show)\b|"
    r"\bdefin(e|ition)\b|\bwhat is meant\b|\bexplain what\b|\bwhat does\b.*\bmean\b", re.I)
RANK_RE = re.compile(
    r"\btop\s+(\d+|[a-z]+)\b|\bbottom\s+(\d+|[a-z]+)\b|\brank(ing|ed|s)?\b|"
    r"\bwhich\s+(\d+\s+|[a-z]+\s+)?(countries|economies|nations)\b|"
    r"\b(countries|economies|nations)\s+(with|have|has|had)\s+the\s+(highest|lowest|most|least|fewest|largest|smallest)\b", re.I)
COMPARE_RE = re.compile(r"\bcompar(e|ed|es|ing|ison)\b|\bversus\b|\bvs\.?\b|\bdiffer(s|ence)?\b", re.I)
CHANGE_RE = re.compile(
    r"\bby how much\b|\bhow much (did|has|have|does|do|was|were)\b|\bpercent(age)?(\s|-)(point\s+)?change\b|"
    r"\bpercentage points?\b|\b(increase|decrease|rise|fall|drop|gain|decline)\s+(from|between)\b|"
    r"\bchange\s+between\b|\bhow much\b.*\b(change|increase|decrease|grow|rise|fall|improve)", re.I)
TREND_RE = re.compile(
    r"\btrends?\b|\bover time\b|\bevol(ve|ved|ution)\b|\bhow (has|have)\b|\bsince\b|\bhistory\b|"
    r"\bdevelop(ed|ment)\b|\bprogress\b|\bover the (last|past)\b|\bhistorical\b", re.I)
AVERAGE_RE = re.compile(r"\baverage\b|\bmean\b|\bmedian\b", re.I)
SUMMARY_RE = re.compile(
    r"\bhow (is|are|was|were)\b.*\bdoing\b|\boverview\b|\bsummar(y|ise|ize)\b|\bhow (green|clean|well)\b|"
    r"\btell me about\b|\bprofile\b|\bperformance\b", re.I)
LATEST_RE = re.compile(r"\blatest\b|\bmost recent\b|\bcurrent(ly)?\b|\bthese days\b|\bnowadays\b|\btoday\b|\bnow\b", re.I)
DESC_RE = re.compile(r"\b(highest|top|most|largest|greatest|biggest|maximum)\b", re.I)
ASC_RE = re.compile(r"\b(lowest|bottom|least|fewest|smallest|minimum)\b", re.I)
CHART_REQ_RE = re.compile(
    r"\b(?:(?:a|an|the|as|in|using|with)\s+)?(?:(?P<bar>bar|column)\s+(?:chart|graph|plot|diagram)s?|"
    r"(?P<line>line)\s+(?:chart|graph|plot)s?|(?:as|in|with)\s+(?P<bar2>bars))\b", re.I)
RELATIVE_PERIOD_RE = re.compile(r"\b(last|past|previous)\s+(\d+|[a-z]+)\s+(years?|decades?)\b", re.I)

STOP = set("""a an the of in on at for from to by with and or but as is are was were be been being do does did
has have had will would can could should what which who whom whose how when where why this that these those
it its into than then there their they them you your me my we our us about over under between since until
through during after before up down out off per via vs versus tell give show list me please also not no yes
many much more most less least any all each other some such only own same so too very just
change changed changes changing increase increased decrease decreased trend trends compare compared
comparison highest lowest top bottom rank ranking ranked best worst latest recent recently current currently
average mean median overview summary summarise summarize doing evolve evolved evolution percentage percent
countries country economies economy nations nation people live lived living day days year years time
measure measures measured capture captures represent represents indicate indicates definition define
make draw create plot chart graph visualize visualise display generate""".split())


def _years(text: str) -> tuple[int | None, int | None, list[str]]:
    warnings: list[str] = []
    found = [(int(m.group(1)), m.start()) for m in YEAR_RE.finditer(text)]
    if RELATIVE_PERIOD_RE.search(text) and not found:
        warnings.append("Relative period (e.g. 'last 10 years') is not resolved by the parser.")
    if not found:
        return None, None, warnings
    yrs = [y for y, _ in found]
    if len(set(yrs)) >= 2:
        if len(set(yrs)) > 2:
            warnings.append(f"More than two years mentioned {sorted(set(yrs))}; using the earliest and latest.")
        return min(yrs), max(yrs), warnings
    y, pos = found[0]
    before = text[:pos].lower().rstrip()
    if re.search(r"\b(since|from|after|starting|beginning)$", before):
        return y, None, warnings
    if re.search(r"\b(until|till|through|thru|before|up to|to)$", before) or re.search(r"\bby$", before):
        return None, y, warnings
    return y, y, warnings


def _top_n(text: str) -> int | None:
    m = re.search(r"\b(?:top|bottom)\s+(\d+|[a-z]+)\b", text, re.I)
    if m:
        tok = m.group(1).lower()
        return int(tok) if tok.isdigit() else _NUM_WORDS.get(tok)
    m = re.search(r"\b(?:which|what)\s+(\d+|[a-z]+)\s+(?:countries|economies|nations)\b", text, re.I)
    if m:
        tok = m.group(1).lower()
        return int(tok) if tok.isdigit() else _NUM_WORDS.get(tok)
    m = re.search(r"\b(\d+)\s+(?:countries|economies|nations)\b", text, re.I)
    return int(m.group(1)) if m else None


def _indicator_phrase(tokens: list[str], spans: list[tuple[int, int]]) -> str | None:
    drop = {i for a, b in spans for i in range(a, b)}
    keep: list[str] = []
    for i, t in enumerate(tokens):
        if i in drop or YEAR_RE.fullmatch(t) or t.isdigit() or t.lower() in STOP:
            continue
        keep.append(t)
    # A lone short lowercase word ("long" from "How long do people live ...") carries no indicator meaning:
    # return None so the caller falls back to the full question. Acronyms/codes (GDP, CO2, PM2.5) are kept.
    if len(keep) == 1 and len(keep[0]) <= 4 and not (keep[0].isupper() or any(c.isdigit() for c in keep[0])):
        return None
    return " ".join(keep) or None


class QueryParser:
    def __init__(self, resolver: CountryResolver | None = None) -> None:
        self.resolver = resolver or default_resolver()

    def parse(self, question: str) -> ParsedQuery:
        original = question.strip()
        warnings: list[str] = []
        # an explicit chart-type request ("as a bar chart") is not part of the indicator wording: record it and strip it
        requested_chart = None
        m = CHART_REQ_RE.search(original)
        if m:
            requested_chart = "line" if m.group("line") else "bar"
        q = re.sub(r"\s+", " ", CHART_REQ_RE.sub(" ", original)).strip() if m else original

        # countries (deduplicated by what they resolve to, order of appearance kept)
        spans = self.resolver.find_spans(q)
        mentions: list[CountryMention] = []
        seen: set[str] = set()
        for _, _, r in spans:
            key = r.country.iso3 if r.country else r.text.lower()
            if key in seen:
                continue
            seen.add(key)
            if r.state == "resolved":
                mentions.append(CountryMention(text=r.text, state="resolved", iso3=r.country.iso3,
                                               canonical_name=r.country.canonical_name))
            elif r.state == "ambiguous":
                mentions.append(CountryMention(text=r.text, state="ambiguous",
                                               candidates=[c.iso3 for c in r.candidates], reason=r.reason))
                warnings.append(f"'{r.text}' is ambiguous: {', '.join(c.canonical_name for c in r.candidates)}.")
            elif r.state == "unavailable":
                mentions.append(CountryMention(text=r.text, state="unavailable", reason=r.reason))
                warnings.append(f"'{r.text}': {r.reason}.")

        start, end, w = _years(q)
        warnings += w
        n_mentions = len(mentions)
        order = None
        top_n = None

        intent: Intent
        low_conf = False
        if DEFINITION_RE.search(q):
            intent = "definition"
        elif RANK_RE.search(q):
            intent = "ranking"
            top_n = _top_n(q)
            order = "asc" if ASC_RE.search(q) and not DESC_RE.search(q) else "desc"
            if ASC_RE.search(q) and DESC_RE.search(q):
                warnings.append("Both highest- and lowest-type words found; defaulting to descending order.")
        elif n_mentions >= 2 or (COMPARE_RE.search(q) and n_mentions >= 1):
            intent = "country_comparison"
        elif CHANGE_RE.search(q):
            intent = "change"
        elif TREND_RE.search(q):
            intent = "trend"
        elif AVERAGE_RE.search(q):
            intent = "average"
        elif SUMMARY_RE.search(q):
            intent = "summary"
        elif start is not None and start == end:
            intent = "value_lookup"
        elif LATEST_RE.search(q) or n_mentions >= 1:
            intent = "latest_value"
        else:
            intent, low_conf = "summary", True
            warnings.append("No clear intent signal; defaulted to 'summary' (low confidence).")

        if intent == "ranking" and top_n is None:
            warnings.append("No N given; the default top-N will be applied.")
        if intent == "ranking" and start is None and end is None:
            warnings.append("No year given; a recent year with broad coverage will be used.")
        if intent in ("value_lookup", "latest_value") and n_mentions == 0:
            warnings.append("No country found in the question.")

        tokens = self.resolver.tokenize(q)
        phrase = _indicator_phrase(tokens, [(a, b) for a, b, _ in spans])
        if phrase is None:
            warnings.append("No indicator phrase could be extracted.")
        return ParsedQuery(question=original, intent=intent, requested_chart=requested_chart, indicator_phrase=phrase, countries=mentions,
                           start_year=start, end_year=end, top_n=top_n, order=order,
                           low_confidence=low_conf, warnings=warnings)
