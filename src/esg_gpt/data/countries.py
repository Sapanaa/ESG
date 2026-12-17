"""Deterministic country resolution (no LLM). Turn what the user types into a valid country

Resolution order for one piece of text:
  1. ISO3 code            ("PRT")
  2. canonical name       ("Portugal", "Bahamas, The")
  3. alias                ("UK", "South Korea", "Ivory Coast")
  4. derived base name    ("Egypt" for "Egypt, Arab Rep."; ambiguous ones such as "Congo", "Korea")
  5. guarded fuzzy match  (typos only; short names are never fuzzy-matched)
  6. known-unavailable    (aggregates and economies absent from the dataset) -> explicit reason
  otherwise "unresolved". Never guesses.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

import pandas as pd
from rapidfuzz.distance import DamerauLevenshtein

from esg_gpt import config
from esg_gpt.data.models import Resolution, ResolvedCountry


def normalise(text: str) -> str:
    """lowercase, strip accents/punctuation, '&'->'and', drop leading/trailing 'the'."""
    s = unicodedata.normalize("NFKD", text)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = s.replace("&", " and ").replace("'", "").replace("’", "")
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    s = re.sub(r"^the ", "", s)
    s = re.sub(r" the$", "", s)
    return s


def _variants(name: str) -> set[str]:
    """Spelling variants of one canonical name (St./Saint)."""
    n = normalise(name)
    out = {n}
    if n.startswith("st "):
        out.add("saint " + n[3:])
    return out


class CountryResolver:
    def __init__(self, countries: pd.DataFrame | None = None,
                 aliases: pd.DataFrame | None = None,
                 unavailable: pd.DataFrame | None = None) -> None:
        c = countries if countries is not None else pd.read_parquet(config.COUNTRIES)
        self.names: dict[str, str] = dict(zip(c["iso3"], c["country"]))
        al = aliases if aliases is not None else pd.read_csv(config.ALIASES / "country_aliases.csv")
        un = unavailable if unavailable is not None else pd.read_csv(config.ALIASES / "unavailable_entities.csv")

        bad = sorted(set(al["iso3"]) - set(self.names))
        if bad:
            raise ValueError(f"Alias table references ISO3 codes not in the dataset: {bad}")

        # Priority layers: exact names > aliases > derived base names.
        exact: dict[str, set[str]] = {}
        alias: dict[str, set[str]] = {}
        derived: dict[str, set[str]] = {}
        for iso, name in self.names.items():
            for v in _variants(name):
                exact.setdefault(v, set()).add(iso)
            base = re.sub(r"\s*\(.*?\)", "", name.split(",")[0])
            for v in _variants(base):
                derived.setdefault(v, set()).add(iso)
        for a, iso in zip(al["alias"], al["iso3"]):
            for v in _variants(a):
                alias.setdefault(v, set()).add(iso)

        self._index: dict[str, tuple[str, set[str]]] = {}
        for layer, d in (("name", exact), ("alias", alias), ("name", derived)):
            for k, isos in d.items():
                self._index.setdefault(k, (layer, isos))
        self._unavailable = {normalise(n): r for n, r in zip(un["name"], un["reason"])}
        self._alias_keys = set(alias)

    # ------------------------------------------------------------------
    def _rc(self, iso: str, text: str, method: str, conf: float = 1.0) -> ResolvedCountry:
        return ResolvedCountry(iso3=iso, canonical_name=self.names[iso], matched_text=text,
                               method=method, confidence=conf)

    def canonical_name(self, iso3: str) -> str:
        return self.names[iso3]

    def is_valid_iso3(self, iso3: str) -> bool:
        return iso3 in self.names

    def resolve(self, text: str, allow_fuzzy: bool = True) -> Resolution:
        raw = text.strip()
        if not raw:
            return Resolution(text=text, state="unresolved", reason="empty text")

        if re.fullmatch(r"[A-Za-z]{3}", raw) and raw.upper() in self.names:
            return Resolution(text=text, state="resolved", country=self._rc(raw.upper(), raw, "iso3"))

        key = normalise(raw)
        if key in self._index:
            layer, isos = self._index[key]
            cands = [self._rc(i, raw, layer) for i in sorted(isos)]
            if len(cands) == 1:
                return Resolution(text=text, state="resolved", country=cands[0])
            return Resolution(text=text, state="ambiguous", candidates=cands,
                              reason="matches more than one economy")

        if key in self._unavailable:
            return Resolution(text=text, state="unavailable", reason=self._unavailable[key])

        if allow_fuzzy and len(key) >= config.FUZZY_MIN_LEN:
            hit = self._fuzzy(key, raw)
            if hit is not None:
                return hit
        return Resolution(text=text, state="unresolved", reason="no matching economy")

    def _fuzzy(self, key: str, raw: str) -> Resolution | None:
        max_dist = 1 if len(key) < 8 else 2
        scored: dict[str, int] = {}
        for k, (_, isos) in self._index.items():
            if len(k) < config.FUZZY_MIN_LEN:
                continue
            d = DamerauLevenshtein.distance(key, k, score_cutoff=max_dist)
            if d <= max_dist:
                for iso in isos:
                    scored[iso] = min(d, scored.get(iso, d))
        if not scored:
            return None
        best = min(scored.values())
        winners = sorted(i for i, d in scored.items() if d == best)
        if len(winners) > 1:
            return Resolution(text=raw, state="ambiguous",
                              candidates=[self._rc(i, raw, "fuzzy", 1 - best / len(key)) for i in winners],
                              reason="typo matches more than one economy")
        return Resolution(text=raw, state="resolved",
                          country=self._rc(winners[0], raw, "fuzzy", round(1 - best / len(key), 3)))

    def resolve_many(self, texts: list[str], allow_fuzzy: bool = True) -> list[Resolution]:
        return [self.resolve(t, allow_fuzzy) for t in texts]

    # ------------------------------------------------------------------
    @staticmethod
    def tokenize(question: str) -> list[str]:
        """Whitespace tokens with surrounding punctuation and possessive 's removed."""
        toks = [re.sub(r"(?:'|\u2019)s$", "", t.strip(".,;:?!\"()[]")) for t in question.split()]
        return [t for t in toks if t]

    def find_spans(self, question: str, max_ngram: int = 5) -> list[tuple[int, int, Resolution]]:
        """Country mentions as (first_token, last_token_exclusive, Resolution), left to right.

        Longest match first. Fuzzy matching is OFF here: free text contains many ordinary words,
        so only exact names/aliases count. Aliases of <=3 letters (UK, US, EU) must be upper-case
        so that the pronoun "us" is not read as the United States. "World Bank" is not read as
        the aggregate "World".
        """
        toks = self.tokenize(question)
        out: list[tuple[int, int, Resolution]] = []
        i = 0
        while i < len(toks):
            hit = None
            for n in range(min(max_ngram, len(toks) - i), 0, -1):
                phrase = " ".join(toks[i:i + n])
                key = normalise(phrase)
                if not key:
                    continue
                if len(key) <= 3 and not phrase.isupper():
                    continue
                if key == "world" and i + n < len(toks) and toks[i + n].lower() == "bank":
                    continue
                if key in self._index or key in self._unavailable:
                    hit = (n, self.resolve(phrase, allow_fuzzy=False))
                    break
            if hit:
                out.append((i, i + hit[0], hit[1]))
                i += hit[0]
            else:
                i += 1
        return out

    def find_in_text(self, question: str, max_ngram: int = 5) -> list[Resolution]:
        return [r for _, _, r in self.find_spans(question, max_ngram)]


@lru_cache(maxsize=1)
def default_resolver() -> CountryResolver:
    return CountryResolver()
