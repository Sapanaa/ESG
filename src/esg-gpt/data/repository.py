"""Observation repository: the ONLY code that reads World Bank observations.

Guarantees
----------
* Unknown indicator -> UnknownIndicatorError (never an empty frame).
* Requested years are never trimmed silently: gaps are reported per country.
* No interpolation. Missing observations stay null.
* Open ranges are resolved deterministically and the resolved range is returned:
  start=None -> earliest year with data for any requested country,
  end=None   -> latest year with data for any requested country.
"""
from __future__ import annotations

import json

import duckdb
import pandas as pd

from esg_gpt import config
from esg_gpt.data.models import (CountryCoverage, CrossSectionResult, CrossSectionRow,
                                 IndicatorInfo, Observation, SeriesResult)


class UnknownIndicatorError(KeyError):
    pass


class ObservationRepository:
    def __init__(self, observations=config.OBSERVATIONS, catalog=config.INDICATOR_CATALOG,
                 countries=config.COUNTRIES) -> None:
        self._con = duckdb.connect(":memory:")
        # DDL cannot be parameterised; the path is trusted config, quotes escaped defensively.
        path = str(observations).replace("'", "''")
        self._con.execute(f"CREATE VIEW obs AS SELECT * FROM read_parquet('{path}')")
        self._cat = pd.read_parquet(catalog).set_index("indicator_code")
        self._countries = pd.read_parquet(countries).set_index("iso3")["country"].to_dict()
        self.n_economies = len(self._countries)

    # ---- metadata ------------------------------------------------------
    def indicator_info(self, code: str) -> IndicatorInfo:
        if code not in self._cat.index:
            raise UnknownIndicatorError(f"Unknown indicator code: {code!r}")
        r = self._cat.loc[code]
        nz = lambda v: None if pd.isna(v) else str(v)  # noqa: E731
        unit = nz(r.get("unit"))
        return IndicatorInfo(code=code, name=str(r["indicator_name"]), pillar=nz(r.get("esg_pillar")),
                             group=nz(r.get("esg_group")), unit=unit, definition=nz(r.get("definition")),
                             is_percent=bool(unit and "%" in unit))

    def provenance(self) -> dict:
        if config.FETCH_LOG.exists():
            log = json.loads(config.FETCH_LOG.read_text(encoding="utf-8"))
            return {k: log.get(k) for k in ("workbook_sha256", "fetched_at_utc", "n_non_null")}
        return {}

    # ---- internals -----------------------------------------------------
    def _nonnull(self, code: str, isos: list[str] | None = None) -> pd.DataFrame:
        q = "SELECT iso3, country, year, value FROM obs WHERE indicator_code = ? AND value IS NOT NULL"
        args: list = [code]
        if isos is not None:
            q += " AND list_contains(?, iso3)"
            args.append(isos)
        return self._con.execute(q, args).df()

    def coverage(self, code: str, iso3: str) -> CountryCoverage:
        self.indicator_info(code)
        if iso3 not in self._countries:
            return CountryCoverage(iso3=iso3, country=None, status="unknown_country")
        d = self._nonnull(code, [iso3])
        if d.empty:
            return CountryCoverage(iso3=iso3, country=self._countries[iso3], status="no_data_for_indicator")
        return CountryCoverage(iso3=iso3, country=self._countries[iso3], status="ok",
                               first_year=int(d.year.min()), last_year=int(d.year.max()),
                               n_observed=len(d))

    # ---- series --------------------------------------------------------
    def get_series(self, indicator_code: str, countries: list[str],
                   start_year: int | None = None, end_year: int | None = None) -> SeriesResult:
        info = self.indicator_info(indicator_code)
        if start_year is not None and end_year is not None and start_year > end_year:
            raise ValueError(f"start_year {start_year} is after end_year {end_year}")
        isos = list(dict.fromkeys(c.upper() for c in countries))
        if not isos:
            raise ValueError("At least one country is required")
        known = [i for i in isos if i in self._countries]
        data = self._nonnull(indicator_code, known) if known else pd.DataFrame(columns=["iso3", "country", "year", "value"])

        # resolve open ends deterministically
        if start_year is None or end_year is None:
            if data.empty:
                allv = self._nonnull(indicator_code)
                lo, hi = (int(allv.year.min()), int(allv.year.max())) if not allv.empty else (0, 0)
            else:
                lo, hi = int(data.year.min()), int(data.year.max())
        start = start_year if start_year is not None else lo
        end = end_year if end_year is not None else hi
        years = list(range(start, end + 1))

        warnings: list[str] = []
        obs: list[Observation] = []
        cov: list[CountryCoverage] = []
        for iso in isos:
            if iso not in self._countries:
                cov.append(CountryCoverage(iso3=iso, country=None, status="unknown_country"))
                warnings.append(f"Unknown country code {iso}.")
                continue
            name = self._countries[iso]
            d = data[data.iso3 == iso]
            if d.empty:
                cov.append(CountryCoverage(iso3=iso, country=name, status="no_data_for_indicator"))
                warnings.append(f"{name}: the World Bank dataset has no observations for this indicator.")
                continue
            by_year = dict(zip(d.year.astype(int), d.value.astype(float)))
            in_window = [y for y in years if y in by_year]
            missing = [y for y in years if y not in by_year]
            first, last = int(d.year.min()), int(d.year.max())
            if not in_window:
                status = "no_data_for_period"
                warnings.append(f"{name}: no observation between {start} and {end} "
                                f"(data available {first}-{last}).")
            elif missing:
                status = "partial"
                warnings.append(f"{name}: no observation for {len(missing)} of {len(years)} requested "
                                f"years ({_ranges(missing)}); data available {first}-{last}.")
            else:
                status = "ok"
            cov.append(CountryCoverage(iso3=iso, country=name, status=status, first_year=first,
                                       last_year=last, n_observed=len(in_window), missing_years=missing))
            obs += [Observation(iso3=iso, country=name, year=y, value=by_year.get(y)) for y in years]

        return SeriesResult(indicator=info, requested_start=start_year, requested_end=end_year,
                            resolved_start=start, resolved_end=end, observations=obs,
                            coverage=cov, warnings=warnings)

    # ---- cross-section (for rankings) ---------------------------------
    def get_cross_section(self, indicator_code: str, year: int | None = None,
                          countries: list[str] | None = None) -> CrossSectionResult:
        info = self.indicator_info(indicator_code)
        d = self._nonnull(indicator_code)
        if d.empty:
            raise ValueError(f"No observations at all for {indicator_code}")
        warnings: list[str] = []
        year_was_requested = year is not None
        if year is None:
            counts = d.groupby("year").size()
            broad = counts[counts >= config.BROAD_COVERAGE_SHARE * self.n_economies]
            if broad.empty:
                year = int(counts.index.max())
                warnings.append(f"No year has coverage of at least {config.BROAD_COVERAGE_SHARE:.0%} of "
                                f"economies; using the latest year with data ({year}).")
            else:
                year = int(broad.index.max())
        year_d = d[d.year == year]
        n_with = len(year_d)
        if n_with == 0:
            warnings.append(f"No observations for {year}.")
        elif n_with < config.BROAD_COVERAGE_SHARE * self.n_economies:
            warnings.append(f"Only {n_with} of {self.n_economies} economies have a value in {year}.")
        if countries is not None:
            year_d = year_d[year_d.iso3.isin([c.upper() for c in countries])]
        rows = [CrossSectionRow(iso3=i, country=c, value=float(v))
                for i, c, v in zip(year_d.iso3, year_d.country, year_d.value)]
        return CrossSectionResult(indicator=info, year=year, year_was_requested=year_was_requested,
                                  n_countries_with_data=n_with, n_economies=self.n_economies,
                                  rows=rows, warnings=warnings)


def _ranges(years: list[int]) -> str:
    """[2022, 2023, 2025] -> '2022-2023, 2025'."""
    out, s, p = [], years[0], years[0]
    for y in years[1:]:
        if y != p + 1:
            out.append((s, p)); s = y
        p = y
    out.append((s, p))
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in out)
